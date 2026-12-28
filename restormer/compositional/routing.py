"""Residual-aware gain regression and blind, at-most-two-step routing."""

import torch
from torch import nn
from torch.nn import functional as F


def describe(x):
    """27 features per RGB image. Preserve the sign of X - Y1."""
    flat = x.flatten(2)
    gray = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1)
    pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    dx = pad[:, 1:-1, 2:] - gray
    dy = pad[:, 2:, 1:-1] - gray
    lap = dx + dy + pad[:, 1:-1, :-2] + pad[:, :-2, 1:-1] - 2 * gray
    high = gray - F.avg_pool2d(pad[:, None], 3, stride=1).squeeze(1)
    bands = torch.stack((dx, dy, lap, high), dim=1).abs().flatten(2)
    quantiles = torch.quantile(gray.flatten(1), x.new_tensor([0.05, 0.25, 0.5, 0.75, 0.95]), dim=1)
    median, upper = torch.quantile(bands, x.new_tensor([0.5, 0.9]), dim=2)
    return torch.cat(
        (
            flat.mean(2),
            flat.std(2, unbiased=False),
            quantiles.T,
            bands.mean(2),
            bands.std(2, unbiased=False),
            median,
            upper,
        ),
        dim=1,
    )


def joint_features(x, first):
    return torch.cat((describe(x), describe(first), describe(x - first)), dim=1)


def gain_db(before, after, target, eps=1e-8):
    pre = (before - target).square().flatten(1).mean(1)
    post = (after - target).square().flatten(1).mean(1)
    return 10 * torch.log10((pre + eps) / (post + eps))


class GainHead(nn.Module):
    def __init__(self, restored_only=False):
        super().__init__()
        self.restored_only = restored_only
        dim = 27 if restored_only else 81
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("inv_scale", torch.ones(dim))
        self.mlp = nn.Sequential(
            nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def features(self, joint):
        return joint[:, 27:54] if self.restored_only else joint

    def forward(self, joint):
        x = (self.features(joint) - self.center) * self.inv_scale
        return self.mlp(x.clamp(-5, 5)).squeeze(1)


def new_heads():
    return nn.ModuleDict(
        {"full": GainHead(), "restored_only": GainHead(True), "no_pair": GainHead()}
    )


class System(nn.Module):
    """Denoising is the backbone. Subsequent task IDs are allocated in arrival order."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.heads = nn.ModuleDict()
        self.register_buffer("prototypes", torch.empty(0, 2 * model.level_dims[0]))

    @property
    def tasks(self):
        return "".join(self.heads.keys())

    def restore(self, image, name):
        return self.model(image, adapter_id=self.tasks.index(name) - 1).clamp(0, 1)

    def ranking(self, image):
        similarity = self.model.prototype_embedding(image) @ self.prototypes.T
        return [self.tasks[i] for i in similarity[0].argsort(descending=True).tolist()]

    @torch.no_grad()
    def predict(self, image, threshold=0.0, confirm_gain=False):
        """One unlabeled RGB image. No target or degradation labels are accepted."""
        self.eval()
        trace = Restoration(self, image)
        path, score = trace.choose(threshold, confirm_gain=confirm_gain)
        return trace.output(path), path, score


class Restoration:
    """Cache shared prefixes when comparing several policies on the same image."""

    def __init__(self, system, image):
        if image.ndim != 4 or image.shape[:2] != (1, 3) or not system.tasks:
            raise ValueError("Expected a trained system and one RGB image [1,3,H,W]")
        self.system = system
        self.h, self.w = image.shape[-2:]
        if min(self.h, self.w) < 8:
            raise ValueError("Both image dimensions must be at least 8")
        self.cache = {"": image}
        self.ranking = system.ranking(self.padded(image))
        self.joint = {}

    def padded(self, x):
        return F.pad(x, (0, -self.w % 8, 0, -self.h % 8), mode="reflect")

    def output(self, path):
        if path not in self.cache:
            x = self.padded(self.output(path[:-1]))
            self.cache[path] = self.system.restore(x, path[-1])[..., : self.h, : self.w]
        return self.cache[path]

    def choose(self, threshold, variant="full", confirm_gain=False):
        first = self.ranking[0]
        if len(self.ranking) == 1:
            return first, None
        if confirm_gain:
            # Each head saw the identity path during training. Reject an adapter
            # if it predicts no benefit on the current image in isolation.
            direct = joint_features(self.output(""), self.output(""))
            first = next(
                t
                for t in self.ranking
                if t == "N" or self.system.heads[t][variant](direct).item() > threshold
            )
        if first not in self.joint:
            self.joint[first] = joint_features(self.output(""), self.output(first))
        candidates = [t for t in self.ranking if t != first]
        scores = [self.system.heads[t][variant](self.joint[first]).item() for t in candidates]
        if confirm_gain:
            direct = joint_features(self.output(first), self.output(first))
            scores = [
                min(score, self.system.heads[t][variant](direct).item())
                for t, score in zip(candidates, scores)
            ]
        best = max(range(len(scores)), key=scores.__getitem__)
        score = scores[best]
        return first + candidates[best] if score > threshold else first, score
