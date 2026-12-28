"""Stage-wise training. Never reconstruct earlier training streams."""

from pathlib import Path

import torch
from torch.nn import functional as F

from basicsr.models.archs.restormer_adapters_arch import RestormerAdapters
from .data import train_batches
from .routing import System, gain_db, joint_features, new_heads


def initialize(weights, tiny, device):
    config = {"adapter_config": {"adapter_option": "sequential"}}
    if tiny:
        config.update(
            dim=8,
            num_blocks=[1, 1, 1, 1],
            num_refinement_blocks=1,
            adapter_config={"adapter_option": "sequential", "bottleneck": 8},
        )
    else:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state = checkpoint.get("params", checkpoint)
        # Official blind denoiser uses BiasFree. Do not silently skip missing layers.
        config["LayerNorm_type"] = (
            "WithBias" if "encoder_level1.0.norm1.body.bias" in state else "BiasFree"
        )
    model = RestormerAdapters(**config)
    if not tiny:
        missing, extra = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("cur_adapter.")]
        if missing or extra or any(k.startswith("cur_adapter.") for k in state):
            raise ValueError(
                f"Expected D1-only Restormer weights. Missing {missing}, extra {extra}"
            )
    return System(model).to(device).eval().requires_grad_(False), config


def save_stage(system, config, path, metadata):
    torch.save(
        {
            "tasks": system.tasks,
            "config": config,
            "state": system.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_stage(path, device):
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = RestormerAdapters(**saved["config"])
    system = System(model)
    for name in saved["tasks"]:
        if len(system.tasks) >= 2:
            model.commit_and_reinit()
        system.heads[name] = new_heads()
    system.prototypes = torch.empty_like(saved["state"]["prototypes"])
    system.load_state_dict(saved["state"], strict=True)
    # Avoid retaining a duplicate CPU model throughout evaluation.
    del saved["state"]
    return system.to(device).eval().requires_grad_(False), saved


def fit_restoration(model, adapter_id, batches, lr):
    """Update only the current adapter, or the bare backbone for a baseline."""
    model.eval().requires_grad_(False)
    if adapter_id == -1:
        for name, param in model.named_parameters():
            param.requires_grad_(not name.startswith(("cur_adapter.", "adapter_list.")))
    else:
        model.cur_adapter.train().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    losses = []
    for x, y in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = F.l1_loss(model(x, adapter_id=adapter_id), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.01, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    optimizer.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    return losses


@torch.no_grad()
def collect_states(system, batches):
    """At stage t collect [degraded, clean] pairs for identity and every frozen E_j, j<t."""
    rows, gains, embeddings = [], [], []
    current = system.tasks[-1]
    for x, y in batches:
        embeddings.append(system.model.prototype_embedding(x))
        both = torch.cat((x, y))
        for previous in [None, *system.tasks[:-1]]:
            z = both if previous is None else system.restore(both, previous)
            after = system.restore(z, current)
            feats = joint_features(both, z)
            labels = gain_db(z, after, torch.cat((y, y)))
            # Keep matched rows together even when shuffling mini-batches.
            rows.append(torch.stack(feats.chunk(2), dim=1))
            gains.append(torch.stack(labels.chunk(2), dim=1))
    prototype = F.normalize(torch.cat(embeddings).mean(0, keepdim=True), dim=1)
    return torch.cat(rows), torch.cat(gains), prototype


def fit_head(head, pairs, targets, steps, rank_weight):
    raw = head.features(pairs.flatten(0, 1))
    head.center.copy_(raw.mean(0))
    # In particular, the first expert has only identity prefixes. Its residual
    # columns are constant, so never let untrained weights act on them at test time.
    std = raw.std(0, unbiased=False)
    head.inv_scale.copy_(std.clamp_min(1e-4).reciprocal().masked_fill(std == 0, 0))
    head.train().requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.003)
    for _ in range(steps):
        idx = torch.randperm(len(pairs), device=pairs.device)[:64]
        label = targets[idx]
        pred = head(pairs[idx].flatten(0, 1)).view_as(label)
        loss = F.huber_loss(pred, label)
        if rank_weight and label.size(1) == 2:
            diff = label[:, 0] - label[:, 1]
            margin = diff.abs().clamp(max=1)
            gap = diff.sign() * (pred[:, 0] - pred[:, 1])
            loss = loss + rank_weight * F.relu(margin - gap).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    head.eval().requires_grad_(False)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite gain regression loss")
    return loss.item()


def learn_stage(system, task, files, args):
    if task in system.tasks or (not system.tasks and task != "N"):
        raise ValueError("Start with N and add each task at most once")
    seed = args.seed + 100 * "NBL".index(task)
    torch.manual_seed(seed)

    def batches(n, offset):
        return train_batches(files, task, args.size, n, args.batch, seed + offset, args.device)

    losses = []
    if task != "N" or args.tiny:
        if len(system.tasks) >= 2:
            system.model.commit_and_reinit()
        losses = fit_restoration(
            system.model, len(system.tasks) - 1, batches(args.steps, 1), args.lr
        )
    system.heads[task] = new_heads().to(args.device)
    pairs, labels, prototype = collect_states(system, batches(args.states, 2))
    system.prototypes = torch.cat((system.prototypes, prototype))
    head_losses = {}
    for mode, head in system.heads[task].items():
        n = 1 if mode == "no_pair" else 2
        head_losses[mode] = fit_head(
            head, pairs[:, :n], labels[:, :n], args.head_steps, args.rank_weight
        )
    system.eval().requires_grad_(False)
    adapter = 0 if task == "N" else sum(p.numel() for p in system.model.cur_adapter.parameters())
    params = sum(p.numel() for p in system.heads[task]["full"].parameters())
    return {
        "stage": system.tasks,
        "samples": len(pairs),
        "expert_l1": losses,
        "gain_loss": head_losses,
        "adapter_params": adapter,
        "gain_params": params,
        "train_files": [p.name for p in files],
    }
