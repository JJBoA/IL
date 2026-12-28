"""Single-task training streams and reproducible, ordered evaluation pairs."""

from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


# Noise std in [0,1], Gaussian blur std in pixels, gamma exponent.
LEVELS = {"N": (15 / 255, 25 / 255, 40 / 255), "B": (0.8, 1.4, 2.0), "L": (1.6, 2.2, 2.8)}


def images(folder):
    files = sorted(
        p
        for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


@lru_cache(maxsize=8)
def read_rgb(path):
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def save_rgb(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
    Image.fromarray(array).save(path)


def crop(path, size, rng=None):
    rgb = read_rgb(path)
    h, w = rgb.shape[1:]
    if min(h, w) < size:
        raise ValueError(f"{path} is too small for a {size}px crop")
    y, x = [(d - size) // 2 if rng is None else rng.integers(d - size + 1) for d in (h, w)]
    return rgb[:, y : y + size, x : x + size].float() / 255


def degrade(image, task, strength, generator):
    """Apply exactly one operator to a CHW image. No sensor noise in B or L."""
    if task == "N":
        noise = torch.randn(image.shape, generator=generator, device=image.device)
        return (image + strength * noise).clamp(0, 1)
    if task == "L":
        return image.pow(strength)
    if task == "B":
        radius = int(np.ceil(3 * strength))
        axis = torch.arange(-radius, radius + 1, device=image.device) / strength
        kernel = (-0.5 * axis.square()).softmax(0)
        weight = torch.outer(kernel, kernel).expand(3, 1, -1, -1)
        padded = F.pad(image.unsqueeze(0), (radius,) * 4, mode="reflect")
        return F.conv2d(padded, weight, groups=3)[0].clamp(0, 1)
    raise ValueError(f"Expected a single task in N,B,L, got {task!r}")


def train_batches(files, task, size, count, batch, seed, device):
    """Only the current stage's clean files and a single operator are available."""
    low, _, high = LEVELS[task]
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(count):
        clean = [crop(files[i], size, rng) for i in rng.integers(len(files), size=batch)]
        inputs = [degrade(y, task, rng.uniform(low, high), gen) for y in clean]
        yield torch.stack(inputs).to(device), torch.stack(clean).to(device)


def cases(tasks):
    return list(tasks) + ["".join(p) for p in permutations(tasks, 2)]


def observations(files, tasks, size, levels, seed, device):
    """Repeat identical observations at every stage, even when task order changes."""
    for index, path in enumerate(files):
        target = crop(path, size)
        for level in levels:
            for case in cases(tasks):
                gen = torch.Generator().manual_seed(seed + 3 * index + level)
                image = target
                for name in case:
                    image = degrade(image, name, LEVELS[name][level], gen)
                yield (path.name, case, level, image[None].to(device), target[None].to(device))
