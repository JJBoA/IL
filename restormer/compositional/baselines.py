"""Explicit full-backbone controls. Only the joint control can revisit old tasks."""

import torch

from .data import observations, read_rgb, train_batches
from .evaluate import quality
from .train import fit_restoration, initialize


@torch.inference_mode()
def score(model, method, stage, files, args):
    rows = []
    for image, case, level, x, y in observations(
        files, stage, args.size, args.levels, args.seed + 10000, args.device
    ):
        pred = model(x, adapter_id=-1).clamp(0, 1)
        psnr, ssim = quality(pred, y)
        rows.append(
            dict(
                stage=stage,
                image=image,
                level=level,
                case=case,
                method=method,
                route="backbone",
                calls=1,
                predicted_db=None,
                second_db=None,
                psnr=psnr,
                ssim=ssim,
            )
        )
    return rows


def compare(train_files, test_files, args):
    """Use the same D1 starting point and an equal total number of additional updates."""

    def stream(task):
        idx = "NBL".index(task)
        return train_batches(
            train_files[idx::3],
            task,
            args.size,
            args.steps,
            args.batch,
            args.seed + 100 * idx + 1,
            args.device,
        )

    def joint_stream():
        streams = [stream(t) for t in args.order]
        for i in range(2 * args.steps):
            yield next(streams[i % len(streams)])

    rows = []
    for method in ["sequential", "joint"]:
        torch.manual_seed(args.seed)
        model = initialize(args.weights, args.tiny, args.device)[0].model
        if args.tiny:
            fit_restoration(model, -1, stream("N"), args.lr)
        if method == "sequential":
            rows.extend(score(model, method, "N", test_files, args))
            for i, task in enumerate(args.order[1:], 2):
                print(f"Sequential fine-tuning on {task}", flush=True)
                read_rgb.cache_clear()
                fit_restoration(model, -1, stream(task), args.lr)
                rows.extend(score(model, method, args.order[:i], test_files, args))
        else:
            print("Joint training on single degradations", flush=True)
            fit_restoration(model, -1, joint_stream(), args.lr)
            rows.extend(score(model, method, args.order, test_files, args))
    return rows
