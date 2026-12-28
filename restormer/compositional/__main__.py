"""Run with PYTHONPATH=restormer python -m compositional from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .baselines import compare
from .data import images, read_rgb, save_rgb
from .evaluate import evaluate, report
from .train import initialize, learn_stage, load_stage, save_stage


def fingerprints(files):
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    files = images(args.train_dir)
    if args.limit:
        files = files[: args.limit]
    if args.resume:
        system, saved = load_stage(args.resume, args.device)
        config, history = saved["config"], saved["metadata"]["history"]
        if not args.next_task or args.tiny or args.weights:
            raise ValueError("Resume with --next-task and only the new task's clean files")
    else:
        if bool(args.weights) == args.tiny:
            raise ValueError("Use --weights D1.pth or explicitly request --tiny for smoke tests")
        system, config = initialize(args.weights, args.tiny, args.device)
        history = []
    order = args.next_task or args.order
    if len(files) < len(order):
        raise ValueError("Need at least one different source image per task")
    for task in order:
        # Keep task-specific clean sets fixed when reversing the B/L learning order.
        subset = files if args.next_task else files["NBL".index(task) :: 3]
        hashes = fingerprints(subset)
        if any(set(hashes).intersection(h["sha256"]) for h in history):
            raise ValueError("Clean image reused across training tasks")
        print(f"Training {task} on {len(subset)} clean images", flush=True)
        stats = learn_stage(system, task, subset, args)
        # Later stages cannot reuse cached clean training images.
        read_rgb.cache_clear()
        stats["sha256"] = hashes
        stats["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        history.append(stats)
        save_stage(system, config, args.out / f"{system.tasks}.pt", {"history": history})
        (args.out / "training.json").write_text(json.dumps(history, indent=2))
        print(
            f"Saved {system.tasks}, {stats['samples']} paired states, "
            f"gain loss {stats['gain_loss']['full']:.3f}",
            flush=True,
        )


def test(args):
    files = images(args.test_dir)[getattr(args, "offset", 0) :]
    if not files:
        raise ValueError("No test files remain after the selected offset")
    if args.limit:
        files = files[: args.limit]
    hashes = set(fingerprints(files))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    prior = ""
    history = []
    for path in args.checkpoints:
        system, saved = load_stage(path, args.device)
        if not system.tasks.startswith(prior) or system.tasks == prior:
            raise ValueError("Expected checkpoints in increasing stage order")
        new_history = saved["metadata"]["history"]
        if new_history[: len(history)] != history:
            raise ValueError("Checkpoints belong to different training runs")
        history = new_history
        if any(hashes.intersection(s["sha256"]) for s in history):
            raise ValueError("Train and test images overlap")
        prior = system.tasks
        print(f"Evaluating {prior}", flush=True)
        rows.extend(evaluate(system, files, args))
    report(rows, args.out)
    (args.out / "evaluation.json").write_text(
        json.dumps(dict(settings=vars(args), files=[p.name for p in files]), indent=2, default=str)
    )


def baselines(args):
    if bool(args.weights) == args.tiny:
        raise ValueError("Select either --tiny or --weights")
    train_files = images(args.train_dir)[: args.limit]
    test_files = images(args.test_dir)[: args.test_limit]
    hashes = set(fingerprints(train_files))
    if len(train_files) < 3 or len(hashes) != len(train_files):
        raise ValueError("Provide at least three distinct training images")
    if hashes.intersection(fingerprints(test_files)):
        raise ValueError("Train and test images overlap")
    args.out.mkdir(parents=True, exist_ok=True)
    report(compare(train_files, test_files, args), args.out)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))


def predict(args):
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Choose a different output path to preserve the input")
    system, _ = load_stage(args.checkpoint, args.device)
    x = read_rgb(args.input)[None].to(args.device).float() / 255
    y, route, gain = system.predict(x, args.threshold, confirm_gain=args.confirm_gain)
    save_rgb(y, args.output)
    print(json.dumps(dict(route=route, predicted_second_db=gain)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="Train new single-degradation experts and gain heads")
    base = sub.add_parser("baselines", help="Separate sequential and joint backbone controls")
    for command in (fit, base):
        command.add_argument("--train-dir", type=Path, required=True)
        command.add_argument("--weights", type=Path, help="Official blind Gaussian RGB denoiser")
        command.add_argument(
            "--tiny", action="store_true", help="Small network, train N from scratch"
        )
        command.add_argument("--steps", type=int, default=100, help="Restoration updates per task")
        command.add_argument("--batch", type=int, default=2)
        command.add_argument("--lr", type=float, default=2e-4)
    base.add_argument("--order", choices=["NBL", "NLB"], default="NBL")
    base.add_argument("--test-limit", type=int)
    fit.add_argument("--resume", type=Path)
    order = fit.add_mutually_exclusive_group()
    order.add_argument("--order", choices=["NBL", "NLB"], default="NBL")
    order.add_argument("--next-task", choices=list("NBL"), help="Train one stage only")
    fit.add_argument("--states", type=int, default=32, help="Batches for paired supervision")
    fit.add_argument("--head-steps", type=int, default=200)
    fit.add_argument("--rank-weight", type=float, default=0.0)
    bench = sub.add_parser("test", help="Measure all seen tasks and ordered combinations")
    for command in (bench, base):
        command.add_argument("--test-dir", type=Path, required=True)
        command.add_argument("--levels", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    bench.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    bench.add_argument(
        "--routing-only",
        action="store_true",
        help="Evaluate input, prototype, full and optional confirmed routes only",
    )
    bench.add_argument("--offset", type=int, default=0, help="Skip the first K sorted test files")
    bench.add_argument(
        "--save-examples", action="store_true", help="Write input, target, RwF and full PNGs"
    )
    infer = sub.add_parser("predict", help="Restore one image without labels or a reference")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    for command in (fit, bench, infer, base):
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", type=int, default=4)
    for command in (bench, infer):
        command.add_argument(
            "--confirm-gain",
            action="store_true",
            help="Also check standalone predicted gain before using an adapter",
        )
        command.add_argument(
            "--threshold", type=float, default=0.0, help="Minimum second gain in dB"
        )
    for command in (fit, bench, base):
        command.add_argument("--size", type=int, default=48)
        command.add_argument("--limit", type=int, help="First K clean files in sorted order")
        command.add_argument("--out", type=Path, default=Path("runs/compositional"))
        command.add_argument("--seed", type=int, default=42)
    base.set_defaults(out=Path("runs/baselines"))
    args = parser.parse_args()
    if args.command != "predict" and (args.size < 8 or args.size % 8):
        parser.error("Use a crop size divisible by 8")
    if getattr(args, "rank_weight", 0.0) < 0 or getattr(args, "lr", 1.0) <= 0:
        parser.error("Use a positive learning rate and a nonnegative ranking weight")
    if hasattr(args, "levels") and len(args.levels) != len(set(args.levels)):
        parser.error("Select each evaluation level only once")
    if getattr(args, "offset", 0) < 0:
        parser.error("Offset must be nonnegative")
    for key in ("threads", "steps", "states", "batch", "head_steps", "limit", "test_limit"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(getattr(args, "seed", 42))
    {"train": train, "test": test, "predict": predict, "baselines": baselines}[args.command](args)


if __name__ == "__main__":
    main()
