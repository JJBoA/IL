"""Compare blind policies and separate, clearly labelled privileged controls."""

from collections import defaultdict
import csv
from statistics import mean

from skimage.metrics import structural_similarity
import torch

from .data import observations, save_rgb
from .routing import Restoration, gain_db


def blind_policies(trace, threshold, confirm_gain=False, routing_only=False):
    """Yield (method, path, prediction, predicted dB). No access to target or case."""
    first = trace.ranking[0]
    yield "input", "", trace.output(""), None
    yield "rwf", first, trace.output(first), None
    if not routing_only and len(trace.ranking) > 1:
        other = trace.ranking[1]
        avg = (trace.output(first) + trace.output(other)) / 2
        yield "top2_mean", first + "+" + other, avg, None
        fixed = "".join(sorted([first, other], key=trace.system.tasks.index))
        yield "fixed", fixed, trace.output(fixed), None
        again = trace.system.ranking(trace.padded(trace.output(first)))
        route = first + next(t for t in again if t != first)
        yield "reroute", route, trace.output(route), None
    methods = ("full",) if routing_only else ("restored_only", "no_pair", "always_two", "full")
    for method in methods:
        mode = "full" if method == "always_two" else method
        limit = float("-inf") if method == "always_two" else threshold
        route, score = trace.choose(limit, mode)
        yield method, route, trace.output(route), score
    if confirm_gain:
        route, score = trace.choose(threshold, confirm_gain=True)
        yield "confirmed", route, trace.output(route), score


def controls(trace, case, target):
    """Use true task(s) only here. Oracle PSNR selects among the two true experts."""

    def error(path):
        return (trace.output(path) - target).square().mean().item()

    if len(case) == 1:
        yield "known_single", case, trace.output(case), None
    else:
        for name, path in (
            ("known_forward", case),
            ("known_reverse", case[::-1]),
            ("oracle_single", min(case, key=error)),
            ("oracle_pair", min([case, case[::-1]], key=error)),
        ):
            yield name, path, trace.output(path), None


def hwc(x):
    return x[0].permute(1, 2, 0).cpu().numpy()


def quality(pred, y):
    mse = (pred - y).square().mean().clamp_min(1e-12)
    ssim = structural_similarity(hwc(y), hwc(pred), data_range=1.0, channel_axis=2)
    return -10 * mse.log10().item(), float(ssim)


@torch.inference_mode()
def evaluate(system, files, args):
    system.eval()
    rows = []
    routing_only = getattr(args, "routing_only", False)
    for image, case, level, x, y in observations(
        files, system.tasks, args.size, args.levels, args.seed + 10000, args.device
    ):
        trace = Restoration(system, x)
        predictions = list(
            blind_policies(
                trace, args.threshold, getattr(args, "confirm_gain", False), routing_only
            )
        )
        if getattr(args, "save_examples", False):
            folder = args.out / "examples" / system.tasks / image / f"{case}-{level}"
            save_rgb(y, folder / "target.png")
            for method, route, pred, _ in predictions:
                if method in ("input", "rwf", "full", "confirmed"):
                    save_rgb(pred, folder / f"{method}.png")
        if not routing_only:
            predictions.extend(controls(trace, case, y))
        scores = {}
        for method, route, pred, score in predictions:
            if route not in scores:
                scores[route] = quality(pred, y)
            psnr, ssim = scores[route]
            second_gain = None
            if len(route) == 2:
                second_gain = gain_db(trace.output(route[0]), pred, y).item()
            rows.append(
                dict(
                    stage=system.tasks,
                    image=image,
                    level=level,
                    case=case,
                    method=method,
                    route=route,
                    calls=len(route.replace("+", "")),
                    predicted_db=score,
                    second_db=second_gain,
                    psnr=psnr,
                    ssim=ssim,
                )
            )
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        for key in (r["case"], "single" if len(r["case"]) == 1 else "mixed"):
            groups[r["stage"], key, r["method"]].append(r)
    summary = []
    for (stage, case, method), samples in groups.items():
        gains = [r["second_db"] for r in samples if r["second_db"] is not None]
        summary.append(
            dict(
                stage=stage,
                case=case,
                method=method,
                n=len(samples),
                psnr=mean(r["psnr"] for r in samples),
                ssim=mean(r["ssim"] for r in samples),
                calls=mean(r["calls"] for r in samples),
                second=len(gains),
                negative_rate=mean(g < 0 for g in gains) if gains else None,
            )
        )
    return summary


def retention(summary):
    """Compare identical cases only, never averages over changing task sets."""
    history = defaultdict(list)
    out = []
    for r in summary:
        if r["case"] in ("single", "mixed"):
            continue
        prior = history[r["case"], r["method"]]
        if prior:
            out.append(
                dict(
                    stage=r["stage"],
                    case=r["case"],
                    method=r["method"],
                    delta_db=r["psnr"] - prior[0],
                    forgetting_db=max(prior) - r["psnr"],
                )
            )
        prior.append(r["psnr"])
    return out


def route_changes(rows):
    """Pair each old observation with its previous result under the same blind policy."""
    previous = {}
    by_case = defaultdict(list)
    for row in rows:
        if row["method"] not in ("rwf", "full", "confirmed"):
            continue
        key = (row["method"], row["case"], row["image"], row["level"])
        old = previous.get(key)
        previous[key] = row
        if old is not None:
            group = (old["stage"], row["stage"], row["method"], row["case"])
            by_case[group].append((old, row))

    out = []
    for (before, after, method, case), pairs in by_case.items():
        added = set(after) - set(before)
        changed, unchanged = [], []
        for old, row in pairs:
            values = changed if old["route"] != row["route"] else unchanged
            values.append(row["psnr"] - old["psnr"])
        out.append(
            dict(
                before=before,
                after=after,
                method=method,
                case=case,
                n=len(pairs),
                switched=len(changed),
                used_new=sum(bool(added.intersection(row["route"])) for _, row in pairs),
                switched_delta_db=mean(changed) if changed else None,
                unchanged_delta_db=mean(unchanged) if unchanged else None,
            )
        )
    return out


def write_csv(path, records, columns=None):
    with open(path, "w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(rows, folder):
    summary = aggregate(rows)
    write_csv(folder / "observations.csv", rows)
    write_csv(folder / "summary.csv", summary)
    write_csv(
        folder / "retention.csv",
        retention(summary),
        ["stage", "case", "method", "delta_db", "forgetting_db"],
    )
    if any(r["method"] == "full" for r in rows):
        write_csv(
            folder / "route_changes.csv",
            route_changes(rows),
            [
                "before",
                "after",
                "method",
                "case",
                "n",
                "switched",
                "used_new",
                "switched_delta_db",
                "unchanged_delta_db",
            ],
        )
    for r in summary:
        if r["case"] in ("single", "mixed") and r["method"] in (
            "rwf",
            "full",
            "confirmed",
            "joint",
            "sequential",
        ):
            print(
                f"{r['stage']:3} {r['case']:6} {r['method']:5} n={r['n']:4} "
                f"PSNR={r['psnr']:.3f} SSIM={r['ssim']:.4f} calls={r['calls']:.2f}"
            )
