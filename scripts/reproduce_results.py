"""Check saved ACDC results and generate summary tables."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = ("baseline", "augmented", "uniform", "confidence", "boundary", "edge_ce")
CONTROLS = ("boundary_gate", "boundary_weight")
METRICS = ("miou", "boundary_f1", "boundary_band_miou", "night_miou")
PLAN = {
    "A": {(v, 42) for v in MAIN[:5]},
    "B": {(v, 43) for v in MAIN[:5]},
    "C": {(v, 44) for v in ("baseline", "augmented", "confidence", "boundary")},
    "D": {
        ("uniform", 44),
        ("boundary_gate", 42),
        ("boundary_weight", 42),
        ("edge_ce", 42),
    },
    "E": {("edge_ce", 43), ("edge_ce", 44)},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, context):
    require(
        math.isfinite(float(a))
        and math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=0),
        context,
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_results():
    raw_dir = ROOT / "results/raw"
    manifests = {}
    for split, count in [("train", 1600), ("val", 406)]:
        rows = read_csv(raw_dir / f"manifest_{split}.csv")
        keys = {(row["weather"], row["id"]) for row in rows}
        require(len(rows) == len(keys) == count, f"Invalid {split} manifest")
        manifests[split] = {row["id"] for row in rows}
    require(
        not manifests["train"] & manifests["val"], "Training/validation IDs overlap"
    )

    saved_runs = {
        (r["variant"], int(r["seed"])): r for r in read_csv(ROOT / "results/runs.csv")
    }
    require(len(saved_runs) == 20, "Expected 20 saved_runs runs")
    recovered = {}
    common = None
    for part, expected in PLAN.items():
        bundle = read_json(raw_dir / f"part_{part.lower()}_results.json")
        layout = "four-parts-v1" if part != "E" else "edge-ce-followup-v1"
        require(
            bundle["part"] == part
            and bundle["layout"] == layout
            and bundle["format_version"] == 1,
            f"Invalid export identity: {part}",
        )
        require(
            {tuple(j) for j in bundle["assigned_jobs"]} == expected
            and not bundle["missing_jobs"],
            f"Invalid assignment: {part}",
        )
        require(
            len(bundle["records"]) == len(expected), f"Invalid record count: {part}"
        )
        for item in bundle["records"]:
            result, meta = item["result"], item["metadata"]
            key = result["variant"], int(result["seed"])
            require(
                key in expected and key not in recovered,
                f"Unexpected/duplicate run: {key}",
            )
            require(
                (meta["variant"], int(meta["seed"])) == key,
                f"Metadata identity mismatch: {key}",
            )
            require(
                hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                == item["signature"],
                f"Metadata signature mismatch: {key}",
            )
            settings = {k: v for k, v in meta.items() if k not in ("variant", "seed")}
            if common is None:
                common = settings
            require(settings == common, f"Settings/data/software mismatch: {key}")
            require(
                result["completed"]
                and result["epochs_completed"] == meta["config"]["epochs"] == 30,
                f"Incomplete run: {key}",
            )
            require(
                result["profile"] == meta["config"]["profile"] == "research",
                f"Wrong profile: {key}",
            )
            require(
                result["architecture"] == meta["config"]["architecture"],
                f"Wrong architecture: {key}",
            )
            folder = raw_dir / "runs" / f"{key[0]}_seed{key[1]}"
            require(
                read_json(folder / "result.json") == result,
                f"Result export mismatch: {key}",
            )
            require(
                read_json(folder / "config.json") == meta,
                f"Configuration mismatch: {key}",
            )
            history = read_csv(folder / "history.csv")
            require(
                [int(h["epoch"]) for h in history] == list(range(1, 31)),
                f"Invalid history: {key}",
            )
            require(
                all(
                    math.isfinite(float(h[m]))
                    for h in history
                    for m in ("loss", "supervised", "miou")
                ),
                f"Non-finite history: {key}",
            )
            best = max(history, key=lambda h: float(h["miou"]))
            close(
                best["miou"], result["miou"], f"Best validation score mismatch: {key}"
            )
            require(
                int(best["epoch"]) == result["best_epoch"],
                f"Best epoch mismatch: {key}",
            )
            classes = read_csv(folder / "class_iou.csv")
            require(len(classes) == 19, f"Invalid class table: {key}")
            with np.load(folder / "confusions.npz", allow_pickle=False) as counts:
                for scope, metric in [
                    ("all", "miou"),
                    ("boundary", "boundary_band_miou"),
                    *[(w, w + "_miou") for w in ("fog", "night", "rain", "snow")],
                ]:
                    a = counts[scope].astype(float)
                    require(
                        a.shape == (19, 19) and np.isfinite(a).all() and (a >= 0).all(),
                        f"Invalid confusion counts: {key}/{scope}",
                    )
                    union = a.sum(0) + a.sum(1) - a.diagonal()
                    iou = np.divide(
                        a.diagonal(), union, out=np.full(19, np.nan), where=union > 0
                    )
                    close(
                        np.nanmean(iou),
                        result[metric],
                        f"Confusion metric mismatch: {key}/{metric}",
                    )
                    require(
                        np.allclose(
                            iou,
                            [float(c[scope]) for c in classes],
                            atol=1e-10,
                            rtol=0,
                            equal_nan=True,
                        ),
                        f"Class IoU mismatch: {key}/{scope}",
                    )
                a = counts["boundary_f1_counts"].astype(float)
                require(
                    a.shape == (19, 4) and np.isfinite(a).all() and (a >= 0).all(),
                    f"Invalid boundary counts: {key}",
                )
                require(
                    (a[:, 0] <= a[:, 1]).all() and (a[:, 2] <= a[:, 3]).all(),
                    f"Invalid matched boundary counts: {key}",
                )
                precision = a[:, 0] / np.maximum(a[:, 1], 1)
                recall = a[:, 2] / np.maximum(a[:, 3], 1)
                f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
                present = a[:, 1] + a[:, 3] > 0
                close(
                    f1[present].mean(),
                    result["boundary_f1"],
                    f"Boundary F1 mismatch: {key}",
                )
                require(
                    np.allclose(
                        f1[present],
                        np.array([float(c["boundary_f1"]) for c in classes])[present],
                        atol=1e-10,
                        rtol=0,
                    ),
                    f"Class boundary F1 mismatch: {key}",
                )
            require(
                saved_runs[key]["part"] == part, f"Saved batch does not match: {key}"
            )
            for metric in (
                *METRICS,
                "fog_miou",
                "rain_miou",
                "snow_miou",
                "worst_weather_miou",
                "weather_macro_miou",
            ):
                require(
                    0 <= result[metric] <= 1, f"Out-of-range result: {key}/{metric}"
                )
                close(
                    result[metric],
                    saved_runs[key][metric],
                    f"Saved score does not match: {key}/{metric}",
                )
            recovered[key] = result
    require(set(recovered) == set(saved_runs), "Run coverage mismatch")
    require(
        common == read_json(ROOT / "results/config.json"),
        "Saved training settings do not match",
    )
    return recovered


def save_tables(runs, output_dir):
    summaries = []
    for method in MAIN:
        row = {"variant": method, "n": 3}
        for metric in METRICS:
            values = [runs[method, seed][metric] * 100 for seed in (42, 43, 44)]
            row[metric + "_mean_percent"] = statistics.mean(values)
            row[metric + "_sd_percent"] = statistics.stdev(values)
        summaries.append(row)
    # Compare the calculated values with the saved summary.
    saved = read_csv(ROOT / "results/summary.csv")
    titles = dict(
        zip(METRICS, ("mIoU (%)", "Boundary F1 (%)", "Band mIoU (%)", "Night mIoU (%)"))
    )
    require(
        len(saved) == len(summaries),
        "Saved summary has an unexpected number of variants",
    )
    for row in summaries:
        old = next(r for r in saved if r["Variant"] == row["variant"])
        require(int(old["n"]) == 3, "Saved seed count does not match")
        for metric, title in titles.items():
            expected = f"{row[metric + '_mean_percent']:.3f} ± {row[metric + '_sd_percent']:.3f}"
            require(
                old[title] == expected,
                f'Saved summary does not match: {row["variant"]}/{metric}',
            )
    paired = []
    for reference in ("baseline", "augmented"):
        for seed in (42, 43, 44):
            paired.append(
                {
                    "method": "edge_ce",
                    "reference": reference,
                    "seed": seed,
                    **{
                        m
                        + "_gain_pp": (
                            runs["edge_ce", seed][m] - runs[reference, seed][m]
                        )
                        * 100
                        for m in METRICS
                    },
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary.csv", summaries)
    write_csv(output_dir / "paired_changes.csv", paired)
    write_csv(
        output_dir / "controls.csv",
        [
            {"variant": v, "seed": 42, **{m: runs[v, 42][m] * 100 for m in METRICS}}
            for v in CONTROLS
        ],
    )
    print("Checked all 20 runs. The saved counts and summary agree.")
    print(f"Tables saved to {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced_results")
    args = parser.parse_args()
    save_tables(verify_results(), args.output)


if __name__ == "__main__":
    main()
