"""
Run all experiments for paper revision (Major 3, Major 6, Minor 4).

Major 3: 5-run baseline + 5-run ContourCBAM with different seeds
Major 6: 5-run each for StandardCBAM, SE, ECA, SimAM
Minor 4: Inference on test set with best models for qualitative analysis

Training hyperparameters (matching the paper):
  - batch=16 (adjusted from 32 due to RTX 3080 10GB VRAM; nbs=64 ensures
    identical effective gradient normalization to batch=32)
  - epochs=100, optimizer=SGD, close_mosaic=15, imgsz=640
  - 5 seeds per configuration: 0, 1, 2, 3, 4

Usage:
  python run_all_experiments.py              # run all
  python run_all_experiments.py --resume     # resume from last checkpoint
  python run_all_experiments.py --status     # show progress
"""

import json
import os
import sys
import time
from pathlib import Path

# ---- configuration ----
DATA_YAML = "GlaucomaYOLO_resized/glaucoma.yaml"
EPOCHS = 100
BATCH = 16
IMGSZ = 640
OPTIMIZER = "SGD"
CLOSE_MOSAIC = 15
WORKERS = 4
DEVICE = 0
SEEDS = [0, 1, 2, 3, 4]

# Canonical class-index -> name mapping. Per-class metrics are keyed off this rather than
# off model.names, which ultralytics reads from the checkpoint rather than from the data
# YAML (see ultralytics/models/yolo/detect/val.py: self.names = model.names). Checkpoints
# trained before glaucoma.yaml was corrected embed the two names transposed, which silently
# swapped the Cup and Disc columns of the summary table.
#
# The indices are authoritative and were verified against the annotation geometry rather
# than any label string: the class-0 box lies inside the class-1 box in 1331 of the 1333
# images carrying exactly one box per class, and is the smaller of the two (mean normalised
# height 0.095 vs 0.196). The optic cup is contained within the optic disc, so class 0 is
# the cup. Only the names were ever wrong; the indices in the label files, and therefore
# every trained weight and reported metric, were unaffected.
CLASS_NAMES_BY_INDEX = {0: "optic_cup", 1: "optic_disc"}

# Bumped when the meaning of the per-class keys changes. Runs recorded without this marker
# predate the mapping fix and may carry transposed optic_cup_*/optic_disc_* keys.
CLASS_MAP_VERSION = 2

EXPERIMENTS = {
    # Major 3
    "baseline":      "ultralytics/cfg/models/v9/yolov9c.yaml",
    "contourcbam":   "ultralytics/cfg/models/v9/yolov9c-contourcbam.yaml",
    # Major 6
    "stdcbam":       "ultralytics/cfg/models/v9/yolov9c-stdcbam.yaml",
    "se":            "ultralytics/cfg/models/v9/yolov9c-se.yaml",
    "eca":           "ultralytics/cfg/models/v9/yolov9c-eca.yaml",
    "simam":         "ultralytics/cfg/models/v9/yolov9c-simam.yaml",
    "coordatt":      "ultralytics/cfg/models/v9/yolov9c-coordatt.yaml",
    "gam":           "ultralytics/cfg/models/v9/yolov9c-gam.yaml",
}

RESULTS_DIR = Path("experiment_results")
PROGRESS_FILE = RESULTS_DIR / "progress.json"
RESULTS_FILE = RESULTS_DIR / "all_results.json"


def load_progress():
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text())
    return {"completed": []}


def save_progress(progress):
    RESULTS_DIR.mkdir(exist_ok=True)
    PROGRESS_FILE.write_text(json.dumps(progress, indent=2))


def load_results():
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text())
    return {}


def save_results(results):
    RESULTS_DIR.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))


def extract_metrics(trainer):
    """Extract key metrics from a completed training run."""
    metrics = trainer.metrics
    # The metrics dict contains keys like 'metrics/precision(B)', etc.
    result = {}
    for key in metrics:
        result[key] = float(metrics[key])
    return result


def extract_val_metrics(results_csv_path):
    """Parse results.csv for per-epoch metrics and extract final best."""
    import csv
    if not os.path.exists(results_csv_path):
        return {}

    rows = []
    with open(results_csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): v.strip() for k, v in row.items()})

    if not rows:
        return {}

    last = rows[-1]
    result = {}
    for k, v in last.items():
        try:
            result[k] = float(v)
        except (ValueError, TypeError):
            result[k] = v
    return result


def run_single_experiment(exp_name, model_yaml, seed, run_name):
    """Run a single training experiment."""
    from ultralytics import YOLO

    print(f"\n{'='*70}")
    print(f"  STARTING: {run_name}")
    print(f"  Model:    {model_yaml}")
    print(f"  Seed:     {seed}")
    print(f"  Time:     {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    model = YOLO(model_yaml)
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
        optimizer=OPTIMIZER,
        close_mosaic=CLOSE_MOSAIC,
        seed=seed,
        name=run_name,
        exist_ok=True,
        verbose=True,
        val=True,
        plots=True,
    )

    # Extract metrics
    run_dir = Path(f"runs/detect/{run_name}")
    results_csv = run_dir / "results.csv"
    metrics = extract_val_metrics(str(results_csv))

    # Also run per-class validation on test set
    best_weights = run_dir / "weights" / "best.pt"
    test_metrics = {}
    checkpoint_names = None
    if best_weights.exists():
        val_model = YOLO(str(best_weights))
        val_results = val_model.val(
            data=DATA_YAML,
            split="test",
            imgsz=IMGSZ,
            batch=BATCH,
            device=DEVICE,
            workers=WORKERS,
            name=f"{run_name}_test",
            exist_ok=True,
            verbose=True,
        )
        # Extract per-class results
        box = val_results.box
        test_metrics["all_mAP50"] = float(box.map50)
        test_metrics["all_mAP50_95"] = float(box.map)
        test_metrics["all_precision"] = float(box.mp)
        test_metrics["all_recall"] = float(box.mr)

        # Per-class metrics, keyed by class index via CLASS_NAMES_BY_INDEX.
        #
        # box.p/r/ap50/ap are indexed by row of all_ap, NOT by class id: classes with no
        # data in the split are omitted entirely, so the rows shift. ap_class_index[row]
        # gives the class id for that row, which is how ultralytics itself reads these
        # arrays (see Metric.maps and DetMetrics.summary in ultralytics/utils/metrics.py).
        for row, cls_id in enumerate(box.ap_class_index):
            cls_id = int(cls_id)
            cls_name = CLASS_NAMES_BY_INDEX.get(cls_id, f"class{cls_id}")
            p, r, ap50, ap = box.class_result(row)
            test_metrics[f"{cls_name}_mAP50"] = float(ap50)
            test_metrics[f"{cls_name}_mAP50_95"] = float(ap)
            test_metrics[f"{cls_name}_precision"] = float(p)
            test_metrics[f"{cls_name}_recall"] = float(r)

        # Record what the checkpoint believed the names were, so a transposed checkpoint is
        # visible in the results rather than silently reinterpreted.
        checkpoint_names = {int(i): n for i, n in val_results.names.items()}
        if checkpoint_names != CLASS_NAMES_BY_INDEX:
            print(f"  NOTE: checkpoint model.names {checkpoint_names} does not match the "
                  f"verified mapping {CLASS_NAMES_BY_INDEX}; keyed off class index instead.")

    return {
        "exp_name": exp_name,
        "model_yaml": model_yaml,
        "seed": seed,
        "run_name": run_name,
        "val_metrics": metrics,
        "test_metrics": test_metrics,
        "class_map_version": CLASS_MAP_VERSION,
        "class_names_by_index": CLASS_NAMES_BY_INDEX,
        "checkpoint_names": checkpoint_names,
        "best_weights": str(best_weights) if best_weights.exists() else None,
    }


def run_all(resume=False):
    """Run all experiments."""
    progress = load_progress() if resume else {"completed": []}
    all_results = load_results() if resume else {}

    total = len(EXPERIMENTS) * len(SEEDS)
    done = len(progress["completed"])
    print(f"\nTotal experiments: {total}")
    print(f"Already completed: {done}")
    print(f"Remaining: {total - done}\n")

    start_time = time.time()

    for exp_name, model_yaml in EXPERIMENTS.items():
        for seed in SEEDS:
            run_name = f"{exp_name}_seed{seed}"

            if run_name in progress["completed"]:
                print(f"SKIP (already done): {run_name}")
                continue

            try:
                result = run_single_experiment(exp_name, model_yaml, seed, run_name)
                all_results[run_name] = result
                progress["completed"].append(run_name)
                save_progress(progress)
                save_results(all_results)

                done += 1
                elapsed = time.time() - start_time
                avg_per_run = elapsed / max(done - len(load_progress()["completed"]) + 1, 1)
                remaining = (total - done) * avg_per_run
                print(f"\n[{done}/{total}] Completed {run_name}")
                print(f"  Elapsed: {elapsed/3600:.1f}h, Est. remaining: {remaining/3600:.1f}h")

            except Exception as e:
                print(f"\nERROR in {run_name}: {e}")
                import traceback
                traceback.print_exc()
                # Save what we have and continue
                save_progress(progress)
                save_results(all_results)
                continue

    print(f"\n{'='*70}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"  Total time: {(time.time() - start_time)/3600:.1f} hours")
    print(f"  Results saved to: {RESULTS_FILE}")
    print(f"{'='*70}\n")

    # Generate summary
    generate_summary(all_results)


def show_status():
    """Show experiment progress."""
    progress = load_progress()
    total = len(EXPERIMENTS) * len(SEEDS)
    done = len(progress["completed"])
    print(f"\nProgress: {done}/{total} experiments completed")
    print(f"\nCompleted:")
    for name in progress["completed"]:
        print(f"  - {name}")
    print(f"\nRemaining:")
    for exp_name in EXPERIMENTS:
        for seed in SEEDS:
            run_name = f"{exp_name}_seed{seed}"
            if run_name not in progress["completed"]:
                print(f"  - {run_name}")


def generate_summary(all_results=None):
    """Generate statistical summary tables from results."""
    import numpy as np

    if all_results is None:
        all_results = load_results()

    if not all_results:
        print("No results to summarize.")
        return

    # Runs recorded before the class-mapping fix keyed their per-class metrics off the
    # checkpoint's model.names, which had optic_cup and optic_disc transposed. Their
    # optic_cup_* / optic_disc_* keys therefore mean the opposite of what they say, and the
    # Cup and Disc columns below would come out swapped. The keys look identical either way,
    # so this cannot be detected from the key names alone -- refuse to guess.
    stale = sorted(name for name, r in all_results.items()
                   if r.get("class_map_version", 1) < CLASS_MAP_VERSION
                   and r.get("test_metrics"))
    if stale:
        print("\n" + "!" * 90)
        print(f"  WARNING: {len(stale)} run(s) predate the class-mapping fix "
              f"(no class_map_version >= {CLASS_MAP_VERSION}).")
        print(f"  Their per-class keys were built from the checkpoint's model.names, which")
        print(f"  transposed optic_cup/optic_disc. The Cup and Disc columns below are")
        print(f"  therefore REVERSED for these runs. Re-run the test-set validation to fix.")
        print(f"  Affected: {', '.join(stale)}")
        print("!" * 90)

    summary = {}
    for exp_name in EXPERIMENTS:
        runs = [all_results[f"{exp_name}_seed{s}"]
                for s in SEEDS
                if f"{exp_name}_seed{s}" in all_results]
        if not runs:
            continue

        # Collect test metrics across seeds
        metrics_keys = set()
        for r in runs:
            metrics_keys.update(r.get("test_metrics", {}).keys())

        exp_summary = {}
        for key in sorted(metrics_keys):
            values = [r["test_metrics"][key] for r in runs
                      if key in r.get("test_metrics", {})]
            if values:
                exp_summary[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "values": values,
                }
        summary[exp_name] = exp_summary

    # Save summary
    summary_file = RESULTS_DIR / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))

    # Print formatted tables
    print("\n" + "=" * 90)
    print("  STATISTICAL SUMMARY (Test Set, mean +/- std over 5 seeds)")
    print("=" * 90)

    key_metrics = [
        ("all_mAP50", "All mAP50"),
        ("all_mAP50_95", "All mAP50-95"),
        ("optic_cup_mAP50", "Cup mAP50"),
        ("optic_cup_mAP50_95", "Cup mAP50-95"),
        ("optic_disc_mAP50", "Disc mAP50"),
        ("optic_disc_mAP50_95", "Disc mAP50-95"),
    ]

    # Header
    print(f"\n{'Model':<20}", end="")
    for _, label in key_metrics:
        print(f" {label:>18}", end="")
    print()
    print("-" * (20 + 18 * len(key_metrics)))

    for exp_name in EXPERIMENTS:
        if exp_name not in summary:
            continue
        s = summary[exp_name]
        print(f"{exp_name:<20}", end="")
        for key, _ in key_metrics:
            if key in s:
                m = s[key]["mean"]
                sd = s[key]["std"]
                print(f" {m:.3f}+/-{sd:.3f}   ", end="")
            else:
                print(f"{'N/A':>18}", end="")
        print()

    print("\n\nResults saved to:", summary_file)

    # Significance tests (paired t-test baseline vs each)
    print("\n" + "=" * 90)
    print("  SIGNIFICANCE TESTS (paired t-test, baseline vs. each)")
    print("=" * 90)

    from scipy import stats

    baseline_key = "baseline"
    if baseline_key not in summary:
        print("No baseline results yet for significance tests.")
        return

    for exp_name in EXPERIMENTS:
        if exp_name == baseline_key or exp_name not in summary:
            continue
        print(f"\n--- {exp_name} vs baseline ---")
        for key, label in key_metrics:
            if key in summary[baseline_key] and key in summary[exp_name]:
                base_vals = summary[baseline_key][key]["values"]
                exp_vals = summary[exp_name][key]["values"]
                if len(base_vals) == len(exp_vals) and len(base_vals) > 1:
                    t_stat, p_val = stats.ttest_rel(exp_vals, base_vals)
                    sig = "*" if p_val < 0.05 else ""
                    base_m = np.mean(base_vals)
                    exp_m = np.mean(exp_vals)
                    delta = exp_m - base_m
                    print(f"  {label:<18}: delta={delta:+.4f}, t={t_stat:.3f}, p={p_val:.4f} {sig}")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)

    if "--status" in sys.argv:
        show_status()
    elif "--summary" in sys.argv:
        generate_summary()
    elif "--resume" in sys.argv:
        run_all(resume=True)
    else:
        run_all(resume=False)
