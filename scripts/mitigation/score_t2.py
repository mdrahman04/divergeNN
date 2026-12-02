#!/usr/bin/env python3
"""Stage 9 aggregation and figures for DNS_LASR Test 1 Mitigation."""
import argparse
import glob
import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("mnv2", "yolov8n", "mnv1")
ATTACKS = ("A1", "A2", "A3")


def boot(x, n=5000, seed=0, statistic="mean"):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return np.nan, np.nan, np.nan
    fn = np.mean if statistic == "mean" else np.median
    point = float(fn(x))
    if len(x) < 2:
        return point, np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = np.array([fn(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return point, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def security(root, models):
    rows = []
    pattern = re.compile(r"^(mnv1|mnv2|yolov8n)_(V[0-3])_s(\d+)_all\.json$")
    for path in sorted(glob.glob(os.path.join(root, "attacks", "*_all.json"))):
        name = os.path.basename(path)
        match = pattern.fullmatch(name)
        if not match:
            continue
        model, variant, seed = match.group(1), match.group(2), int(match.group(3))
        if model not in models:
            continue
        data = load_json(path)
        parent = data["parent"]
        for attack, values in data["attacks"].items():
            if attack not in ATTACKS:
                continue
            parent_ref = values.get("per_ref", {}).get(parent, {})
            rows.append({
                "model": model, "variant": variant, "seed": seed,
                "attack": attack, "ID": values.get("ID"),
                "W_parent": values.get("W_parent"),
                "W_best_wrong": values.get("W_best_wrong"),
                "margin": values.get("margin"),
                "frac_hi": parent_ref.get("frac_hi")
            })
    raw = pd.DataFrame(rows)
    out = []
    if raw.empty:
        return raw
    for (model, variant, attack), group in raw.groupby(["model", "variant", "attack"]):
        rec = {"model": model, "variant": variant, "attack": attack, "n": len(group)}
        for col in ("ID", "W_parent", "W_best_wrong", "margin", "frac_hi"):
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            mean, lo, hi = boot(vals, seed=abs(hash((model, variant, attack, col))) % (2**32))
            rec[col], rec[col + "_lo"], rec[col + "_hi"] = mean, lo, hi
        out.append(rec)
    return pd.DataFrame(out)


def latency(root, models):
    rows = []
    for path in glob.glob(os.path.join(root, "device", "**", "*.json"), recursive=True):
        if path.endswith("_outputs.json"):
            continue
        try:
            data = load_json(path)
            if not all(k in data for k in ("model", "variant", "median_ms", "p95_ms", "rss_mb")):
                continue
            if data["model"] not in models:
                continue
            rows.append({
                "model": data["model"], "variant": data["variant"],
                "file": os.path.relpath(path, os.path.join(root, "device")),
                "median_ms": float(data["median_ms"]),
                "p95_ms": float(data["p95_ms"]),
                "rss_mb": float(data["rss_mb"]),
                "throttled": data.get("throttled_after")
            })
        except (ValueError, OSError, KeyError, TypeError):
            continue
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw
    out = []
    for (model, variant), group in raw.groupby(["model", "variant"]):
        med, lo, hi = boot(group.median_ms, statistic="median",
                           seed=abs(hash((model, variant))) % (2**32))
        out.append({
            "model": model, "variant": variant, "n": len(group),
            "median_ms": med, "lo": lo, "hi": hi,
            "p95_ms": group.p95_ms.mean(), "rss_mb": group.rss_mb.mean(),
            "any_throttled": any(x not in ("throttled=0x0", None) for x in group.throttled)
        })
    result = pd.DataFrame(out)
    baseline = result[result.variant == "V0"].set_index("model").median_ms
    result["slowdown_vs_V0"] = result.apply(
        lambda row: row.median_ms / baseline.get(row.model, np.nan), axis=1)
    return result


def agreement(root, models):
    rows = []
    device = os.path.join(root, "device")
    for model in models:
        refpath = os.path.join(device, f"{model}_V0_s0_outputs.npz")
        if not os.path.exists(refpath):
            continue
        with np.load(refpath) as ref:
            ref_arrays = [ref[k].copy() for k in ref.files]
        for path in sorted(glob.glob(os.path.join(device, f"{model}_V[123]_*_outputs.npz"))):
            with np.load(path) as candidate:
                cand_arrays = [candidate[k].copy() for k in candidate.files]
            if len(ref_arrays) != len(cand_arrays):
                print(f"WARNING: probe count mismatch; skipped {path}")
                continue
            pairs = list(zip(ref_arrays, cand_arrays))
            if any(a.shape != b.shape for a, b in pairs):
                print(f"WARNING: output shape mismatch; skipped {path}")
                continue
            top1 = np.mean([np.argmax(a.ravel()) == np.argmax(b.ravel()) for a, b in pairs])
            mad = np.mean([np.abs(a.astype(float) - b.astype(float)).max() for a, b in pairs])
            rows.append({
                "model": model, "file": os.path.basename(path),
                "n_probes": len(pairs), "top1_agree": float(top1),
                "max_abs_diff": float(mad), "repeat_used": 1
            })
    return pd.DataFrame(rows)


def fraction_data(root, models):
    rows = []
    for model in models:
        report_dir = os.path.join(root, "models", model, "reports")
        for fraction in (25, 50, 75):
            report_path = os.path.join(report_dir, f"V2_s1001_f{fraction}.json")
            if not os.path.exists(report_path):
                continue
            report = load_json(report_path)
            coverage = float(report["coverage"])
            for attack in ("A1", "A2"):
                attack_path = os.path.join(root, "attacks", f"{model}_V2_s1001_f{fraction}_{attack}.json")
                if not os.path.exists(attack_path):
                    continue
                data = load_json(attack_path)
                values = data["attacks"][attack]
                rows.append({
                    "model": model, "fraction_label": fraction,
                    "coverage": coverage, "attack": attack,
                    "W_parent": values.get("W_parent"),
                    "margin": values.get("margin"),
                    "ID": values.get("ID")
                })
    return pd.DataFrame(rows)


def coverage_data(root, models):
    rows = []
    for model in models:
        report_dir = os.path.join(root, "models", model, "reports")
        for path in sorted(glob.glob(os.path.join(report_dir, "V2_s*.json"))):
            name = os.path.basename(path)
            if not re.fullmatch(r"V2_s\d+\.json", name):
                continue
            report = load_json(path)
            row = {"model": model, "seed": report.get("seed"),
                   "coverage": report.get("coverage", np.nan)}
            row.update(report.get("frozen_reasons", {}))
            rows.append(row)
    return pd.DataFrame(rows)


def make_figures(root, results, models):
    outdir = os.path.join(root, "results")
    sec, lat, frac = results["security"], results["latency"], results["fraction"]

    # Figure 1: measured W_parent by variant and attack, with seed bootstrap CIs.
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = sec[sec.model == model]
        variants = [v for v in ("V0", "V1", "V2", "V3") if v in set(sub.variant)]
        x = np.arange(len(variants))
        width = 0.23
        for i, attack in enumerate(ATTACKS):
            vals, lows, highs = [], [], []
            for variant in variants:
                hit = sub[(sub.variant == variant) & (sub.attack == attack)]
                if hit.empty:
                    vals.append(np.nan); lows.append(np.nan); highs.append(np.nan)
                else:
                    r = hit.iloc[0]
                    vals.append(r.W_parent)
                    lows.append(r.W_parent - r.W_parent_lo if pd.notna(r.W_parent_lo) else 0)
                    highs.append(r.W_parent_hi - r.W_parent if pd.notna(r.W_parent_hi) else 0)
            ax.bar(x + (i - 1) * width, vals, width, label=attack,
                   yerr=np.array([lows, highs]), capsize=3)
        ax.set_title(model); ax.set_xticks(x); ax.set_xticklabels(variants)
        ax.set_ylabel("W_parent"); ax.set_ylim(bottom=0); ax.legend()
    fig.suptitle("Figure 1 — Parent weight similarity by measured variant and attacker")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure1_weight_similarity.png"), dpi=180)
    plt.close(fig)

    # Figure 2: fraction-sweep dose response; x is report-derived achieved coverage.
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = frac[frac.model == model]
        for attack in ("A1", "A2"):
            s = sub[sub.attack == attack].sort_values("coverage")
            if not s.empty:
                ax.plot(s.coverage * 100, s.W_parent, marker="o", label=f"{attack} W_parent")
                ax.plot(s.coverage * 100, s.margin, marker="x", linestyle="--", label=f"{attack} margin")
        ax.set_title(model); ax.set_xlabel("Permutation coverage (%)")
        ax.set_ylabel("Score"); ax.legend(fontsize=8)
    fig.suptitle("Figure 2 — Dose response against achieved permutation coverage")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure2_dose_response.png"), dpi=180)
    plt.close(fig)

    # Figure 3: latency medians and bootstrap CIs; annotate slowdown.
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = lat[lat.model == model].sort_values("variant")
        if not sub.empty:
            x = np.arange(len(sub))
            yerr = np.array([sub.median_ms - sub.lo, sub.hi - sub.median_ms])
            bars = ax.bar(x, sub.median_ms, yerr=yerr, capsize=3)
            for bar, (_, row) in zip(bars, sub.iterrows()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f"{row.slowdown_vs_V0:.2f}x", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x); ax.set_xticklabels(sub.variant)
        ax.set_title(model); ax.set_ylabel("Median latency (ms)")
    fig.suptitle("Figure 3 — Raspberry Pi latency by variant (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure3_latency.png"), dpi=180)
    plt.close(fig)

    # Figure 4: stacked counts of frozen reasons across the 30 base reports.
    cov = coverage_data(root, models)
    reason_cols = [c for c in cov.columns if c not in ("model", "seed", "coverage")]
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(models))
    for reason in reason_cols:
        vals = [cov.loc[cov.model == m, reason].fillna(0).sum() for m in models]
        if any(vals):
            ax.bar(models, vals, bottom=bottom, label=reason)
            bottom += np.asarray(vals, dtype=float)
    ax.set_ylabel("Aggregated frozen-reason count (30 reports)")
    ax.set_title("Figure 4 — Frozen reasons recorded by the variant engine")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure4_frozen_reasons.png"), dpi=180)
    plt.close(fig)

    # Figure 5: cross-seed cosine distributions from the existing 200-pair CSVs.
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in models:
        path = os.path.join(outdir, f"transfer_{model}.csv")
        if os.path.exists(path):
            frame = pd.read_csv(path)
            if "mean_cos_between_devices" in frame:
                ax.hist(frame.mean_cos_between_devices.dropna(), bins=25,
                        alpha=0.45, label=model)
    ax.set_xlabel("Mean layer cosine between different seeds")
    ax.set_ylabel("Pair count"); ax.set_title("Figure 5 — Cross-seed cosine distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure5_cross_seed_cosine.png"), dpi=180)
    plt.close(fig)


def transfer(root, model, pairs):
    from attack_ladder import weights, cos
    files = sorted(glob.glob(os.path.join(root, "models", model, "V2", f"{model}_V2_s[0-9]*.tflite")))
    files = [f for f in files if "_f" not in os.path.basename(f)]
    if len(files) < 2:
        raise RuntimeError(f"Not enough V2 models for transfer test: {model}")
    v0files = glob.glob(os.path.join(root, "models", model, "V0", "*.tflite"))
    if not v0files:
        raise RuntimeError(f"V0 model missing for {model}")
    weights_by_file = {f: weights(f) for f in files}
    w0 = weights(v0files[0])
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(pairs):
        a, b = rng.choice(len(files), 2, replace=False)
        A, B = weights_by_file[files[a]], weights_by_file[files[b]]
        between = [cos(x[1], y[1]) for x, y in zip(A, B) if x[0] == y[0]]
        parent = [cos(x[1], y[1]) for x, y in zip(A, w0) if x[0] == y[0]]
        rows.append({"a": os.path.basename(files[a]), "b": os.path.basename(files[b]),
                     "mean_cos_between_devices": np.mean(between),
                     "mean_cos_to_parent": np.mean(parent)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="t2")
    parser.add_argument("--models", default="mnv2,yolov8n,mnv1")
    parser.add_argument("--transfer")
    parser.add_argument("--pairs", type=int, default=200)
    args = parser.parse_args()
    models = args.models.split(",")
    os.makedirs(os.path.join(args.root, "results"), exist_ok=True)
    outdir = os.path.join(args.root, "results")

    if args.transfer:
        frame = transfer(args.root, args.transfer, args.pairs)
        frame.to_csv(os.path.join(outdir, f"transfer_{args.transfer}.csv"), index=False)
        print(frame.describe().to_string())
        return

    results = {
        "security": security(args.root, models),
        "latency": latency(args.root, models),
        "agreement": agreement(args.root, models),
        "fraction": fraction_data(args.root, models)
    }
    for key, filename in (
        ("security", "table_security.csv"),
        ("latency", "table_latency.csv"),
        ("agreement", "table_agreement.csv"),
        ("fraction", "table_fraction_sweep.csv")
    ):
        results[key].to_csv(os.path.join(outdir, filename), index=False)
        print(f"\n===== {filename} =====")
        print(results[key].to_string(index=False))
    make_figures(args.root, results, models)
    print("\nFigures written:")
    for i in range(1, 6):
        print(f"figure{i}_" + {
            1: "weight_similarity", 2: "dose_response", 3: "latency",
            4: "frozen_reasons", 5: "cross_seed_cosine"
        }[i] + ".png")


if __name__ == "__main__":
    main()
