#!/usr/bin/env python3
import csv, json, difflib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
J, W, C = (ROOT / "06_analysis" / x for x in ("json", "weights", "csv"))
MODELS = ("mnv2", "yolov8n")
VARIANTS = ("M0_fp32", "M1_fp16", "M2_int8dyn", "M3_int8full_calA",
            "M4_int8full_calB", "M5_edgetpu_calA", "M6_edgetpu_calB")
CHECKS = ("description_present", "metadata_present", "original_names_kept",
          "signatures_named", "activation_quant_params",
          "framework_or_toolchain_strings")
SEED, NBOOT = 20261109, 1000

def loadj(p):
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())

def loadc(p):
    if not p.exists():
        raise FileNotFoundError(p)
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def writec(p, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {p}")
    with p.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def ops(d):
    return [x["op"] for x in d["ops"]
            if x["op"] not in ("QUANTIZE", "DEQUANTIZE")]

def sr_score(a, b):
    x, y = ops(a), ops(b)
    if not x:
        raise ValueError("Baseline has no compute operations")
    sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
    matched = sum(z.size for z in sm.get_matching_blocks())
    return matched / len(x), len(x), matched

def cosine(a, b):
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    if den == 0:
        return 1.0 if np.array_equal(x, y) else 0.0
    return float(np.dot(x, y) / den)

def blob_rate(model, variant):
    cal = "calA" if variant.endswith("calA") else "calB"
    p = C / f"{model}_{variant.split('_')[0]}_edgetpu_{cal}_blob_search.csv"
    rows = loadc(p)
    if len(rows) != 1:
        raise ValueError(f"Expected one blob-search row: {p}")
    return float(rows[0]["hit16_any"])

def pr_score(model, variant, base, var):
    with np.load(W / f"{model}_M0_fp32.npz", allow_pickle=False) as bz, \
         np.load(W / f"{model}_{variant}.npz", allow_pickle=False) as vz:
        base_keys = sorted((k for k in bz.files if k.endswith("_w")),
                           key=lambda k: int(k[:3]))
        total = sum(bz[k].size for k in base_keys)
        if not total:
            raise ValueError(f"No baseline weight parameters: {model}")
        br, vr = base["weighted"], var["weighted"]
        bs = [tuple(r.get("shape", ())) for r in br]
        vs = [tuple(r.get("shape", ())) for r in vr]
        sm = difflib.SequenceMatcher(None, bs, vs, autojunk=False)
        pairs = []
        for block in sm.get_matching_blocks():
            for off in range(block.size):
                a, b = block.a + off, block.b + off
                bk, vk = f"{int(br[a]['k']):03d}_w", f"{int(vr[b]['k']):03d}_w"
                if (bk in bz.files and vk in vz.files
                        and bz[bk].shape == vz[vk].shape):
                    pairs.append((bk, vk))
        used, weighted = set(), 0.0
        for bk, vk in pairs:
            if bk not in used:
                weighted += bz[bk].size * cosine(bz[bk], vz[vk])
                used.add(bk)
        direct = sum(bz[k].size for k in used)
        unparsed = total - direct
        hit = None
        if unparsed:
            custom = any(str(o.get("op", "")).startswith("CUSTOM")
                         for o in var.get("ops", []))
            hit = blob_rate(model, variant) if custom else 0.0
        return ((weighted + unparsed * (hit or 0.0)) / total,
                total, direct, unparsed, hit)

def bootstrap(rows, model, variant):
    seed = SEED + sum(map(ord, model + variant))
    vals = np.array([float(r["raw_output_cosine_similarity"]) for r in rows
                     if r["model"] == model and r["variant"] == variant.split("_", 1)[0]])
    if not len(vals):
        return dict(model=model, variant=variant, n=0, mean=None,
                    ci95_low=None, ci95_high=None, resamples=NBOOT,
                    seed=seed, status="not available in per-image output data")
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(NBOOT, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(model=model, variant=variant, n=len(vals), mean=float(vals.mean()),
                ci95_low=float(lo), ci95_high=float(hi), resamples=NBOOT,
                seed=seed, status="bootstrap percentile 95% CI")

def main():
    ids = loadc(C / "stage6g_identity_ranks.csv")
    idmap = {(r["model"], r["variant"].removeprefix(r["model"] + "_")): float(r["identity_score"]) for r in ids}
    image_rows = loadc(C / "stage6d_output_similarity_per_image.csv")
    allrows, bootrows, sensrows, model_summary = [], [], [], {}

    for model in MODELS:
        base = loadj(J / f"{model}_M0_fp32.json")
        rows = []
        for variant in VARIANTS:
            d = loadj(J / f"{model}_{variant}.json")
            sr, nops, matched = sr_score(base, d)
            pr, nparams, direct, unparsed, hit = pr_score(model, variant, base, d)
            ident = idmap[(model, variant)]
            checklist = d.get("me_checklist") or {}
            if set(checklist) != set(CHECKS):
                raise ValueError(f"Unexpected metadata checklist: {model} {variant}")
            present = sum(bool(checklist[k]) for k in CHECKS)
            me = present / len(CHECKS)
            row = dict(model=model, variant=variant, SR=sr, PR=pr, ID=ident,
                       ME=me, LS=(sr + pr + ident + me) / 4,
                       compute_ops_M0=nops, matched_compute_ops=matched,
                       baseline_weight_parameters=nparams,
                       directly_compared_weight_parameters=direct,
                       unparsed_weight_parameters=unparsed,
                       blob_hit16_rate=hit, metadata_items_present=present,
                       metadata_items_total=len(CHECKS))
            rows.append(row)
            allrows.append(row)
            bootrows.append(bootstrap(image_rows, model, variant))

        writec(C / f"{model}_scores.csv", rows)
        sub = ("SR", "PR", "ID", "ME")
        full = [r["variant"] for r in sorted(rows, key=lambda x: (-x["LS"], x["variant"]))]
        for drop in sub:
            ranked = sorted(rows, key=lambda x: (
                -np.mean([x[s] for s in sub if s != drop]), x["variant"]))
            order = [r["variant"] for r in ranked]
            sensrows.append(dict(model=model, dropped_subscore=drop,
                                 ranking_changed_vs_full_LS=(order != full),
                                 full_LS_order=";".join(full),
                                 sensitivity_order=";".join(order)))
        model_summary[model] = dict(scores=rows, full_LS_order=full,
            build_noise="unassessable: one recorded build timestamp per model; no repeated-build hashes")

    writec(C / "stage8_scores.csv", allrows)
    writec(C / "stage8_output_bootstrap_ci.csv", bootrows)
    writec(C / "stage8_weighting_sensitivity.csv", sensrows)
    summary = dict(
        protocol="Test 1 Protocol, Stage 8",
        scoring="LS is the unweighted mean of SR, PR, ID and ME; all four subscores are retained.",
        models=model_summary,
        output_similarity_uncertainty=bootrows,
        uncertainty_and_limits=dict(
            build_noise="Unassessable: only one build timestamp per model; no repeated-build hashes.",
            calibration_replicates="M3/M4 and M5/M6 remain separate; never averaged.",
            output_probe="1000-resample percentile 95% bootstrap intervals from per-image raw-output cosine; missing data receives no interval.",
            model_comparison="Models scored and ranked separately.",
            board_replication="Only one Raspberry Pi Stage 7.3 run evidenced; Stage 7.4 second-board replication not performed.",
            weighting_sensitivity="See stage8_weighting_sensitivity.csv.",
            limitations=[
                "One converter/compiler toolchain.", "Two small vision models.",
                "Simple sampled byte-window search; zero hits do not prove non-recoverability.",
                "Composite score depends on equal weighting.",
                "One USB Coral form factor.",
                "Scores describe recovery by methods used, not a security guarantee."
            ]))
    (J / "stage8_scoring_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Stage 8 outputs written:")
    for p in (C / "mnv2_scores.csv", C / "yolov8n_scores.csv",
              C / "stage8_scores.csv", C / "stage8_output_bootstrap_ci.csv",
              C / "stage8_weighting_sensitivity.csv", J / "stage8_scoring_summary.json"):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size} bytes")

if __name__ == "__main__":
    main()
