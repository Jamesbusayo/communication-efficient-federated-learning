"""Descriptive and matched-seed analysis; no invented or imputed results."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["final_test_accuracy", "final_val_accuracy", "total_bytes", "upload_bytes", "download_bytes", "network_seconds_est", "bytes_to_target"]
# Prevent accidental pooling of distinct experimental conditions.
METHOD_FIELDS = {"method", "keep_fraction", "error_feedback", "seed", "data_dir"}


def interval(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0: return dict(n=0, mean=np.nan, sd=np.nan, ci_low=np.nan, ci_high=np.nan)
    mean = float(x.mean())
    if n == 1: return dict(n=1, mean=mean, sd=np.nan, ci_low=np.nan, ci_high=np.nan)
    sd = float(x.std(ddof=1)); half = float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(n=n, mean=mean, sd=sd, ci_low=mean-half, ci_high=mean+half)


def analyze(input_root, output):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    records, curves, scenarios = [], [], {}
    for p in sorted(Path(input_root).glob("*/summary.json")):
        s = json.loads(p.read_text()); cfg = json.loads((p.parent/"config.json").read_text())
        factors = {k:v for k,v in cfg.items() if k not in METHOD_FIELDS}
        factors["execution"] = s["execution"]
        scenario = hashlib.sha256(json.dumps(factors,sort_keys=True).encode()).hexdigest()[:12]
        scenarios[scenario] = factors
        s["scenario"] = scenario
        records.append(s)
        c = pd.read_csv(p.parent/"rounds.csv"); c["scenario"]=scenario; c["variant"]=s["variant"]; c["seed"]=s["seed"]
        curves.append(c)
    if not records: raise ValueError("No completed runs found")
    df = pd.DataFrame(records)
    if df.duplicated(["scenario","variant","seed"]).any(): raise ValueError("Duplicate scenario, variant and seed")
    df.to_csv(out/"runs.csv",index=False)
    (out/"scenarios.json").write_text(json.dumps(scenarios,indent=2))
    descriptive, comparisons = [], []
    for scenario, group in df.groupby("scenario"):
        baseline = group[group.variant=="none"]
        for variant, sub in group.groupby("variant"):
            common = {"scenario":scenario,"variant":variant,"total_runs":len(sub),"target_hits":int(sub.target_reached.sum())}
            for metric in METRICS:
                descriptive.append(common | {"metric":metric} | interval(sub[metric]))
            if variant == "none" or baseline.empty: continue
            paired = sub.merge(baseline,on="seed",suffixes=("_method","_baseline"),validate="one_to_one")
            for metric in METRICS:
                diffs = paired[f"{metric}_method"]-paired[f"{metric}_baseline"]
                comparisons.append({"scenario":scenario,"variant":variant,"metric":metric,"matched_seeds":len(paired)} | interval(diffs))
        fig, ax = plt.subplots(figsize=(8,5))
        # Individual seed trajectories retain differing byte budgets and censoring.
        curve = pd.concat(curves,ignore_index=True); curve = curve[curve.scenario==scenario]
        for variant, variant_rows in curve.groupby("variant"):
            line = None
            for seed, trajectory in variant_rows.groupby("seed"):
                trajectory=trajectory.sort_values("round")
                line, = ax.plot(trajectory.cumulative_bytes/1e6,trajectory.val_accuracy*100,
                                label=variant if line is None else None, color=None if line is None else line.get_color(), alpha=.6)
        ax.set(xlabel="Cumulative model payload (MB, upload + download)",ylabel="Validation accuracy (%)",title=f"{scenario}: {scenarios[scenario]['dataset']} / {scenarios[scenario]['partition']}")
        ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f"{scenario}_accuracy_bytes.png",dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8,5))
        for variant, variant_rows in curve.groupby("variant"):
            by = variant_rows.groupby("round").val_accuracy.agg(["mean","std"])
            ax.plot(by.index,by["mean"]*100,label=variant)
        ax.set(xlabel="Communication round",ylabel="Mean validation accuracy (%)",title=scenario)
        ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f"{scenario}_accuracy_rounds.png",dpi=150); plt.close(fig)
    pd.DataFrame(descriptive).to_csv(out/"descriptive.csv",index=False)
    pd.DataFrame(comparisons,columns=["scenario","variant","metric","matched_seeds","n","mean","sd","ci_low","ci_high"]).to_csv(out/"paired_differences.csv",index=False)
    print(f"Analysed {len(df)} completed runs into {out}")
