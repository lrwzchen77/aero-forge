"""多种子预测平均，并汇总官方 Cd MARE 与同面元模型误差。"""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize_cd(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = list(d["runs"].values())
    sampling = np.mean([abs(r["cd_truth_sampled"] - r["cd_ref"]) / r["cd_ref"] for r in runs])
    model = np.mean([abs(r["cd_pred"] - r["cd_truth_sampled"]) / r["cd_ref"] for r in runs])
    signed = np.mean([(r["cd_pred"] - r["cd_truth_sampled"]) / r["cd_ref"] for r in runs])
    return {
        "n_runs": len(runs),
        "cd_mare_official": d["cd_mare"],
        "cd_mare_truth_sampling": float(sampling),
        "cd_mare_model_same_faces": float(model),
        "cd_bias_model_same_faces": float(signed),
        "pressure_rel_l2_mean": d["pressure_rel_l2_mean"],
        "shear_rel_l2_mean": d["shear_rel_l2_mean"],
    }


def ensemble(pred_dirs, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in pred_dirs[0].glob("run_*.npz"))
    for name in names:
        ys = []
        meta = None
        for d in pred_dirs:
            with np.load(d / name) as data:
                ys.append(data["y_pred"].astype(np.float64))
                if meta is None:
                    meta = {k: data[k] for k in data.files if k != "y_pred"}
        np.savez(out_dir / name, y_pred=np.mean(ys, axis=0), **meta)
    print("ensemble written to", out_dir, "runs:", len(names), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble-dirs", nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--summarize", nargs="*", default=[])
    ap.add_argument("--summary-out", type=Path)
    args = ap.parse_args()
    if args.ensemble_dirs and args.out_dir:
        ensemble([Path(p) for p in args.ensemble_dirs], args.out_dir)
    if args.summarize:
        out = {Path(p).stem: summarize_cd(p) for p in args.summarize}
        text = json.dumps(out, indent=2, ensure_ascii=False)
        print(text, flush=True)
        if args.summary_out:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            args.summary_out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
