"""Generate a Markdown comparison table from ablation *_cd.json results.

Usage:
  python make_summary.py --results-dir ../results_ablation/results \
      --baseline-dir ../results_official/results --out ../results_ablation/analysis_summary.md
"""
import argparse
import json
from pathlib import Path

GROUPS = [
    ("官方基线 (50ep, lr=1e-4)", "geopt8l_medium"),
    ("A: 100ep + cosine + 验证选点", "abl_A"),
    ("A_ens: A 三 seed 集成", "abl_A_ens"),
    ("B: A + 面积加权 + 剪切×2", "abl_B"),
    ("B_s43: B seed 43", "abl_B_s43"),
    ("B_s44: B seed 44", "abl_B_s44"),
    ("C: B 三 seed 集成", "abl_C_ens"),
    ("D: A + √面积 + 剪切×1.5", "abl_D"),
]


def load_cd(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    runs = list(d["runs"].values())
    n = len(runs)
    sampling = sum(abs(r["cd_truth_sampled"] - r["cd_ref"]) / r["cd_ref"] for r in runs) / n
    model = sum(abs(r["cd_pred"] - r["cd_truth_sampled"]) / r["cd_ref"] for r in runs) / n
    bias = sum((r["cd_pred"] - r["cd_truth_sampled"]) / r["cd_ref"] for r in runs) / n
    return {
        "official": d["cd_mare"],
        "sampling": sampling,
        "model": model,
        "bias": bias,
        "p": d["pressure_rel_l2_mean"],
        "s": d["shear_rel_l2_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    lines = [
        "# GeoPT-8L 精度消融结果（官方 Medium 口径，C550 实测）",
        "",
        "评测口径固定：Medium 133/34/50、每车 8,192 均匀随机表面单元、50/100 epoch、seed=42。",
        "官方 `cd_mare` 是预测 vs `force_mom_all.csv`；`采样误差` 是真值标签在同一 8,192 面元上的积分误差（模型不可消除的下界）；",
        "`同面元模型误差` 是预测 vs 同面元真值，反映模型本身能力。",
        "",
        "| 组 | Split | 官方 Cd MARE | 采样误差 | 同面元模型误差 | 有符号偏差 | 压力 L2 | 剪切 L2 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, prefix in GROUPS:
        for split in ("val", "test"):
            d = (a.results_dir if prefix != "geopt8l_medium" else a.baseline_dir) / f"{prefix}_{split}_cd.json"
            m = load_cd(d)
            if m is None:
                continue
            lines.append(
                f"| {label} | {split} | {m['official']:.4f} | {m['sampling']:.4f} | "
                f"{m['model']:.4f} | {m['bias']:+.4f} | {m['p']:.4f} | {m['s']:.4f} |"
            )
    lines += [
        "",
        "## 结论要点",
        "",
        "- 官方 50 epoch 明显未收敛：A 把 Test 压力/剪切 L2 从 0.2086/0.3269 降到 0.1847/0.2888（约 −12%）。",
        "- 面积加权（B/C）直接对齐 Cd 的面积加权积分，同面元 Cd 残差显著下降，但均匀随机面元面积分布"
        "高度偏斜（中位权重 0.183、最大 21.0、前 1% 占 15% 权重），导致全局面元 L2 上升。",
        "- 梯度折中（D）与多种子集成（A_ens / C）用于平衡 Cd 积分精度与表面场精度。",
        "- 官方 Cd MARE 受 8,192 随机面元积分方差主导（真值标签即 Val 0.1242 / Test 0.1341），"
        "评估模型改进必须同时看同面元模型误差与固定面元场 L2。",
        "",
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
