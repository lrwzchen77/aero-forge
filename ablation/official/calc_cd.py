"""从表面压力、壁面剪切预测计算整车 Cd 与三项误差的参考脚本。

约定（与 DrivAerML / 赛题说明一致）：
- 来流速度 U = 38.889 m/s，压力为运动学压力 p/rho，壁面剪切为运动学剪切应力 tau/rho（密度取 1）；
- 参考面积 A_ref 取每辆车 run_i/geo_ref_i.csv 中的 aRef；
- 阻力合力 F_x = sum(area * (-p * n_x + tau_x))，n 为表面网格面元的单位法向；
- Cd = |F_x| / (0.5 * U^2 * A_ref)。

批量评测从每辆车的 NPZ 读取 cell_id 和 y_pred (N, 4)，
以课程缓存中的采样顺序、几何和真实标签为准。单车复算使用文件内的积分权重。

示例：
    python calc_cd.py --config config.yaml --eval-split val
    python calc_cd.py --config config.yaml --eval-split test
    python calc_cd.py --config config.yaml --self-check-vtp 1
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml


def load_cfd_cd(path):
    """读取 force_mom_all.csv 的 Cd（与 geo_ref 中的 aRef 对应）。"""
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            run = row.get("run", row.get("Run"))
            cd = row.get("cd", row.get("Cd"))
            if run is not None and cd is not None:
                result[int(run)] = float(cd)
    return result


def load_a_ref(data_root, run_id):
    """读取 run_i/geo_ref_i.csv 中的 aRef。"""
    path = Path(data_root) / f"run_{run_id}" / f"geo_ref_{run_id}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    return float(row["aRef"])


def drag_summary(y, normal, weights, velocity, area_ref):
    """按实际积分权重计算有符号的两项力，再对合力取绝对值。"""
    y, normal, weights = [np.asarray(v, dtype=np.float64) for v in (y, normal, weights)]
    if not (len(y) and y.shape == (len(y), 4) and normal.shape == (len(y), 3)
            and weights.shape == (len(y),)):
        raise ValueError("预测值、法向和积分权重的形状不匹配")
    if not all(np.isfinite(v).all() for v in (y, normal, weights, velocity, area_ref)):
        raise ValueError("输入包含非有限数值")
    if velocity <= 0 or area_ref <= 0 or np.any(weights < 0) or not weights.any():
        raise ValueError("请检查来流速度、参考面积和积分权重")
    pressure = float(np.sum(-weights * y[:, 0] * normal[:, 0]))
    shear = float(np.sum(weights * y[:, 1]))
    return {"fx_pressure": pressure, "fx_shear": shear,
            "velocity": velocity, "area_ref": area_ref,
            "cd_pred": abs(pressure + shear) / (0.5 * velocity ** 2 * area_ref)}


def cd_from_fields(y, normal, area, velocity, area_ref, ncell=None):
    scale = 1.0 if ncell is None else float(ncell) / len(y)
    return drag_summary(y, normal, area * scale, velocity, area_ref)["cd_pred"]


def evaluate_file(path, velocity, area_ref=None):
    with np.load(path) as data:
        if area_ref is None:
            area_ref = float(data["area_ref"])
        if "integration_weight" in data:
            weights = data["integration_weight"]
        else:
            weights = data["area"].astype(float) * (int(data["ncell"]) / len(data["area"]))
        return drag_summary(data["y_pred"], data["normal"], weights, velocity, area_ref)


def full_cd_from_vtp(data_root, run_id, velocity):
    from prepare import parse_vtp

    data = parse_vtp(Path(data_root) / f"run_{run_id}" / f"boundary_{run_id}.vtp")
    points = data["Points"].reshape(-1, 3).astype(np.float64)
    conn = data["connectivity"]
    offsets = data["offsets"]
    lengths = offsets - np.r_[0, offsets[:-1]]
    group_start = np.r_[0, np.cumsum(lengths)[:-1]]
    vertices = points[conn]
    flat = np.arange(len(vertices))
    ends = flat + 1 == np.repeat(np.cumsum(lengths), lengths)
    next_idx = np.where(ends, np.repeat(group_start, lengths), flat + 1)
    crosssum = np.add.reduceat(
        np.cross(vertices, vertices[next_idx]), group_start, axis=0
    )
    norm = np.linalg.norm(crosssum, axis=1)
    normal_x = crosssum[:, 0] / np.maximum(norm, 1e-12)
    area = 0.5 * norm
    y = np.column_stack([
        data["pMeanTrim"],
        data["wallShearStressMeanTrim"].reshape(-1, 3),
    ])
    normal = np.column_stack([normal_x, np.zeros_like(normal_x), np.zeros_like(normal_x)])
    area_ref = load_a_ref(data_root, run_id)
    return cd_from_fields(y, normal, area, velocity, area_ref, ncell=len(y))


def evaluate_predictions(pred_dir, run_ids, data_root, cfd_cd, velocity, cache_dir):
    runs = {}
    pressure_l2 = []
    shear_l2 = []
    truth_cd_errors = []
    for run_id in run_ids:
        path = Path(pred_dir) / f"run_{run_id}.npz"
        if not path.exists():
            raise FileNotFoundError(f"缺少预测文件：{path}")
        with np.load(path) as data, np.load(Path(cache_dir) / path.name) as ref:
            if not np.array_equal(data["cell_id"], ref["cell_id"]):
                raise ValueError(f"{path} 的面元编号或顺序与评测缓存不一致")
            y_pred = data["y_pred"].astype(np.float64)
            y_true = ref["y"].astype(np.float64)
            normal = ref["normal"].astype(np.float64)
            area = ref["area"].astype(np.float64)
            ncell = int(ref["ncell"])
        area_ref = load_a_ref(data_root, run_id)
        cd_pred = cd_from_fields(y_pred, normal, area, velocity, area_ref, ncell)
        cd_ref = cfd_cd[run_id]
        p_l2 = np.linalg.norm(y_pred[:, 0] - y_true[:, 0]) / np.linalg.norm(y_true[:, 0])
        tau_l2 = np.linalg.norm(y_pred[:, 1:] - y_true[:, 1:]) / np.linalg.norm(y_true[:, 1:])
        pressure_l2.append(float(p_l2))
        shear_l2.append(float(tau_l2))
        cd_truth = cd_from_fields(y_true, normal, area, velocity, area_ref, ncell)
        err = abs(cd_truth - cd_ref) / cd_ref
        truth_cd_errors.append(err)
        runs[f"run_{run_id}"] = {
            "aRef": area_ref, "cd_pred": cd_pred, "cd_ref": cd_ref,
            "cd_rel_error": abs(cd_pred - cd_ref) / cd_ref,
            "pressure_rel_l2": float(p_l2), "shear_rel_l2": float(tau_l2),
            "cd_truth_sampled": cd_truth, "cd_truth_rel_error": err,
        }
    summary = {"runs": runs, "n_runs": len(runs)}
    if pressure_l2:
        summary["pressure_rel_l2_mean"] = float(np.mean(pressure_l2))
        summary["pressure_rel_l2_std"] = float(np.std(pressure_l2))
        summary["shear_rel_l2_mean"] = float(np.mean(shear_l2))
        summary["shear_rel_l2_std"] = float(np.std(shear_l2))
    errors = [r["cd_rel_error"] for r in runs.values() if "cd_rel_error" in r]
    if errors:
        summary["cd_mare"] = float(np.mean(errors))
        summary["cd_median_relative_error"] = float(np.median(errors))
    if truth_cd_errors:
        summary["cd_mare_truth_labels"] = float(np.mean(truth_cd_errors))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--eval-split", choices=("val", "test"), default="val")
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-check-vtp", type=int, nargs="+", help="用完整 VTP 真实场计算 Cd 进行自检")
    parser.add_argument("--prediction", type=Path, help="复算 infer.py 输出的单车 npz")
    parser.add_argument("--area-ref", type=float, help="覆盖单车文件中的参考面积")
    args = parser.parse_args()
    if args.area_ref is not None and not args.prediction:
        parser.error("--area-ref 仅用于 --prediction")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_dir = args.config.resolve().parent
    eval_cfg = cfg.get("evaluation", {})
    velocity = float(eval_cfg.get("velocity", 38.889))
    if args.prediction:
        print(json.dumps(evaluate_file(args.prediction, velocity, args.area_ref), indent=2))
        return
    data_root = cfg["data_root"]
    cfd_cd = load_cfd_cd(Path(data_root) / "force_mom_all.csv")

    if args.self_check_vtp:
        for run_id in args.self_check_vtp:
            cd = full_cd_from_vtp(data_root, run_id, velocity)
            ref = cfd_cd.get(run_id)
            print(f"run_{run_id}: cd_full_mesh={cd:.7f} cd_ref={ref:.7f} "
                  f"rel_error={abs(cd-ref)/ref:.2e}")
        return

    split_file = base_dir / cfg.get("splits_dir", "splits") / f"{cfg['split']}.json"
    split = yaml.safe_load(split_file.read_text(encoding="utf-8"))
    run_ids = sorted(int(s.split("_")[-1]) for s in split[args.eval_split])
    work_dir = Path(cfg["work_dir"])
    pred_dir = args.predictions_dir or work_dir / "predictions" / args.eval_split
    summary = evaluate_predictions(pred_dir, run_ids, data_root, cfd_cd, velocity, work_dir / "cache")

    out = args.output or (
        work_dir / "results" / f"{cfg['train']['save_name']}_{args.eval_split}_cd.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.eval_split}] pressure L2={summary['pressure_rel_l2_mean']:.6f} "
          f"shear L2={summary['shear_rel_l2_mean']:.6f} "
          f"Cd MARE={summary['cd_mare']:.6f}")
    if "cd_mare_truth_labels" in summary:
        print(f"[{args.eval_split}] 真实标签在当前评测表面上的 Cd MARE 自检 = "
              f"{summary['cd_mare_truth_labels']:.6f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
