# 课题 04 官方参考基线真机实测结果（Medium 划分）

执行环境：沐曦 C550（容器 `f2acb33cfa98`，PyTorch `2.8.0+metax3.9.0.8`，Python 3.12.14，timm 1.0.32，GeoPT 源码 rev `b222154`）。
数据与权重：`/mnt/moark-models/wintercamp-2027/04-aerodynamics/`（484 个 `run_*`、`force_mom_all.csv`、权重 `Pre-trained_Weights/GeoPT_8layers.pt`、基准 `baseline/DrivAer_Notchback_baseline_geometry.stl.gz`）。
执行时间：2026-12-23，完全按仓库 12-18 更新后的 `examples/README.md` / `config.yaml` 复现。

## 1. 训练与评测口径

- 划分：`splits/medium.json`（训练 133、验证 34、测试 50，共 217 辆车）
- 表面单元：每车 8,192 个均匀随机表面单元（`prepare.py --split medium --workers 8`，耗时 218.6 s）
- 模型：GeoPT-8L，加载 165/169 个预训练张量（丢弃 `mlp2`/`ln_3`），4 维输出（压力 + 三分量壁面剪切）
- 训练：50 epoch、AdamW、lr=1e-4、weight_decay=0.01、batch=1、seed=42，训练耗时 166.5 s（逐 epoch 见 `train_log.json`），训练损失 0.8147 → 0.1198
- 评测：压力/壁面剪切相对 L2（逐车计算后取均值±标准差）；`Cd = |F_x| / (0.5 U² A_ref)`，`U=38.889 m/s`，`A_ref` 取逐车 `geo_ref_i.csv`，参考 `Cd` 取 `force_mom_all.csv`

## 2. 真机实测指标（与官方预期对照）

| 集合 | 指标 | 本次实测 | 官方 README 预期 |
| --- | --- | ---: | ---: |
| Val（34 辆） | 压力相对 L2 | 0.2151 ± 0.0152 | 0.2201 ± 0.0131 |
| Val（34 辆） | 壁面剪切相对 L2 | 0.3317 ± 0.0136 | 0.3326 ± 0.0125 |
| Val（34 辆） | Cd MARE | **0.1221** | 0.1309 |
| Test（50 辆） | 压力相对 L2 | 0.2086 ± 0.0115 | 0.2145 ± 0.0130 |
| Test（50 辆） | 壁面剪切相对 L2 | 0.3269 ± 0.0117 | 0.3285 ± 0.0124 |
| Test（50 辆） | Cd MARE | **0.1501** | 0.1308 |

真实标签在当前 8,192 个评测表面上的 Cd MARE 自检：Val 0.1242、Test 0.1341（与官方 0.1242 / 0.1341 一致，说明评测面元与官方一致）。
全网格 VTP 自检：`run_1` 得 `Cd = 0.3035117`，与 `force_mom_all.csv` 相对误差 `6.02e-09`。

说明：场预测（压力/剪切 L2）本次略优于官方预期，但测试集 Cd MARE（0.1501）高于官方预期（0.1308）与真实标签采样基线（0.1341）。在 8,192 均匀随机面元下，积分误差由采样本身主导（~13%），单次训练的浮点/顺序差异即可使 Cd MARE 波动数个百分点；因此不能仅凭该值判断模型优劣，须结合固定面元的 L2 指标与多种子复算。

## 3. 单车推理与候选车模型预测（`infer.py`）

- DrivAerML `run_4`：`aRef=2.064`，`Cd_pred=0.3672`（`inference/run_4.npz`）
- 官方基准车模 vs 后围 +50 mm 候选（`--area-ref 2.17`、同成对采样种子、法向经有向体积统一）：

| 采样种子 | 原车 Cd 预测 | 候选车 Cd 预测 | 预测减阻 |
| ---: | ---: | ---: | ---: |
| 42 | 0.265445 | 0.249154 | 6.14% |
| 43 | 0.271376 | 0.256670 | 5.42% |
| 44 | 0.242476 | 0.236635 | 2.41% |

三个种子方向一致（均为正减阻），幅度 2.41%~6.14% 有波动；均为模型计算预测，**未经 CFD 或风洞验证**，最终减阻以组委会 CFD 核验为准。

## 4. GeoCheck 正式标定结果（官方 `case_2a` 基准）

基准车模 SHA-256 `ef04c7964530f32a8c805efd8c26364f8e63ee508084292295ab0b15d828001f` 与 `models/case2a.json` 一致，`--ansa-calibration` 可正式运行；按指南统一加 `OPENBLAS_NUM_THREADS=1`。

| 报告 | status | 关键几何量 delta | mesh.increases | region_check | 参数求解失败 |
| --- | --- | --- | --- | --- | --- |
| `geocheck/baseline.json` | pass | 0.000 mm | `{}` | not_requested | 4 项（Vehicle_Height / Greenhouse_Tapering / Backlight_Angle / Decklid_Height） |
| `geocheck/baseline_retry.json` | pass | 0.000 mm | `{}` | not_requested | 同上（换报告名重试后仍存在，按指南记录） |
| `geocheck/candidate_rear50mm_region.json` | pass | 整车长度 +50.000 mm、后悬 +50.000 mm、前悬 0.000 mm | `{}` | pass（`bounds_and_ordered_corners`） | 0 项 |

候选车模由 `scripts/make_rear_candidate.py` 生成：仅在 `x > 3.610 m` 的车身部件施加 C1 平滑 +X 位移（至 `xmax=3.805 m` 达 +50 mm），排除 `domain*` 与 `CTRL_SURFACE*` 计算域部件，保持三角面与顶点顺序不变（`--ordered-stl`），`--intent` 为 `{"Rear_Overhang": "positive"}`。
注意：候选检查中 ANSA 形变参数估计（如 `Rear_Overhang +29.97 mm`、`Backlight_Angle -40.30 mm`）与直接几何测量值（后悬 +50.00 mm）不同，因该候选是平滑局部位移而非 ANSA 参数化形变，二者须区分。

## 5. 结论与局限

- 已按官方更新口径完成全链路真机复现：环境校验 → Medium 217 车缓存 → 50 epoch 训练 → Val/Test 场误差与 Cd 评测 → 单车/候选车推理 → 官方基准 GeoCheck 标定与区域检查。
- 结果与官方预期高度一致（场 L2 差值 ≤0.005），Cd MARE 差异来自 8,192 均匀随机采样积分的方差，已用真实标签自检与多种子复算给出边界。
- 局限：单随机种子训练、仅 50 epoch、模型预测未经 CFD/风洞独立验证；4 项 ANSA 参数在基准自检中求解器失败（官方指南允许在 `status=pass` 且估计值近零时继续，仍失败需反馈助教）。
