# 课题 04 气动预测与几何检查结果摘要（C550 实测）

本文件汇总 `remote_results/` 中原始 JSON/CSV 的关键结果，供报告与复核引用。

## 1. 数据与统一 Cd 计算核对

- 数据：DrivAerML 表面数据（压力 `pMeanTrim`、三分量壁面剪切 `wallShearStressMeanTrim`、原生多边形面积），
  使用官方 `splits/manifest.json` 的 `super_scarce_train` 11 个 run（run_39/49/85/115/186/220/277/357/412/455/477）、
  验证集 4 个 run（run_4/22/56/109）、测试集 4 个 run（run_11/12/19/20）；另处理 run_1 作校验示例，共 20 个 run。
- 坐标与单位：方程高度约化为 `0.5*U_inf^2 == 756.1772`（`U_inf = 38.889 m/s`），
  `aRef` 逐车取 `geo_ref_<id>.csv`；压力与剪切单位是运动学单位（m²/s²），面积来自原生网格。
- 统一 Cd 公式（法向取流体域外法向，即指向车体内部）：
  `Cd = sum_i A_i * (p_i * n_{x,i} - tau_{x,i}) / (q_inf * aRef)`。
- 全部 20 个 run 的**全网格**积分与官方 `force_mom_<id>.csv` 的最大相对误差
  `2.19e-7`（浮点求和误差量级）；每车 70,000 点系统性面积加权抽样积分
  平均相对误差 `0.696%`、最大 `1.902%`（run_477）。明细见 `dataset_summary.csv`。

## 2. 基线对照（GeoPT-8L 微调 vs 同架构从零训练）

固定配置：Transolver 8L（n_hidden=256, n_heads=8, slice_num=32, mlp_ratio=2, 3,864,388 参数），
200 epoch、每步每车 16,000 个表面点、batch=1、AdamW lr=1e-3、OneCycleLR、seed=0、FP32/TF32；
评估使用每车 70,000 个固定面积加权采样点；输入 `/data/aero_work/repo/GeoPT/checkpoints/GeoPT_8layers.pt`
时仅替换输出头（加载 165/169 个张量）。

| 集合/指标 | GeoPT-8L 微调 | 从零训练 Transolver-8L | 相对变化 |
| --- | ---: | ---: | ---: |
| Val 压力 L2 | 0.1978 | 0.2935 | −32.6% |
| Val 壁面剪切 L2 | 0.5070 | 0.5539 | −8.5% |
| Val Cd MARE | 3.94% | 8.15% | −4.21 pp |
| Test 压力 L2 | 0.1755 | 0.2636 | −33.4% |
| Test 壁面剪切 L2 | 0.5072 | 0.5564 | −8.8% |
| Test Cd MARE | 1.07% | 5.60% | −4.53 pp |
| 训练耗时（200 epoch） | 293.5 s | 306.2 s | 单次测量 |
| 峰值显存 | 2.08 GB 分配 / 2.79 GB 保留 | 2.08 GB / 2.79 GB | 相同设置 |

测试集逐车 Cd（预测积分值 vs 官方 CFD `force_mom`）：

| run | 参考 Cd | GeoPT-8L 预测 Cd (ARE) | 从零训练预测 Cd (ARE) |
| --- | ---: | ---: | ---: |
| run_11 | 0.3159 | 0.3204 (1.44%) | 0.3398 (7.58%) |
| run_12 | 0.2629 | 0.2619 (0.40%) | 0.2757 (4.86%) |
| run_19 | 0.3038 | 0.3019 (0.65%) | 0.3206 (5.52%) |
| run_20 | 0.2752 | 0.2702 (1.81%) | 0.2874 (4.45%) |

可视化：`training_metrics.png/pdf`（训练曲线与测试指标对比）、`cd_scatter.png`（Cd 预测-参考散点）。
原始逐 epoch 曲线：`geopt8l_e200_history.csv`、`scratch8l_e200_history.csv`；
完整指标与日志：`*_metrics.json`、`*_run.log`。

## 3. GeoCheck 几何检查演示（公开 DrivAerML run_4 车模）

组委会 `case_2a` 基准车模与共享路径尚未在仓库公布，因此演示使用公开 DrivAerML `run_4/drivaer_4.stl`
作基准，验证 GeoCheck 的几何/网格/改动区域检查链路；`--ansa-calibration models/case2a.json`
会校验基准 SHA-256，对非 case_2a 基准会拒绝运行，故此处 16 项 Table 5 参数估计标注为未完成。

| 演示 | 操作 | 结果 | 证据 |
| --- | --- | --- | --- |
| 基准自检 | run_4 与自身比较 | `pass`，全部几何指标 delta=0 | `geocheck/geocheck_self_run4.json` |
| 后悬局部 +50 mm | 在 x>3.61 m 施加 C1 平滑 +50 mm 位移，intent `Rear_Overhang: positive` | `pass`，后悬 +50.00 mm、车长 +50.00 mm，region_check=pass，网格异常无增加 | `geocheck/geocheck_rear_overhang_plus50mm.json` |
| 整段平滑拉长 +50 mm（反例） | 从 x>1.30 m 起全车平滑拉长 | `fail`，region pass 但 `boundary_edges` 增加 272 | `geocheck/geocheck_global_stretch_rejected.json` |

生成候选的脚本：`../scripts/make_stretch_candidate.py`。官方 case_2a 基准到位后，按
`materials/geocheck.md` 增加 `--ansa-calibration models/case2a.json` 即可获得 16 项形变参数估计。

## 4. 结论与限制

- 在 11 个训练 run 的小样本设定下，GeoPT-8L 预训练初始化在压力场、壁面剪切和 Cd 三项指标上均优于同架构从零训练；
  其中压力 L2 与 Cd MARE 改善更明显，壁面剪切改善有限（约 9%）。
- 仅 4 个测试 run、单随机种子、单次训练；Cd 预测误差明显小于场误差，可能来自空间误差在积分中相互抵消，
  不能据此推断局部流场已足够准确。全部结果为计算预测，未经过 CFD/风洞独立复核。
- 壁面剪切 L2 仍在 0.5 左右，说明当前小样本与 16k 点/步训练尚不足以精确刻画分离与摩擦细节。
