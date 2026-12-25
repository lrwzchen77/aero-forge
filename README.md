# AeroForge：小样本汽车气动表面预测与几何检查工作台

> 开源项目：AeroForge ｜ 小组编号：01组 ｜ 课题方向：工程仿真
> 自拟研究题目：在有限样本与国产 GPU 上，GeoPT 几何预训练能否提升汽车表面压力/壁面剪切与风阻预测的可信度？
> 一句话：基于沐曦 C550 与 GeoPT-8L，在 DrivAerML 表面子集上完成「表面场预测 → 统一 Cd 积分 →
> 对照评测」基线，并用 GeoCheck 完成低风阻候选车模的几何检查闭环。

## 目录说明

```text
.
├── README.md                     # 本文件：项目说明、复现入口与结果摘要
├── LICENSE / CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md / THIRD_PARTY_NOTICES.md
├── .github/pull_request_template.md
├── docs/
│   ├── 开源说明.md                # 许可证与版权说明
│   ├── 实验记录.md                # 实验设计、命令、全部结果、失败记录
│   ├── 环境与卡点记录.md          # C550 环境/数据/模型/工具卡点与解决方案
│   ├── 官方参考基线复现记录.md    # 2026-12-23 按官方更新口径的 C550 全链路实测
│   ├── 官方参考基线说明.md        # 课程仓库 examples/README.md（12-18 更新）副本
│   └── geocheck.md                # 组委会 GeoCheck 几何检查指南（引用）
├── scripts/
│   ├── env.sh / setup.sh          # C550 环境变量；GeoPT 固定 commit + 权重
│   ├── download_runs.sh           # DrivAerML 表面数据下载（20 个 run）
│   ├── prep_drivaer.py / preprocess_runs.sh   # VTP 解析、法向/面积、Cd 积分、70k 采样
│   ├── train_geopt.py             # GeoPT-8L 微调 / 从零训练 + 评估
│   ├── run_geopt.sh / run_scratch.sh
│   ├── make_figures.py            # 训练曲线与指标对比图
│   ├── make_stretch_candidate.py  # GeoCheck 候选车模（后围局部 +50 mm）
│   └── collect_results.py         # 从 C550 拉取结果（密码仅读环境变量）
├── results/
│   ├── geopt8l_e200_{metrics.json,history.csv,run.log}
│   ├── scratch8l_e200_{metrics.json,history.csv,run.log}
│   ├── dataset_summary.csv / dataset_meta_summary.json / meta/
│   ├── figures/{training_metrics.pdf,png, cd_scatter.png}
│   ├── geocheck/*.json
│   └── analysis_summary.md
├── results_official/              # 按官方 Medium 口径的真机实测（2026-12-23）
│   ├── results/*.json / train_log.json / norm.json
│   ├── checkpoints/geopt8l_medium.pt   # 本地保留，*.pt 由 .gitignore 排除
│   ├── inference/*.json, *.npz    # run_4、原车/候选车 3 个种子成对复算
│   ├── geocheck/*.json            # 官方 case_2a 自检、重试、候选区域检查
│   ├── scripts/make_rear_candidate.py, intent.json
│   └── analysis_summary.md
├── ablation/                      # 官方 Medium 口径精度消融 A/A_ens/B/C/D 脚本与官方副本
│   ├── train_ablation.py / ensemble.py / make_summary.py
│   ├── run_ablation.sh / README.md / official/
│   └── 结果见 ../results_ablation/
├── results_ablation/              # 2026-12-25 C550 消融实测（含全部 *_cd.json 与对比表）
│   ├── results/*.json
│   └── analysis_summary.md
├── src/ · notebooks/              # 预留目录（代码在 scripts/）
```

## 项目简介

**AeroForge** 是在课题「04 工程仿真：用 AI 设计更节能的汽车」基础上独立命名的实践项目，聚焦
“小样本条件下，几何预训练初始化能否让表面气动预测更准确，并可靠地服务于低风阻车模筛选”这一可验证问题。
项目在**沐曦 C550** 单卡 sGPU 切片（16 GB）上完成基础任务与进阶对照，所有数据、脚本、日志、指标和
GeoCheck 报告均保存在本仓库中，可由第三方核查。

## 研究问题与目标

- **基础任务（必做）**：
  1. 在 DrivAerML 表面数据（官方 super_scarce 11 训练 / 4 验证 / 4 测试 run，每车 70,000 表面点）上，
     用 GeoPT-8L 微调预测压力与三分量壁面剪切，并用统一积分程序计算整车 `Cd`。
  2. 完成 GeoCheck 基准自检与候选车模几何检查（后围局部 +50 mm 平滑位移），保留逐项报告。
- **进阶任务（对照）**：固定数据划分、70k 评测点与 200 epoch 预算，比较 **GeoPT-8L 微调** 与
  **同架构 Transolver-8L 从零训练** 的压力 L2、壁面剪切 L2、Cd MARE、训练耗时与峰值显存。
- **验证方式**：以官方 `force_mom_<id>.csv` 校验 Cd 积分器（全网格相对误差 2.19e-7）；
  以独立测试 run 比较模型误差；以 GeoCheck 校验几何约束。所有模型输出均为**计算预测**，
  **未经 CFD 或风洞独立验证**。
- **官方口径复现（2026-12-23 新增）**：课程仓库 12-18 更新后公布了完整参考基线、共享数据与官方 `case_2a` 基准；
  已在 C550 上按官方 Medium 划分（133/34/50、每车 8,192 面元、50 epoch）完成训练/评测/单车推理与
  GeoCheck 正式标定，结果见 `results_official/` 与 `docs/官方参考基线复现记录.md`。
  两套口径评测表面不同，Cd MARE 不可直接横向比较。

## 成员与贡献

> 本组为单人小组：陈文喆任组长，承担调研、实验与整理工作。

| 学员序号 | 成员姓名 | GitLink 账号 | 分工与实际贡献 |
| --- | --- | --- | --- |
| 一号 | 陈文喆（组长） | @exile | 课题调研、方案设计、C550 实验执行、GeoCheck 检查、结果整理、仓库维护 |

实践执行与记录：在 AI 助手（WorkBuddy Agent）协助下完成资料梳理、脚本编写、C550 远程运行、
结果拉取与汇总（详见 §Agent 工具与调用记录）。

## 方法与基线

- **数据**：DrivAerML 表面 VTP（CC-BY-SA 4.0），官方 `super_scarce_train` 11 个 run 训练，
  `super_scarce_val` 中 4 个做验证、`super_scarce_test` 中 4 个做测试；另处理 run_1 做积分器校验，共 20 个 run。
- **预处理**：解析 VTP 的 base64 内联数组（`header_type='UInt64'`，前 8 字节块头），由多边形绕序
  计算面积向量与法向（与官方面积 npy 相对误差 4.7e-8）；累计面积等距分位点系统性 PPS 采样 70,000 面；
  复刻 GeoPT 坐标变换（y/z 交换、缩放至车长 5.0、去均值）。
- **模型**：GeoPT 8L 的 Transolver 骨干（n_hidden=256、n_heads=8、slice_num=32、mlp_ratio=2、
  3,864,388 参数），输入特征 7 维 `[x,y,z,0,nx,ny,nz]` + 动力学提示 `[1,0,0,0.3]`，输出 4 维
  `[p, τx, τy, τz]`；加载 `GeoPT_8layers.pt` 中除 `mlp2/ln_3` 输出头外的 165/169 个张量，重建 4 维头。
- **训练**：200 epoch，每步每车随机采样 16,000 点，batch=1，AdamW lr=1e-3、wd=1e-5，OneCycleLR，
  seed=0，FP32 + TF32；损失为解码到物理量后的相对 L2。
- **统一 Cd**：`q_inf = 756.1772`（`U_inf = 38.889 m/s`），`aRef` 取逐车 `geo_ref_<id>.csv`，
  `Cd = Σ A_i (p_i n_x,i − τ_x,i) / (q_inf·aRef)`；全网格积分与 `force_mom` 最大相对误差 2.19e-7。
- **指标**：压力相对 L2、壁面剪切相对 L2、Cd MARE（逐 run 平均）。

## 环境配置

| 项目 | 配置 |
| --- | --- |
| GPU | 1 × MetaX C550（sGPU 切片配额 16000 MiB），驱动 3.100.1，MACA 3.9.0.29 |
| CPU / 内存 / 系统 | 160 vCPU，64 GB RAM，Ubuntu 24.04（5.15.0-119），容器主机 8a1fce4d54e2 |
| Python / PyTorch | 3.12.14（/opt/conda/bin/python），torch 2.8.0+metax3.9.0.8 |
| 上游代码 / 权重 | GeoPT commit `9984f35`；`GeoPT_8layers.pt`（15.5 MB） |
| 关键兼容 | `env.sh` 显式加载 MACA 库路径；训练脚本内置 timm stub；纯 Python VTP 解析，无需 vtk/h5py |

## 数据与模型获取

```bash
# C550 上
git clone https://github.com/Physics-Scaling/GeoPT.git /data/aero_work/repo/GeoPT
git -C /data/aero_work/repo/GeoPT checkout 9984f359fd44b6332c03ca55ab2e659e0c6e899d
curl -L -o /data/aero_work/repo/GeoPT/checkpoints/GeoPT_8layers.pt \
  https://hf-mirror.com/GeoPT/GeoPT_Pretrained_Models/resolve/main/GeoPT_8layers.pt
# DrivAerML 表面数据由 scripts/download_runs.sh 从 hf-mirror 拉取（约 13 GB，不随仓库分发）
```

GeoCheck 演示用 STL：`https://hf-mirror.com/datasets/neashton/drivaerml/resolve/main/run_4/drivaer_4.stl`
（136 MB，仅本地使用）。
官方口径（12-18 更新）：数据与 `case_2a` 基准位于容器共享目录 `/mnt/moark-models/wintercamp-2027/04-aerodynamics/`，
按课程仓库 `topics/04-aerodynamics/examples/README.md` 与 `config.yaml` 复现。

## 运行命令与预期输出

```bash
# C550（/data/aero_work，脚本中的默认工作目录）
bash setup.sh
bash download_runs.sh /data/aero_work/data 39 49 85 115 186 220 277 357 412 455 477 4 22 56 109 11 12 19 20
bash preprocess_runs.sh /data/aero_work
bash run_geopt.sh        # 约 5 分钟，输出 runs/geopt8l_e200/{metrics.json,history.csv,model.pt}
bash run_scratch.sh      # 约 5 分钟，输出 runs/scratch8l_e200/...
python make_figures.py

# 本地：拉取结果 + GeoCheck 演示
AERO_SSH_PWD=xxx python scripts/collect_results.py
curl -L -o drivaer_4.stl https://hf-mirror.com/datasets/neashton/drivaerml/resolve/main/run_4/drivaer_4.stl
python scripts/make_stretch_candidate.py drivaer_4.stl rear50.stl 0.050 3.61
# GeoCheck 命令见 docs/geocheck.md；演示报告见 results/geocheck/
```

预期输出：`metrics.json` 含 val/test 三项指标与逐 run Cd；`history.csv` 含逐 epoch loss/耗时/显存；
`make_figures.py` 生成训练曲线、指标对比与 Cd 散点图。

## 结果与验证证据

### 0. 官方参考基线真机复现（Medium：133/34/50，8,192 面元，50 epoch，seed=42）

| 集合 | 压力相对 L2 | 壁面剪切相对 L2 | Cd MARE | 官方预期 Cd MARE |
| --- | ---: | ---: | ---: | ---: |
| Val（34 辆） | 0.2151 ± 0.0152 | 0.3317 ± 0.0136 | 0.1221 | 0.1309 |
| Test（50 辆） | 0.2086 ± 0.0115 | 0.3269 ± 0.0117 | 0.1501 | 0.1308 |

- 真实标签在 8,192 评测面元上的 Cd MARE：Val 0.1242、Test 0.1341；`run_1` 全网格自检 `Cd=0.3035117`（误差 6.02e-09）。
- 训练 166.5 s，50 epoch，loss 0.8147 → 0.1198；数据与权重全部来自容器共享目录。
- 官方 `case_2a` 基准自检 `pass`，后围 +50 mm 候选 `pass`（`vehicle_length +50.000 mm`、`rear_overhang +50.000 mm`、`region_check=pass`、`mesh.increases={}`、16 项参数求解无失败）。
- 原车 / 候选车预测 Cd（3 个采样种子）：0.265445→0.249154（−6.14%）、0.271376→0.256670（−5.42%）、0.242476→0.236635（−2.41%）；**仅模型预测，未经 CFD/风洞核验**。
- 证据：[`results_official/analysis_summary.md`](results_official/analysis_summary.md)、[`docs/官方参考基线复现记录.md`](docs/官方参考基线复现记录.md)。

### 0.1 精度消融（同一官方 Medium 口径，100 epoch + cosine + 验证选点）

误差分解显示官方 Cd MARE 0.1501 中约 0.1341 来自 8,192 均匀随机面元的积分方差（真值标签同口径即 0.1341），
模型真实同面元残差约 0.0622，且 50 epoch 损失仍单调下降。据此在 C550 上做了 5 组对照（完整表见
[`results_ablation/analysis_summary.md`](results_ablation/analysis_summary.md)，脚本见 [`ablation/`](ablation/)）：

| 组（Test 50 辆） | 官方 Cd MARE | 同面元模型误差 | 压力 L2 | 剪切 L2 |
| --- | ---: | ---: | ---: | ---: |
| 官方 50 epoch 基线 | 0.1501 | 0.0622 | 0.2086 | 0.3269 |
| A：100 epoch + cosine + 验证选点 | 0.1473 | 0.0567 | 0.1847 | 0.2888 |
| A_ens：A 三 seed 集成 | 0.1437 | 0.0501 | **0.1731** | **0.2755** |
| C：B 三 seed 集成（线性面积 + 剪切×2） | 0.1401 | **0.0350** | 0.2301 | 0.4054 |
| D：A + √面积加权 + 剪切×1.5 | **0.1364** | 0.0441 | 0.1948 | 0.3124 |

- **A** 证实官方 50 epoch 未收敛，场误差降约 12%；**A_ens** 在表面场精度上最优（压力 −17.0%、剪切 −15.7%）。
- 均匀随机面元面积分布高度偏斜（`area/mean` 中位 0.183、最大 21.0、前 1% 占 15% 权重），线性面积加权（B/C）
  直接对齐 Cd 面积积分，同面元 Cd 残差降 43.7%，但牺牲全局面元 L2；**D** 用平方根面积加权折中，取得最低官方 Cd MARE（−9.1%）
  且场 L2 仍优于基线。
- 从不同时最大化两类的目标看：首选 **D**（Cd 最优）或 **A_ens**（场 L2 最优）；所有改进仍是模型预测，未经 CFD/风洞验证。

### 1. 自建探索基线对照（200 epoch，11/4/4 runs，70k 面积加权面元，seed=0）

> 此口径为官方基线公布前的独立探索，评测面元与官方 Medium 不同，下列 Cd MARE 不可与 §0 直接比较。

| 集合/指标 | GeoPT-8L 微调 | 从零训练 Transolver-8L | 相对变化 |
| --- | ---: | ---: | ---: |
| Val 压力 L2 | 0.1978 | 0.2935 | −32.6% |
| Val 壁面剪切 L2 | 0.5070 | 0.5539 | −8.5% |
| Val Cd MARE | 3.94% | 8.15% | −4.21 pp |
| Test 压力 L2 | 0.1755 | 0.2636 | −33.4% |
| Test 壁面剪切 L2 | 0.5072 | 0.5564 | −8.8% |
| Test Cd MARE | 1.07% | 5.60% | −4.53 pp |
| 训练耗时 | 293.5 s | 306.2 s | 单次测量 |
| 峰值显存 | 2.08 / 2.79 GB（分配/保留） | 同左 | 16 GB 配额内 |

测试集逐车 Cd 与图表见 [`results/analysis_summary.md`](results/analysis_summary.md)、
[`results/figures/training_metrics.pdf`](results/figures/training_metrics.pdf)、
[`results/figures/cd_scatter.png`](results/figures/cd_scatter.png)。

### 2. Cd 积分器核验

20 个 run 全网格积分 vs 官方 `force_mom_<id>.csv` 最大相对误差 **2.19e-7**；
每车 70,000 点系统采样积分平均误差 **0.70%**、最大 **1.90%**（`results/dataset_summary.csv`）。

### 3. GeoCheck 几何检查（演示）

- 基准自检：`status=pass`，几何量 delta 全 0、网格无异常。
- 后围局部 +50 mm 候选（x>3.61 m C1 平滑位移，intent `Rear_Overhang: positive`）：
  `status=pass`、`rear_overhang +50.00 mm`、`vehicle_length +50.00 mm`、`region_check=pass`、`mesh.increases={}`。
- 反例：从 x>1.30 m 全车平滑拉长 +50 mm 被拒（`boundary_edges +272`）→ 说明“改动看起来合理”仍需网格检查。
- 证据：`results/geocheck/geocheck_*.json`。该演示使用公开 `run_4` 车模，未运行 `--ansa-calibration`；
  官方 `case_2a` 基准公布后的正式标定与候选检查见 §0 与 `results_official/geocheck/`。

### 4. GPU 实测记录

- 设备：1 × MetaX C550，sGPU 16000 MiB；计算精度 FP32 + TF32（未用 AMP）。
- 输入规模：11 训练 run × 70,000 表面点（每步采样 16,000 点/车）；评估 4+4 run × 70,000 点。
- 耗时：GeoPT 200 epoch 293.5 s（约 1.47 s/epoch）；from-scratch 306.2 s（约 1.53 s/epoch）；
  含数据加载与评测；计时由脚本 `time.time()` 统计，未做 CUDA event 微基准。
- 峰值显存：2.08 GB 分配 / 2.79 GB 保留（`torch.cuda.max_memory_allocated/reserved`，覆盖训练+评估全程）；
  未采集功耗/温度曲线（环境不需要且未另行调用 mx-smi 采样）。
- 质量指标：见上表。

## Agent 工具与调用记录

| 环节 | 工具/接口 | 输入 → 输出 | 日志/证据 | 失败/处理 |
| --- | --- | --- | --- | --- |
| 资料同步 | git fetch（openssl 后端） | 官方 master → 本地，获得 04 课题 README 与 GeoCheck | 本地提交 `8f3ff46` | schannel 吊销检查失败 → 临时 openssl |
| 远程探索 | paramiko SSH exec + shell | 环境/GPU/包版本查询 | `docs/环境与卡点记录.md` §1 | 非交互 shell 缺 MACA 路径 → `env.sh` |
| 数据下载 | curl / hf-mirror | 20 run VTP/面积/CSV → /data/aero_work/data | `scripts/download_runs.sh` | 429 限流 → 校验首行+重试 |
| 预处理 | Python + numpy | VTP → x/y/w/meta | `results/meta/`、`dataset_summary.csv` | VTP 8 字节头、采样方差 → 修复 |
| 模型训练 | GeoPT + 自写 train_geopt.py（C550） | 11 run → 指标/历史/权重 | `results/*_metrics.json`、`*_run.log` | 目标重复归一化 bug → 定位并复跑 |
| 几何检查 | GeoCheck（本地 trimesh） | STL+intent → JSON 报告 | `results/geocheck/*.json` | case2a 哈希不匹配 → 演示不做 ANSA；网格失败 → 局部化 |
| 结果汇总 | pandas/matplotlib（C550 出图） | 原始 JSON/CSV → 图表/摘要 | `results/figures/`、`analysis_summary.md` | 本地无 matplotlib → C550 生成后拉回 |
| 精度消融 | `ablation/train_ablation.py` + `ensemble.py`（C550） | 官方 Medium 缓存 → A/A_ens/B/C/D 指标 | `results_ablation/`、`ablation/` | SSH 长会话 5 min 断开 → 容器后台脚本 + 短轮询；s43 曾中断于 38 epoch → 补训至 100 epoch |

## 局限与后续

- 自建探索口径仅 11 个训练 run、4 验证/4 测试 run、单随机种子；结果不具统计显著性。
- 自建口径壁面剪切 L2 仍约 0.51；Cd MARE 低可能部分来自误差在积分中抵消，不能推断局部流场精确。
- 官方 Medium 口径下 Cd MARE 受 8,192 随机面元积分方差主导（真值标签下界 Test 0.1341），评估必须同时看同面元模型误差与固定面元场 L2。
- 官方 `case_2a` 基准自检中仍有 4 项 ANSA 参数报 `calibration_solver_failed`（候选报告中 16 项全部求解成功），待助教确认。
- 未使用完整 full 划分与体流场；未开展 CFD/风洞验证；候选车减阻仅为模型预测。
- 后续：扩展 full 划分、物理一致损失、压差/摩擦阻力分解、CFD 复核候选车。

## 组内复现与展示

- 复现人：陈文喆（单人小组，组长本人）；复核对象为仓库 `results/` 的统计量、图表与 GeoCheck 报告。
- 已完成：本地独立重算 `results/dataset_summary.csv` 与 `analysis_summary.md` 数值，与原始 JSON/CSV 一致；
  重新读取 GeoCheck JSON 核对 `status`/`mesh`/`region_check` 字段。
- 限制：本机无 GPU，未在本地重新执行端到端 GPU 训练；GPU 端脚本与配置已固化，可在 C550 上按 README 一键重跑（约 10 分钟）。

## 许可证与引用

- 本仓库原创内容采用 MulanPSL-2.0（见 [LICENSE](LICENSE)）。
- 第三方材料与引用：GeoPT（https://github.com/Physics-Scaling/GeoPT ，MIT）；
  DrivAerML（Ashton et al., arXiv:2408.11969，CC-BY-SA 4.0）；
  GeoCheck（组委会课题 04 配套资料）。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
