# 任务二 · 用 GeoCheck 检查候选车模

[返回气动课题](../README.md) · [GeoCheck 工具目录](geocheck/)

用 GeoCheck 将候选车模与 `case_2a`（DrivAer Notchback）逐项比较。先检查尺寸、部件分区和网格，再核对 16 项形变参数。若要验证改动是否集中在预期部件，还需声明修改项。最终减阻效果由组委会通过 CFD 核验。

## 1. 准备工具和车模

以下命令使用 Bash，从冬令营仓库根目录开始。使用 Python 3.11 或更高版本。几何检查在 CPU 上运行，无需安装 ANSA。

```bash
cd topics/04-aerodynamics/materials/geocheck
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_stl.py --help
mkdir -p reports
```

基准车模由组委会放在学员服务器，路径待公布。将下面两处路径换成实际位置。工具直接读取原始压缩包，标定模型会验证其 SHA-256。请保留这份原文件，另存副本用于改形。

```bash
BASELINE="/服务器共享目录/DrivAer_Notchback_baseline_geometry.stl.gz"
CANDIDATE="/个人工作目录/modified.stl"
python check_stl.py "$BASELINE" --list-parts
```

候选车模支持 `.stl` 和 `.stl.gz`。两份文件都用米，X 轴由车头指向车尾，Y 轴横向，Z 轴向上。导出时保留原点、朝向及各部件的分区名。用 `python check_stl.py "$CANDIDATE" --list-parts` 核对候选文件。若只剩一个实体，请调整导出选项，保留各部件名称。

## 2. 从基准自检到候选检查

初次使用时，先把同一份基准车模作为两个输入。检查报告中可测几何量的 `delta` 应为零。形变参数由模型估计，可能有微小偏差。

```bash
python check_stl.py "$BASELINE" "$BASELINE" --unit m \
  --ansa-calibration models/case2a.json --report reports/baseline.json
```

再检查候选车模。每次运行使用新的报告名，例如 `A.json` 和 `B.json`。工具会拒绝覆盖已有文件。

```bash
python check_stl.py "$BASELINE" "$CANDIDATE" --unit m \
  --ansa-calibration models/case2a.json --report reports/A.json
```

## 3. 核对改动区域

上面的默认命令会记录部件变化，`region_check.status` 为 `not_requested`。如需检查预期改动，请按实际方案准备 `--intent` 文件。组委会将另行公布赛题允许修改的区域。下面以延长后悬为例说明工具的检查方法。

以延长后悬为例，在工作目录创建 `intent.json` 并写入 `{"Rear_Overhang": "positive"}`。这条规则检查车尾 `Body_Rear` 的 X 最大值是否增大，允许指定相邻分区沿 X 轴跟随，前后轮在三个方向上均受保护。工具匹配分区名时忽略大小写和下划线，例如 `Body_Rear` 对应配置中的 `BodyRear`。各项的主要分区、跟随分区、方向和固定轴见[分区规则](geocheck/case2a_rules.json)中的 `main`、`follow`、`axes` 和 `fixed`。

仅当候选车保留了原有三角面顺序及每个面内的顶点顺序时，使用下列命令。

```bash
python check_stl.py "$BASELINE" "$CANDIDATE" --unit m \
  --ansa-calibration models/case2a.json \
  --intent intent.json --ordered-stl \
  --report reports/A-region.json
```

其他方案可按同样格式填写实际修改项，方向可选 `positive`、`negative` 或 `either`。若重新划分了网格或改变了面顺序，去掉 `--ordered-stl`。此时工具只能根据分区边界判断部分变化，保护区域可能显示 `incomplete`。请查看 `unexpected_motion` 和 `unverified_protected_parts`，结合改形记录复核。

## 4. 读懂报告

| 报告字段 | 先看什么 |
| --- | --- |
| `status` | 整车检查结果为 `pass`、`fail` 或 `incomplete`。 |
| `metrics` | 对照每项的基准值、候选值、变化量和范围，定位 `out_of_range` 或 `unavailable`。直接测量的几何量及试用限值见[检查配置](geocheck/profile.json)。 |
| `mesh` | 检查缺失分区 `missing_parts`、新增分区 `new_parts` 和较基准增加的网格异常 `increases`。基础检查未覆盖表面自相交。 |
| `region_check` | 查看声明的修改、保护区域异动及未能核实的分区。 |
| `ansa_parameters_from_stl` | `estimated` 表示已完成估计。逐项查看 `parameters` 下的 `estimate`、`unit`、`limits` 和 `status`。 |

**整车状态和 16 项估计结果需要分别查看。** 例如，16 项估计都在范围内，缺失前唇分区仍会使整车检查失败。反过来，整车 `pass` 也可能伴随参数越界或估计不确定。遇到 `near_table_5_boundary`（接近边界）、`outside_calibration_features`（超出标定范围）、`calibration_solver_failed`（求解失败）或 `unavailable`（缺少特征）时，请结合原始设计参数复核。

命令退出码 `0`、`1`、`2` 分别对应整车通过、未通过和检查不完整。命令行参数错误也返回 `2`，输入文件或运行出错返回 `3`。若提示基准文件与标定模型不匹配，请重新指向服务器上的原始 `.stl.gz`。

## 5. 形变参数参考范围

下表为相对基准车的设计参数变化量。除俯仰角外，其余各项均用毫米，包括名称带 `Angle` 的位移参数。车头上仰时俯仰角为正。参数定义和示意图见 [DrivAerML 论文附录 D.7 表 5 和图 25](https://arxiv.org/html/2408.11969v1#:~:text=Table%205%3A%20Geometry%20parameters)，工具中的取值见 [table5.py](geocheck/table5.py)。

| 工具参数 | 含义 | 参考范围 |
| --- | --- | ---: |
| `Vehicle_Length` | 车长 | −150 至 +200 mm |
| `Vehicle_Width` | 车宽 | −100 至 +100 mm |
| `Vehicle_Height` | 车高 | −100 至 +100 mm |
| `Front_Overhang` | 前悬 | −150 至 +100 mm |
| `Front_Planview` | 车头俯视轮廓 | −75 至 +75 mm |
| `Hood_Angle` | 机盖倾角调整 | −50 至 +50 mm |
| `Approach_Angle` | 接近角调整 | −40 至 +30 mm |
| `Windscreen_Angle` | 前风挡倾角调整 | −150 至 +150 mm |
| `Greenhouse_Tapering` | 座舱上部收窄 | −100 至 +100 mm |
| `Backlight_Angle` | 后风挡倾角调整 | −100 至 +200 mm |
| `Decklid_Height` | 行李箱盖高度 | −50 至 +50 mm |
| `Rearend_tapering` | 车尾收窄 | −90 至 +70 mm |
| `Rear_Overhang` | 后悬 | −150 至 +100 mm |
| `Rear_Diffusor_Angle` | 后扩散器倾角调整，论文写作 `Rear_Diffuser_Angle` | −50 至 +50 mm |
| `Vehicle_Ride_Height` | 车身离地高度 | −50 至 +50 mm |
| `Vehicle_Pitch` | 整车俯仰角 | −1° 至 +1° |

注意区分设计参数和直接测量值。例如，`Rear_Overhang` 的设计参数参考范围是 −150 至 +100 mm，当前配置中 `metrics.rear_overhang` 的实测变化范围是 −75 至 +75 mm。若结果不同，请在报告里说明实际修改、估计值和几何测量值。
