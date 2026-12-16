# 第三方材料与许可记录

本仓库新增的原创代码及相关文档采用木兰宽松许可证第 2 版（MulanPSL-2.0），完整条款见 [LICENSE](LICENSE)。第三方材料按各自许可证或使用条款处理，不因收录到本仓库而变更许可。

| 材料／组件名称 | 类型与版本 | 官方来源链接 | 许可证／使用条款 | 使用方式及仓库位置 | 应保留的声明／引用 |
| --- | --- | --- | --- | --- | --- |
| GeoPT | 代码 commit `9984f359fd44b6332c03ca55ab2e659e0c6e899d` | https://github.com/Physics-Scaling/GeoPT | MIT License | 在 C550 上克隆并调用 `models.Transolver`、`utils.normalizer` 等；仓库不分发其源码，`scripts/setup.sh` 给出获取方式 | 保留 GeoPT 名称、仓库链接与论文引用 |
| GeoPT-8L 权重 | `GeoPT_8layers.pt` | https://huggingface.co/GeoPT/GeoPT_Pretrained_Models | 按模型页面许可/使用条款；本仓库不重新分发权重 | `scripts/setup.sh` 通过 hf-mirror 下载，用于微调初始化 | 注明模型来源与版本 |
| DrivAerML | 公开 CFD 表面数据集（20 个 run 的子集） | https://huggingface.co/datasets/neashton/drivaerml | CC-BY-SA 4.0 | 下载表面 VTP、面积与参考 CSV，不随仓库分发原始数据；`scripts/download_runs.sh`、`results/meta/` | 引用 DrivAerML 论文（arXiv:2408.11969）与数据集来源 |
| GeoCheck | 组委会几何检查工具 | 官方冬令营仓库 `topics/04-aerodynamics/materials/geocheck/` | 随官方仓库许可/声明使用；本仓库不重新分发工具源码 | 在本地按官方指南运行，保存演示 JSON 报告于 `results/geocheck/` | 注明来自组委会课题 04 配套资料 |
| PyTorch / MACA | `torch 2.8.0+metax3.9.0.8` | 沐曦 C550 预装环境 | 按其许可证使用 | 训练与推理运行环境 | 注明版本与环境 |

补充：`results/geocheck/` 中的演示使用公开 DrivAerML `run_4` STL 作为基准替代（组委会 `case_2a` 文件未公开到本仓库），
因此未运行 `--ansa-calibration`；正式结论须以组委会基准与 CFD 核验为准。
