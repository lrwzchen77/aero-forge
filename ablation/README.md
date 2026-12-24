# GeoPT-8L 精度消融（A / A_ens / B / C / D）

本目录用于定位官方 Medium 基线的精度提升空间。`official/` 为课程仓库
`topics/04-aerodynamics/examples/`（2026-12-18 更新）的脚本副本，仅将 `config.yaml`
的 `work_dir` 改为 `/data/aero_ablation/work`，避免覆盖官方基线复现目录；
数据、权重、划分、8,192 面元与评测口径完全不变。

## 消融设置

| 组 | 相对官方基线的改动 | 目的 |
| --- | --- | --- |
| A | 50→100 epoch、cosine 退火 + 3 epoch 预热、每 5 epoch 按验证集场误差选点 | 验证官方 50 epoch 是否未收敛 |
| A_ens | A 的 42/43/44 三种子预测平均 | 场 L2 最优路线的稳定性 |
| B | A + 面积加权 MSE + 剪切通道 2 倍加权 | 让训练损失与面积加权 Cd 积分及剪切短板对齐 |
| C | B 的 42/43/44 三种子预测平均 | 降低单种子方差 |
| D | A + 平方根面积加权 + 剪切通道 1.5 倍加权 | 缓解均匀随机面元面积分布偏斜，兼顾 Cd 与场 L2 |

> 面积权重分布高度偏斜：中位 `area/mean = 0.183`、最大 `21.0`，前 1% 大面元占 15% 权重。
> 线性面积加权（B）显著压低 Cd 积分残差，但会牺牲全局面元 L2；平方根加权（D）用于折中。

## 判定口径

官方 Cd MARE 在 8,192 均匀随机面元下主要受采样方差主导（真值标签自身即为 Val 0.1242 /
Test 0.1341），因此同时报告：

- `cd_mare_official`：预测 vs `force_mom_all.csv`
- `cd_mare_truth_sampling`：真值标签采样 vs `force_mom_all.csv`
- `cd_mare_model_same_faces`：预测 vs 同一批 8,192 面元上的真值（真正的模型残差）
- 固定面元压力/壁面剪切相对 L2

## 运行

```bash
git clone https://github.com/lrwzchen77/aero-forge.git /data/aero_ablation/repo
cd /data/aero_ablation/repo/ablation
bash run_ablation.sh
```

产物在 `/data/aero_ablation/work/results/`（`*_train_log.json`、`*_{val,test}_cd.json`、
`ablation_summary.json`）与 `/data/aero_ablation/work/predictions/`。
