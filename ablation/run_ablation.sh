#!/usr/bin/env bash
# 在沐曦 C550 上复现 GeoPT-8L 精度消融 A / B / C。
# 数据、权重与官方 Medium 评测口径完全不变；仅改变训练策略。
set -euo pipefail
cd "$(dirname "$0")"
PY=/data/aerodynamics-validation/env/bin/python
CFG=official/config.yaml
WORK=/data/aero_ablation/work

echo "=== 0. setup + prepare (Medium 217 车 x 8192 面元) ==="
bash official/setup.sh
$PY official/prepare.py --config "$CFG" --split medium --workers 8

train_and_eval() {
    local name="$1" epochs="$2" sched="$3" loss="$4" seed="$5" sw="${6:-2.0}"
    echo "=== train $name (epochs=$epochs sched=$sched loss=$loss seed=$seed sw=$sw) ==="
    $PY train_ablation.py --config "$CFG" --save-name "$name" \
        --epochs "$epochs" --scheduler "$sched" --loss "$loss" \
        --shear-weight "$sw" --val-every 5 --seed "$seed"
    for sp in val test; do
        $PY train_ablation.py --config "$CFG" --mode eval --eval-split "$sp" \
            --save-name "$name" --epochs "$epochs" --scheduler "$sched" \
            --loss "$loss" --shear-weight "$sw" --seed "$seed"
        $PY official/calc_cd.py --config "$CFG" --eval-split "$sp" \
            --predictions-dir "$WORK/predictions/$name/$sp" \
            --output "$WORK/results/${name}_${sp}_cd.json"
    done
}

# A: 延长训练 + 余弦退火 + 验证集选点（官方损失）
train_and_eval abl_A 100 cosine mse 42
train_and_eval abl_A_s43 100 cosine mse 43
train_and_eval abl_A_s44 100 cosine mse 44

echo "=== A_ens: A 的三个种子集成 ==="
for sp in val test; do
    $PY ensemble.py \
        --ensemble-dirs "$WORK/predictions/abl_A/$sp" \
                        "$WORK/predictions/abl_A_s43/$sp" \
                        "$WORK/predictions/abl_A_s44/$sp" \
        --out-dir "$WORK/predictions/abl_A_ens/$sp"
    $PY official/calc_cd.py --config "$CFG" --eval-split "$sp" \
        --predictions-dir "$WORK/predictions/abl_A_ens/$sp" \
        --output "$WORK/results/abl_A_ens_${sp}_cd.json"
done

# B: A + 面积加权 + 剪切通道 2 倍加权
train_and_eval abl_B 100 cosine area_shear 42 2.0

# C: B 的三个种子集成（复用 B 的 seed 42，补跑 43/44）
train_and_eval abl_B_s43 100 cosine area_shear 43 2.0
train_and_eval abl_B_s44 100 cosine area_shear 44 2.0

echo "=== C. 三种子预测集成 ==="
for sp in val test; do
    $PY ensemble.py \
        --ensemble-dirs "$WORK/predictions/abl_B/$sp" \
                        "$WORK/predictions/abl_B_s43/$sp" \
                        "$WORK/predictions/abl_B_s44/$sp" \
        --out-dir "$WORK/predictions/abl_C_ens/$sp"
    $PY official/calc_cd.py --config "$CFG" --eval-split "$sp" \
        --predictions-dir "$WORK/predictions/abl_C_ens/$sp" \
        --output "$WORK/results/abl_C_ens_${sp}_cd.json"
done

# D: 平方根面积加权 + 剪切通道 1.5 倍加权（兼顾 Cd 积分与场 L2）
train_and_eval abl_D 100 cosine area_soft_shear 42 1.5

echo "=== 汇总 ==="
$PY ensemble.py --summarize "$WORK"/results/*_cd.json \
    --summary-out "$WORK/results/ablation_summary.json"
