#!/bin/bash

# ============================================================
# GLOVER++ VIGOR CPU 调试脚本
# 
# 用于在无 GPU 环境下调试和验证代码逻辑
# 功能：
#   - 测试数据集加载
#   - 模拟训练过程并打印信息
#   - 测试权重保存
# ============================================================

# ========== VIGOR 数据集配置 ==========
# VIGOR-100K 数据集根目录
VIGOR_DATA_DIR="$HOME/autodl-tmp/dataset/VIGOR-100K"
VIGOR_SPLIT="train"

# ========== 测试参数 ==========
# 测试加载的最大样本数（减少加载时间）
MAX_SAMPLES=10

# 模拟训练参数
EPOCHS=2
STEPS_PER_EPOCH=5
BATCH_SIZE=2

# ========== 输出配置 ==========
OUTPUT_DIR="./debug_output"
EXP_NAME="debug_cpu_$(date +%Y%m%d_%H%M%S)"

# ========== SwanLab 配置 ==========
# 是否使用 SwanLab 记录（设置为 1 启用）
USE_SWANLAB=0

# ========== 执行调试 ==========
cd "$(dirname "$0")/.." || exit 1

echo "============================================"
echo "  GLOVER++ VIGOR CPU 调试"
echo "============================================"
echo "数据目录: ${VIGOR_DATA_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo "实验名称: ${EXP_NAME}"
echo "============================================"

# 构建 SwanLab 参数
SWANLAB_ARG=""
if [ "$USE_SWANLAB" = "1" ]; then
    SWANLAB_ARG="--use_swanlab"
    echo "SwanLab: 已启用"
fi

# 运行调试脚本
python vigor_finetune/debug_cpu.py \
    --vigor_data_dir="${VIGOR_DATA_DIR}" \
    --vigor_split="${VIGOR_SPLIT}" \
    --max_samples=${MAX_SAMPLES} \
    --epochs=${EPOCHS} \
    --steps_per_epoch=${STEPS_PER_EPOCH} \
    --batch_size=${BATCH_SIZE} \
    --output_dir="${OUTPUT_DIR}" \
    --exp_name="${EXP_NAME}" \
    ${SWANLAB_ARG}

echo ""
echo "============================================"
echo "  调试完成!"
echo "  查看输出: ${OUTPUT_DIR}/${EXP_NAME}"
echo "============================================"
