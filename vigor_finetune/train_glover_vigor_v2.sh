#!/bin/bash

# ============================================================
# GLOVER++ VIGOR-100K LoRA 微调训练脚本 v2
# 
# 增强功能：
#   - 验证集评估（gIoU/cIoU）
#   - 训练/验证过程可视化
#   - 基于验证指标保存最佳模型
#   - SwanLab 日志记录
# ============================================================

# ========== 模型路径配置 ==========
GLOVER_MODEL_PATH="$HOME/autodl-tmp/model/GLOVER_plus"
CLIP_PATH="$HOME/autodl-tmp/model/clip-vit-large-patch14"
SAM_VIT_PATH="$HOME/autodl-tmp/model/SAM-vit-h/sam_vit_h_4b8939.pth"

# ========== VIGOR 数据集配置 ==========
VIGOR_DATA_DIR="$HOME/autodl-tmp/dataset/VIGOR-100K"
VIGOR_TRAIN_SPLIT="train"
VIGOR_VAL_SPLIT="test"

# ========== 输出配置 ==========
# 权重保存目录
LOG_DIR="/root/autodl-tmp/output"
# 可视化图片保存目录
VIS_DIR="/root/workspace/GLOVER/visualize"
EXP_NAME="glover++_vigor_v2"

# ========== 训练超参数 ==========
EPOCHS=30
BATCH_SIZE=220
GRAD_ACCUMULATION_STEPS=1
STEPS_PER_EPOCH=500
LR=0.0003

# ========== 验证配置 ==========
# 验证集最大样本数
VAL_MAX_SAMPLES=120
# 每个 epoch 可视化样本数
MAX_VIS_SAMPLES=12

# ========== LoRA 配置 ==========
LORA_R=8
LORA_ALPHA=16
LORA_DROPOUT=0.1
LORA_TARGET_MODULES="q_proj,v_proj"

# ========== GPU 配置 ==========
GPU_IDS="0"
MASTER_PORT=23915

# ========== 调试模式配置 ==========
DEBUG="${DEBUG:-0}"

# ========== Blackwell GPU (sm_120) 兼容性设置 ==========
# 这些设置对 Blackwell GPU 是必需的，请勿删除！
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# ========== 执行训练 ==========
cd "$(dirname "$0")/.." || exit 1

echo "============================================"
echo "  GLOVER++ VIGOR-100K LoRA 微调 v2"
echo "============================================"
echo "模型路径: ${GLOVER_MODEL_PATH}"
echo "数据集: ${VIGOR_DATA_DIR}"
echo "GPU: ${GPU_IDS}"
echo "实验名称: ${EXP_NAME}"
echo "权重保存: ${LOG_DIR}/${EXP_NAME}"
echo "可视化: ${VIS_DIR}"
echo "============================================"

# 构建调试模式参数
DEBUG_ARG=""
if [ "$DEBUG" = "1" ] || [ "$DEBUG" = "true" ]; then
    DEBUG_ARG="--debug"
    echo "调试模式: 开启"
fi


# 运行训练
deepspeed --include localhost:${GPU_IDS} --master_port=${MASTER_PORT} \
    vigor_finetune/train_glover_vigor_v2.py \
    --version="${GLOVER_MODEL_PATH}" \
    --vision-tower="${CLIP_PATH}" \
    --sam_vit_path="${SAM_VIT_PATH}" \
    --vigor_data_dir="${VIGOR_DATA_DIR}" \
    --vigor_split="${VIGOR_TRAIN_SPLIT}" \
    --vigor_val_split="${VIGOR_VAL_SPLIT}" \
    --vigor_use_hard \
    --dataset="vigor" \
    --sample_rates="1" \
    --exp_name="${EXP_NAME}" \
    --log_base_dir="${LOG_DIR}" \
    --vis_dir="${VIS_DIR}" \
    --lr=${LR} \
    --epochs=${EPOCHS} \
    --batch_size=${BATCH_SIZE} \
    --steps_per_epoch=${STEPS_PER_EPOCH} \
    --grad_accumulation_steps=${GRAD_ACCUMULATION_STEPS} \
    --val_max_samples=${VAL_MAX_SAMPLES} \
    --max_vis_samples=${MAX_VIS_SAMPLES} \
    --workers=4 \
    --ce_loss_weight=0.0 \
    --kl_loss_weight=0.1 \
    --use_text_emb_in_suffix_sam \
    --train_firs_mask_decoder \
    --use_diff_lr \
    --lr_ratio=0.1 \
    --lora_r=${LORA_R} \
    --lora_alpha=${LORA_ALPHA} \
    --lora_dropout=${LORA_DROPOUT} \
    --lora_target_modules="${LORA_TARGET_MODULES}" \
    --precision="bf16" \
    --visualize \
    ${DEBUG_ARG}

echo ""
echo "============================================"
echo "  训练完成！"
echo "  权重保存在: ${LOG_DIR}/${EXP_NAME}/ckpt_model"
echo "  可视化图片: ${VIS_DIR}"
echo "============================================"
