#!/bin/bash

# ============================================================
# GLOVER++ VIGOR-100K LoRA 微调训练脚本
# 
# 功能：使用 VIGOR-100K 数据集对 GLOVER++ 进行 LoRA 微调
# 基于：train_glover_plus.sh 和 VIGOR 项目的 finetune_llmseg_vigor.sh
# ============================================================

# ========== 模型路径配置 ==========
# 预训练 GLOVER++ 模型路径
GLOVER_MODEL_PATH="$HOME/autodl-tmp/model/GLOVER_plus"
# CLIP 视觉编码器路径
CLIP_PATH="$HOME/autodl-tmp/model/clip-vit-large-patch14"
# SAM ViT-H 权重路径
SAM_VIT_PATH="$HOME/autodl-tmp/model/SAM-vit-h/sam_vit_h_4b8939.pth"

# ========== VIGOR 数据集配置 ==========
# VIGOR-100K 数据集根目录
VIGOR_DATA_DIR="$HOME/autodl-tmp/dataset/VIGOR-100K"
# 数据集划分 (train/test/unseen)
VIGOR_SPLIT="train"
# 最大样本数限制 (留空表示使用全部)
# VIGOR_MAX_SAMPLES=1000

# ========== 训练配置 ==========
LOG_DIR="./runs"
EXP_NAME="glover++_vigor_finetune"

# 训练超参数
EPOCHS=10
BATCH_SIZE=4
GRAD_ACCUMULATION_STEPS=8
STEPS_PER_EPOCH=196
LR=0.0003

# LoRA 配置
LORA_R=8
LORA_ALPHA=16
LORA_DROPOUT=0.05
LORA_TARGET_MODULES="q_proj,v_proj"

# ========== GPU 配置 ==========
# 使用的 GPU 编号 (多卡用逗号分隔，如 "0,1,2,3")
GPU_IDS="0"
MASTER_PORT=23914

# ========== 调试模式配置 ==========
# 设置为 "1" 或 "true" 开启调试模式
# 调试模式会打印：
#   - 数据集统计信息
#   - Easy/Hard 混合情况
#   - 示例样本及其指令
#   - 其他关键调试信息
# 默认关闭调试模式
# 
# 使用方法：
#   开启调试模式：DEBUG=1 bash train_glover_vigor.sh
#   关闭调试模式：bash train_glover_vigor.sh (默认)
DEBUG="${DEBUG:-1}"

# ========== 执行训练 ==========
cd "$(dirname "$0")/.." || exit 1

echo "============================================"
echo "  GLOVER++ VIGOR-100K LoRA 微调"
echo "============================================"
echo "模型路径: ${GLOVER_MODEL_PATH}"
echo "数据集: ${VIGOR_DATA_DIR}"
echo "GPU: ${GPU_IDS}"
echo "实验名称: ${EXP_NAME}"
if [ "$DEBUG" = "1" ] || [ "$DEBUG" = "true" ]; then
    echo "调试模式: 开启"
else
    echo "调试模式: 关闭"
fi
echo "============================================"

# 构建调试模式参数
DEBUG_ARG=""
if [ "$DEBUG" = "1" ] || [ "$DEBUG" = "true" ]; then
    DEBUG_ARG="--debug"
fi

# 运行训练
deepspeed --include localhost:${GPU_IDS} --master_port=${MASTER_PORT} \
    vigor_finetune/train_glover_vigor.py \
    --version="${GLOVER_MODEL_PATH}" \
    --vision-tower="${CLIP_PATH}" \
    --sam_vit_path="${SAM_VIT_PATH}" \
    --vigor_data_dir="${VIGOR_DATA_DIR}" \
    --vigor_split="${VIGOR_SPLIT}" \
    --vigor_use_hard \
    --dataset="vigor" \
    --sample_rates="1" \
    --exp_name="${EXP_NAME}" \
    --log_base_dir="${LOG_DIR}" \
    --lr=${LR} \
    --epochs=${EPOCHS} \
    --batch_size=${BATCH_SIZE} \
    --steps_per_epoch=${STEPS_PER_EPOCH} \
    --grad_accumulation_steps=${GRAD_ACCUMULATION_STEPS} \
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
    ${DEBUG_ARG}

echo "============================================"
echo "  训练完成！"
echo "  检查点保存在: ${LOG_DIR}/${EXP_NAME}/ckpt_model"
echo "============================================"
