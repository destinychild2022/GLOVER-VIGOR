#!/bin/bash
# ============================================================
# GLOVER 环境安装脚本 - Blackwell GPU (RTX PRO 6000, sm_120)
# ============================================================
#
# 使用方法：
#   bash install_blackwell.sh
#
# 经过验证的配置（2026-01-17）：
#   - PyTorch: 2.8.0+cu128 (Nightly)
#   - NCCL: 2.27.3
#   - DeepSpeed: 0.16.2
#   - 不需要 bitsandbytes（bf16 训练不需要量化）
#
# ============================================================

set -e

echo "============================================"
echo "  GLOVER 环境安装 - Blackwell GPU (sm_120)"
echo "============================================"

# 检测当前 conda 环境
if [[ -z "$CONDA_DEFAULT_ENV" ]]; then
    echo "[错误] 请先激活 conda 环境: conda activate glover"
    exit 1
fi
echo "当前环境: $CONDA_DEFAULT_ENV"

# Step 1: 检查 Python 版本
echo ""
echo "[Step 1] 检查 Python 版本..."
python_version=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python 版本: $python_version"

# Step 2: 卸载旧版 PyTorch 和冲突包
echo ""
echo "[Step 2] 卸载旧版 PyTorch 和可能冲突的包..."
pip uninstall -y torch torchvision torchaudio triton bitsandbytes 2>/dev/null || true

# Step 3: 安装支持 Blackwell 的 PyTorch Nightly
echo ""
echo "[Step 3] 安装 PyTorch Nightly (支持 Blackwell sm_120)..."
echo "注意：Blackwell GPU 需要 PyTorch Nightly 版本才能获得完整支持"
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Step 4: 验证 PyTorch
echo ""
echo "[Step 4] 验证 PyTorch..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    cap = torch.cuda.get_device_capability(0)
    print(f'Compute Capability: {cap[0]}.{cap[1]}')
    if cap[0] >= 12:
        print('✅ Blackwell GPU 检测成功！')
    # 测试 GPU 计算
    x = torch.randn(100, 100, device='cuda')
    y = torch.matmul(x, x)
    print('✅ GPU 计算测试通过')
"

# Step 5: 确保 numpy < 2.0（与 transformers/scipy 兼容）
echo ""
echo "[Step 5] 安装兼容的 numpy 版本..."
pip install "numpy>=1.24.0,<2.0.0"

# Step 6: 安装其他依赖
echo ""
echo "[Step 6] 安装其他依赖..."
pip install -r requirements_blackwell.txt

# Step 7: 升级 DeepSpeed
echo ""
echo "[Step 7] 升级 DeepSpeed..."
pip install --upgrade deepspeed

# Step 8: 验证安装
echo ""
echo "[Step 8] 验证安装..."
python -c "
import torch
import transformers
import peft
import deepspeed
import numpy as np

print('='*50)
print('安装验证')
print('='*50)
print(f'PyTorch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
print(f'PEFT: {peft.__version__}')
print(f'DeepSpeed: {deepspeed.__version__}')
print(f'NumPy: {np.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Compute Capability: {torch.cuda.get_device_capability(0)}')
print('='*50)
print('✅ 所有依赖安装成功！')
"

echo ""
echo "============================================"
echo "  安装完成！"
echo ""
echo "  重要提示："
echo "  训练时需要设置以下环境变量（已在训练脚本中配置）："
echo "    export NCCL_P2P_DISABLE=1"
echo "    export NCCL_IB_DISABLE=1"
echo ""
echo "  开始训练："
echo "    bash vigor_finetune/train_glover_vigor_v2.sh"
echo "============================================"
