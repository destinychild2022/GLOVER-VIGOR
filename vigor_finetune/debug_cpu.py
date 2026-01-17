"""
GLOVER++ VIGOR 训练 CPU 调试脚本

功能：
1. 测试数据集加载
2. 模拟训练过程并打印相关信息
3. 测试模型权重保存

注意：此脚本仅用于调试，不进行实际的神经网络计算
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from PIL import Image

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入 SwanLab
try:
    import swanlab
    SWANLAB_AVAILABLE = True
except (ImportError, AttributeError, NameError) as e:
    swanlab = None
    SWANLAB_AVAILABLE = False
    print(f"Warning: swanlab not available ({e})")


def parse_args():
    parser = argparse.ArgumentParser(description="GLOVER++ VIGOR CPU Debug Script")
    
    # 数据集参数
    parser.add_argument("--vigor_data_dir", 
                        default="/opt/data/private/LLMSeg/dataset/VIGOR-100K",
                        type=str, help="VIGOR-100K 数据集根目录")
    parser.add_argument("--vigor_split", default="train", type=str,
                        help="数据集划分 (train/test/unseen)")
    parser.add_argument("--max_samples", default=10, type=int,
                        help="测试加载的最大样本数")
    
    # 模拟训练参数
    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--steps_per_epoch", default=5, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    
    # 输出参数
    parser.add_argument("--output_dir", default="./debug_output", type=str,
                        help="调试输出目录")
    parser.add_argument("--exp_name", default="debug_cpu", type=str)
    
    # SwanLab 参数
    parser.add_argument("--use_swanlab", action="store_true", default=False,
                        help="是否使用 SwanLab 记录")
    
    return parser.parse_args()


def test_dataset_loading(args):
    """测试数据集加载"""
    print("\n" + "=" * 60)
    print("  阶段 1: 测试数据集加载")
    print("=" * 60)
    
    # 检查数据目录
    print(f"\n[1.1] 检查数据目录...")
    print(f"  数据目录: {args.vigor_data_dir}")
    print(f"  数据划分: {args.vigor_split}")
    
    if not os.path.exists(args.vigor_data_dir):
        print(f"  ❌ 错误: 数据目录不存在!")
        print(f"  请修改 --vigor_data_dir 参数指向正确的 VIGOR-100K 数据集路径")
        return None
    
    split_dir = os.path.join(args.vigor_data_dir, args.vigor_split)
    if not os.path.exists(split_dir):
        print(f"  ❌ 错误: 划分目录不存在: {split_dir}")
        return None
    
    print(f"  ✓ 数据目录存在")
    
    # 检查 JSON 文件
    print(f"\n[1.2] 检查 JSON 文件...")
    easy_json = os.path.join(split_dir, "open_vocab_grasp_easy.json")
    hard_json = os.path.join(split_dir, "open_vocab_grasp_hard.json")
    
    easy_samples = []
    hard_samples = []
    
    if os.path.exists(easy_json):
        with open(easy_json, "r") as f:
            data = json.load(f)
        if isinstance(data, dict) and "samples" in data:
            easy_samples = data["samples"]
        elif isinstance(data, list):
            easy_samples = data
        print(f"  ✓ Easy JSON: {len(easy_samples)} 样本")
    else:
        print(f"  ⚠ Easy JSON 不存在: {easy_json}")
    
    if os.path.exists(hard_json):
        with open(hard_json, "r") as f:
            data = json.load(f)
        if isinstance(data, dict) and "samples" in data:
            hard_samples = data["samples"]
        elif isinstance(data, list):
            hard_samples = data
        print(f"  ✓ Hard JSON: {len(hard_samples)} 样本")
    else:
        print(f"  ⚠ Hard JSON 不存在: {hard_json}")
    
    # 合并样本
    all_samples = easy_samples + hard_samples
    if args.max_samples:
        all_samples = all_samples[:args.max_samples]
    
    print(f"\n[1.3] 样本统计:")
    print(f"  Easy 样本数: {len(easy_samples)}")
    print(f"  Hard 样本数: {len(hard_samples)}")
    print(f"  总样本数: {len(easy_samples) + len(hard_samples)}")
    print(f"  测试样本数: {len(all_samples)}")
    
    # 展开样本（每个样本有 3 条指令）
    print(f"\n[1.4] 展开样本...")
    expanded_samples = []
    for sample in all_samples:
        instructions = sample.get('instructions', [])
        gt_object = sample.get('gt_object', sample.get('object', 'object'))
        gt_mask_path = sample.get('gt_mask_path', '')
        
        if not instructions:
            instructions = [f"segment the {gt_object}"]
        
        for inst in instructions:
            expanded_samples.append({
                'gt_object': gt_object,
                'instruction': inst,
                'gt_mask_path': gt_mask_path,
            })
    
    print(f"  展开后实例数: {len(expanded_samples)}")
    
    # [1.5] 展示 Hard 样本的三条指令使用情况
    print(f"\n[1.5] Hard 样本示例（展示三条指令如何被使用）:")
    
    if len(hard_samples) > 0:
        # 选取前 2 个 Hard 样本进行详细展示
        for sample_idx, hard_sample in enumerate(hard_samples[:2]):
            print(f"\n  {'='*50}")
            print(f"  Hard 原始样本 #{sample_idx + 1}")
            print(f"  {'='*50}")
            
            gt_object = hard_sample.get('gt_object', hard_sample.get('object', 'N/A'))
            occluder = hard_sample.get('object', 'N/A')  # Hard 样本中 object 是遮挡物
            scene = hard_sample.get('scene', 'N/A')
            gt_mask_path = hard_sample.get('gt_mask_path', 'N/A')
            instructions = hard_sample.get('instructions', [])
            
            print(f"  gt_object (目标物体): {gt_object}")
            print(f"  object (遮挡物): {occluder}")
            print(f"  scene (场景): {scene}")
            print(f"  gt_mask_path: {gt_mask_path}")
            print(f"\n  三条语言指令 (全部用于训练):")
            
            for inst_idx, instruction in enumerate(instructions):
                print(f"    [{inst_idx + 1}] {instruction}")
            
            print(f"\n  → 展开后生成 {len(instructions)} 个训练实例")
    else:
        print("  ⚠ 没有 Hard 样本可展示")
    
    # [1.6] 验证三条指令都被使用
    print(f"\n[1.6] 验证指令使用情况:")
    instruction_counts = {}
    for sample in expanded_samples:
        inst = sample['instruction'][:50]  # 取前50字符作为key
        instruction_counts[inst] = instruction_counts.get(inst, 0) + 1
    
    unique_instructions = len(instruction_counts)
    print(f"  展开后唯一指令数: {unique_instructions}")
    print(f"  原始样本数 × 3 = {len(all_samples)} × 3 = {len(all_samples) * 3}")
    print(f"  实际展开实例数: {len(expanded_samples)}")
    
    if len(expanded_samples) == len(all_samples) * 3:
        print(f"  ✓ 验证通过: 每个样本的 3 条指令都已使用")
    else:
        print(f"  ⚠ 注意: 部分样本可能没有 3 条指令")
    
    return expanded_samples, easy_samples, hard_samples


def simulate_training(args, samples, swanlab_logger=None):
    """模拟训练过程"""
    print("\n" + "=" * 60)
    print("  阶段 2: 模拟训练过程")
    print("=" * 60)
    
    print(f"\n[2.1] 训练配置:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Steps per epoch: {args.steps_per_epoch}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  样本数: {len(samples)}")
    
    # 模拟训练循环
    print(f"\n[2.2] 开始模拟训练...")
    
    total_steps = 0
    for epoch in range(args.epochs):
        print(f"\n  === Epoch {epoch + 1}/{args.epochs} ===")
        
        epoch_loss = 0.0
        for step in range(args.steps_per_epoch):
            # 模拟 loss 计算（随机值，逐渐下降）
            base_loss = 2.0 - (epoch * 0.3) - (step * 0.01)
            noise = np.random.uniform(-0.1, 0.1)
            loss = max(0.1, base_loss + noise)
            
            ce_loss = loss * 0.3
            mask_loss = loss * 0.5
            kl_loss = loss * 0.2
            
            epoch_loss += loss
            total_steps += 1
            
            # 模拟学习率
            lr = 0.0003 * (1 - total_steps / (args.epochs * args.steps_per_epoch))
            
            # 打印训练信息
            if step % max(1, args.steps_per_epoch // 3) == 0:
                print(f"    Step [{step + 1}/{args.steps_per_epoch}] "
                      f"Loss: {loss:.4f} (CE: {ce_loss:.4f}, Mask: {mask_loss:.4f}, KL: {kl_loss:.4f}) "
                      f"LR: {lr:.6f}")
            
            # 记录到 SwanLab
            if swanlab_logger is not None:
                try:
                    swanlab_logger.log({
                        "train/loss": loss,
                        "train/ce_loss": ce_loss,
                        "train/mask_loss": mask_loss,
                        "train/kl_loss": kl_loss,
                        "train/lr": lr,
                        "epoch": epoch,
                        "global_step": total_steps,
                    })
                except Exception as e:
                    print(f"    ⚠ SwanLab log failed: {e}")
        
        avg_epoch_loss = epoch_loss / args.steps_per_epoch
        print(f"  Epoch {epoch + 1} 平均 Loss: {avg_epoch_loss:.4f}")
    
    print(f"\n  ✓ 模拟训练完成! 总步数: {total_steps}")
    return total_steps


def test_weight_saving(args):
    """测试权重保存"""
    print("\n" + "=" * 60)
    print("  阶段 3: 测试权重保存")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[3.1] 输出目录: {output_dir}")
    
    # 创建模拟的模型权重
    print(f"\n[3.2] 创建模拟权重...")
    mock_state_dict = {
        "layer1.weight": torch.randn(10, 10),
        "layer1.bias": torch.randn(10),
        "layer2.weight": torch.randn(5, 10),
        "layer2.bias": torch.randn(5),
        "lora_A.weight": torch.randn(8, 256),
        "lora_B.weight": torch.randn(256, 8),
    }
    
    # 打印权重信息
    print(f"  模拟权重数量: {len(mock_state_dict)}")
    total_params = sum(p.numel() for p in mock_state_dict.values())
    print(f"  模拟参数总数: {total_params:,}")
    
    # 保存权重
    print(f"\n[3.3] 保存权重...")
    
    # 方式 1: 保存 state_dict
    ckpt_path = os.path.join(output_dir, "mock_checkpoint.pth")
    torch.save({
        "epoch": args.epochs,
        "state_dict": mock_state_dict,
        "config": {
            "exp_name": args.exp_name,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
        }
    }, ckpt_path)
    print(f"  ✓ 保存到: {ckpt_path}")
    print(f"    文件大小: {os.path.getsize(ckpt_path) / 1024:.2f} KB")
    
    # 方式 2: 保存训练日志
    log_path = os.path.join(output_dir, "training_log.json")
    log_data = {
        "exp_name": args.exp_name,
        "start_time": datetime.now().isoformat(),
        "config": {
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size": args.batch_size,
        },
        "final_loss": 0.5,  # 模拟值
    }
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"  ✓ 日志保存到: {log_path}")
    
    # 验证加载
    print(f"\n[3.4] 验证权重加载...")
    loaded = torch.load(ckpt_path, map_location="cpu")
    print(f"  ✓ 成功加载 checkpoint")
    print(f"    Epoch: {loaded['epoch']}")
    print(f"    State dict keys: {list(loaded['state_dict'].keys())}")
    
    return output_dir


def main():
    args = parse_args()
    
    print("\n" + "=" * 60)
    print("  GLOVER++ VIGOR CPU 调试脚本")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  实验名称: {args.exp_name}")
    print("=" * 60)
    
    # 初始化 SwanLab（如果启用）
    swanlab_logger = None
    if args.use_swanlab and SWANLAB_AVAILABLE:
        try:
            os.environ['SWANLAB_API_KEY'] = "BBd5HKuM6sIhTwyWmgZ6Z"
            swanlab.init(
                project="GLOVER-VIGOR-Debug",
                experiment_name=args.exp_name,
                config={
                    "mode": "cpu_debug",
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                }
            )
            swanlab_logger = swanlab
            print("\n✓ SwanLab 已初始化")
        except Exception as e:
            print(f"\n⚠ SwanLab 初始化失败: {e}")
    
    # 阶段 1: 测试数据集加载
    result = test_dataset_loading(args)
    
    if result is None:
        samples = None
        print("\n❌ 数据集加载失败，跳过后续测试")
        print("请检查数据集路径是否正确")
    else:
        samples, easy_samples, hard_samples = result
        # 阶段 2: 模拟训练过程
        simulate_training(args, samples, swanlab_logger)
    
    # 阶段 3: 测试权重保存
    output_dir = test_weight_saving(args)
    
    # 总结
    print("\n" + "=" * 60)
    print("  调试完成!")
    print("=" * 60)
    print(f"  数据集加载: {'✓ 成功' if samples else '❌ 失败'}")
    print(f"  训练模拟: ✓ 完成")
    print(f"  权重保存: ✓ 完成")
    print(f"  输出目录: {output_dir}")
    if swanlab_logger:
        print(f"  SwanLab: ✓ 已记录")
    print("=" * 60)
    
    # 关闭 SwanLab
    if swanlab_logger:
        try:
            swanlab.finish()
        except:
            pass


if __name__ == "__main__":
    main()
