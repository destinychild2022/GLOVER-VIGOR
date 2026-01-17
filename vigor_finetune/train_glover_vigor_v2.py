"""
GLOVER++ 使用 VIGOR-100K 数据集进行 LoRA 微调的训练脚本 (v2)

增强功能：
- 验证集评估（gIoU/cIoU）
- 训练/验证过程可视化
- 基于验证指标保存最佳模型
- SwanLab 日志记录
"""
import argparse
import os
import shutil
import sys
import time
import random
from functools import partial

import cv2
import deepspeed
import numpy as np
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model

# 导入 SwanLab
try:
    import swanlab
    SWANLAB_AVAILABLE = True
except (ImportError, AttributeError, NameError) as e:
    swanlab = None
    SWANLAB_AVAILABLE = False
    print(f"Warning: swanlab not available ({e}), training will continue without SwanLab logging")

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.GLOVER_plus import GloverForCausalLM
from model.llava import conversation as conversation_lib
from utils.dataset import collate_fn
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    AverageMeter,
    ProgressMeter,
    Summary,
    dict_to_cuda,
    intersectionAndUnionGPU,
)

# 导入 VIGOR 数据集
from vigor_dataset import VIGORDataset, VIGORDatasetMultiInstance


def parse_args(args):
    parser = argparse.ArgumentParser(description="GLOVER++ VIGOR LoRA Finetuning v2")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument("--version", default="/path/to/GLOVER_plus", 
                        help="Pretrained GLOVER++ model path")
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for training",
    )
    parser.add_argument(
        "--image_size", default=1024, type=int, help="image size for SAM"
    )
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument(
        "--vision-tower",
        default="/path/to/clip-vit-large-patch14",
        type=str,
    )
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    parser.add_argument(
        "--use_text_emb_in_suffix_sam", action="store_true", default=False
    )
    parser.add_argument("--train_firs_mask_decoder", action="store_true", default=False)
    parser.add_argument(
        "--use_diff_lr",
        action="store_true",
        default=False,
        help="whether to use different lr for mask decoder and aff decoder",
    )
    parser.add_argument(
        "--train_sec_prompt_encoder", action="store_true", default=False
    )
    parser.add_argument(
        "--lr_ratio",
        default=0.1,
        type=float,
        help="lr ratio between mask decoder and aff decoder",
    )
    
    # VIGOR 数据集参数
    parser.add_argument("--vigor_data_dir", 
                        default="/opt/data/private/LLMSeg/dataset/VIGOR-100K",
                        type=str, help="VIGOR-100K 数据集根目录")
    parser.add_argument("--vigor_split", default="train", type=str,
                        help="训练数据集划分 (train/test/unseen)")
    parser.add_argument("--vigor_val_split", default="test", type=str,
                        help="验证数据集划分 (train/test/unseen)")
    parser.add_argument("--vigor_max_samples", default=None, type=int,
                        help="最大样本数限制 (None 表示使用全部)")
    parser.add_argument("--vigor_use_hard", action="store_true", default=True,
                        help="是否使用 Hard 数据")
    parser.add_argument("--val_max_samples", default=100, type=int,
                        help="验证集最大样本数")
    
    parser.add_argument("--dataset", default="vigor", type=str)
    parser.add_argument("--sample_rates", default="1", type=str)
    parser.add_argument(
        "--sam_vit_path",
        default="/path/to/sam_vit_h_4b8939.pth",
        type=str,
    )
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="glover++_vigor_v2", type=str)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--steps_per_epoch", default=196, type=int)
    parser.add_argument(
        "--batch_size", default=4, type=int, help="batch size per device per step"
    )
    parser.add_argument(
        "--grad_accumulation_steps",
        default=8,
        type=int,
    )
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=0.0003, type=float)
    parser.add_argument("--ce_loss_weight", default=0.0, type=float)
    parser.add_argument("--dice_loss_weight", default=0.5, type=float)
    parser.add_argument("--bce_loss_weight", default=2.0, type=float)
    parser.add_argument("--kl_loss_weight", default=0.1, type=float)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--no_eval", action="store_true", default=False,
                        help="是否禁用验证")
    parser.add_argument("--vision_pretrained", default=None, type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    
    # 可视化参数
    parser.add_argument("--visualize", action="store_true", default=False,
                        help="是否保存可视化图片")
    parser.add_argument("--vis_dir", default="/root/workspace/GLOVER/visualize",
                        type=str, help="可视化图片保存目录")
    parser.add_argument("--max_vis_samples", default=3, type=int,
                        help="每个 epoch 保存的可视化样本数")
    
    # 调试模式参数
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="开启调试模式"
    )
    return parser.parse_args(args)


def save_validation_visualization(input_dict, pred_mask, gt_mask, iou, epoch, vis_idx, args):
    """保存验证可视化图片"""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    
    # 创建保存目录
    save_dir = os.path.join(args.vis_dir, f"epoch_{epoch}")
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取原始图片路径
    image_paths = input_dict.get("image_paths", [])
    if len(image_paths) > 0:
        img_path = image_paths[0]
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.zeros((256, 256, 3), dtype=np.uint8)
    else:
        img = np.zeros((256, 256, 3), dtype=np.uint8)
    
    # 处理 mask
    pred_np = pred_mask[0].cpu().numpy() if pred_mask.dim() > 2 else pred_mask.cpu().numpy()
    gt_np = gt_mask[0].cpu().numpy() if gt_mask.dim() > 2 else gt_mask.cpu().numpy()
    
    # 创建可视化图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # GT Mask
    axes[1].imshow(gt_np, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")
    axes[1].axis('off')
    
    # Pred Mask
    axes[2].imshow(pred_np, cmap='jet', vmin=0, vmax=1)
    iou_val = float(iou[1]) if hasattr(iou, '__len__') and len(iou) > 1 else float(iou[0]) if hasattr(iou, '__len__') else float(iou)
    axes[2].set_title(f"Prediction (IoU: {iou_val:.4f})")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # 保存图片
    save_path = os.path.join(save_dir, f"val_sample_{vis_idx}.png")
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  [可视化] 已保存: {save_path}")


def init_validation_dataset(args, tokenizer):
    """初始化验证数据集"""
    if args.no_eval:
        return None
    
    print(f"\n[验证集] 加载 VIGOR 验证数据集...")
    print(f"  数据目录: {args.vigor_data_dir}")
    print(f"  验证划分: {args.vigor_val_split}")
    print(f"  最大样本数: {args.val_max_samples}")
    
    val_dataset = VIGORDataset(
        base_image_dir=args.vigor_data_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        samples_per_epoch=args.val_max_samples,  # 验证集使用固定样本数
        precision=args.precision,
        image_size=args.image_size,
        data_name="vigor",
        split=args.vigor_val_split,
        max_samples=args.val_max_samples,
        use_hard=args.vigor_use_hard,
        debug=args.debug,
    )
    
    print(f"  验证集大小: {len(val_dataset)} 样本")
    return val_dataset


def validate(val_loader, model_engine, epoch, args, swanlab_logger=None):
    """验证函数：计算 gIoU 和 cIoU"""
    print(f"\n{'='*60}")
    print(f"  开始验证 - Epoch {epoch}")
    print(f"{'='*60}")
    
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    model_engine.eval()

    torch_dtype = torch.float32
    if args.precision == "fp16":
        torch_dtype = torch.half
    elif args.precision == "bf16":
        torch_dtype = torch.bfloat16

    # 随机选择样本进行可视化
    total_samples = len(val_loader.dataset) if hasattr(val_loader, 'dataset') else 100
    if total_samples > args.max_vis_samples:
        selected_indices = set(random.sample(range(total_samples), args.max_vis_samples))
    else:
        selected_indices = set(range(total_samples))
    
    vis_count = 0
    sample_idx = 0

    for input_dict in tqdm.tqdm(val_loader, desc="Validating"):
        torch.cuda.empty_cache()

        device = next(model_engine.parameters()).device
        input_dict = dict_to_cuda(input_dict)

        if args.precision == "fp16":
            input_dict["images"] = input_dict["images"].half()
            input_dict["images_clip"] = input_dict["images_clip"].half()
        elif args.precision == "bf16":
            input_dict["images"] = input_dict["images"].bfloat16()
            input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
        else:
            input_dict["images"] = input_dict["images"].float()
            input_dict["images_clip"] = input_dict["images_clip"].float()

        with torch.no_grad():
            # 移除 dataset 返回的 inference 字段，使用显式的 inference=True
            input_dict.pop('inference', None)
            output_dict = model_engine(
                **input_dict,
                inference=True,
                use_text_emb_in_suffix_sam=args.use_text_emb_in_suffix_sam,
            )

        # 获取预测和 GT
        pred_masks = output_dict.get("pred_masks", None)
        gt_masks = input_dict.get("masks_list", None)
        
        if pred_masks is None or gt_masks is None:
            sample_idx += 1
            continue

        # 处理预测掩码
        pred_mask = pred_masks[0]  # (1, H, W)
        gt_mask = gt_masks[0]  # (1, H, W)
        
        # 二值化预测
        pred_mask = (pred_mask > 0.5).float()
        
        # 确保形状一致
        if pred_mask.shape != gt_mask.shape:
            pred_mask = torch.nn.functional.interpolate(
                pred_mask.unsqueeze(0), size=gt_mask.shape[1:], mode="nearest"
            ).squeeze(0)

        # 计算 IoU
        intersection, union, _ = intersectionAndUnionGPU(
            pred_mask.int().contiguous(), gt_mask.int().contiguous(), 2
        )

        acc_iou = intersection / (union + 1e-8)
        acc_iou[union == 0] += 1.0  # no-object target

        intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
        acc_iou = acc_iou.cpu().numpy()
        intersection_meter.update(intersection)
        union_meter.update(union)
        acc_iou_meter.update(acc_iou, n=1)

        # 可视化：简化条件，确保前 max_vis_samples 个样本被可视化
        if args.visualize and args.local_rank == 0 and vis_count < args.max_vis_samples:
            try:
                save_validation_visualization(
                    input_dict, pred_mask, gt_mask, acc_iou,
                    epoch, vis_count, args
                )
                vis_count += 1
            except Exception as e:
                import traceback
                print(f"  [可视化] 保存图片时出错: {e}")
                traceback.print_exc()
        
        sample_idx += 1

    # 聚合所有 GPU 的结果
    if args.distributed:
        intersection_meter.all_reduce()
        union_meter.all_reduce()
        acc_iou_meter.all_reduce()

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    # 处理 iou_class 可能是 float 或 numpy array 的情况
    if hasattr(iou_class, '__len__') and len(iou_class) > 1:
        ciou = iou_class[1]
    elif hasattr(iou_class, '__len__'):
        ciou = iou_class[0]
    else:
        ciou = float(iou_class)
    
    avg_iou = acc_iou_meter.avg
    if hasattr(avg_iou, '__len__') and len(avg_iou) > 1:
        giou = avg_iou[1]
    elif hasattr(avg_iou, '__len__'):
        giou = avg_iou[0]
    else:
        giou = float(avg_iou)

    if args.local_rank == 0:
        print(f"\n  验证结果: gIoU={giou:.4f}, cIoU={ciou:.4f}")
        
        # 记录到 SwanLab
        if swanlab_logger is not None:
            try:
                swanlab_logger.log({
                    "val/giou": giou,
                    "val/ciou": ciou,
                    "epoch": epoch,
                })
            except Exception as e:
                print(f"  [SwanLab] 记录验证指标失败: {e}")
        
    # 验证结束后切换回训练模式
    model_engine.train()
    
    return giou, ciou


def save_validation_visualization(input_dict, pred_mask, gt_mask, acc_iou, epoch, vis_count, args):
    """保存验证可视化图片"""
    # 获取图像路径
    image_path = input_dict.get('image_paths', [''])[0]
    if not image_path or not os.path.exists(image_path):
        return
    
    # 读取原始图像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    # 转换掩码为 numpy
    pred_mask_np = pred_mask.detach().cpu().numpy()
    if len(pred_mask_np.shape) == 3:
        pred_mask_np = pred_mask_np[0]
    gt_mask_np = gt_mask.detach().cpu().numpy()
    if len(gt_mask_np.shape) == 3:
        gt_mask_np = gt_mask_np[0]
    
    # 调整掩码大小
    if pred_mask_np.shape != (h, w):
        pred_mask_np = cv2.resize(pred_mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    if gt_mask_np.shape != (h, w):
        gt_mask_np = cv2.resize(gt_mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    
    # 二值化
    pred_mask_np = (pred_mask_np > 0.5).astype(np.uint8)
    gt_mask_np = (gt_mask_np > 0.5).astype(np.uint8)
    
    # 创建叠加图像
    # GT掩码叠加（绿色）
    gt_overlay = image.copy()
    gt_overlay[gt_mask_np > 0] = (
        image[gt_mask_np > 0] * 0.5 + 
        np.array([0, 255, 0]) * 0.5
    ).astype(np.uint8)
    
    # 预测掩码叠加（红色）
    pred_overlay = image.copy()
    pred_overlay[pred_mask_np > 0] = (
        image[pred_mask_np > 0] * 0.5 + 
        np.array([255, 0, 0]) * 0.5
    ).astype(np.uint8)
    
    # 拼接图像：左侧GT，右侧预测
    combined_image = np.hstack([gt_overlay, pred_overlay])
    
    # 计算IoU
    current_iou = acc_iou[1] if len(acc_iou) > 1 else acc_iou[0]
    
    # 添加文字标题
    title_text = f"IoU: {current_iou:.3f} | Epoch: {epoch}"
    text_height = 40
    combined_image_with_text = np.ones((combined_image.shape[0] + text_height, combined_image.shape[1], 3), dtype=np.uint8) * 255
    combined_image_with_text[text_height:, :] = combined_image
    
    cv2.putText(combined_image_with_text, title_text, 
               (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(combined_image_with_text, "GT (Green)", 
               (10, combined_image_with_text.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 0), 1)
    cv2.putText(combined_image_with_text, "Pred (Red)", 
               (w + 10, combined_image_with_text.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 0, 0), 1)
    
    # 保存图像（放在 val 子目录）
    save_dir = os.path.join(args.vis_dir, "val")
    os.makedirs(save_dir, exist_ok=True)
    
    image_name = os.path.basename(image_path)
    save_path = os.path.join(save_dir, f"val_epoch{epoch}_sample{vis_count}_{image_name}")
    
    # 转换为BGR格式保存
    combined_image_bgr = cv2.cvtColor(combined_image_with_text, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, combined_image_bgr)
    
    print(f"  [验证可视化] 已保存: {save_path}")


def save_training_visualization(input_dict, output_dict, epoch, global_step, vis_count, args):
    """保存训练可视化图片"""
    try:
        # 获取图像路径
        image_paths = input_dict.get('image_paths', None)
        if image_paths is None or len(image_paths) == 0:
            return False
        
        image_path = image_paths[0]
        if not image_path or not os.path.exists(image_path):
            return False
        
        # 读取原始图像
        image = cv2.imread(image_path)
        if image is None:
            return False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # 获取预测掩码
        pred_masks = output_dict.get("pred_masks", None)
        if pred_masks is None or len(pred_masks) == 0:
            return False
        
        pred_mask = pred_masks[0]  # 取第一个样本
        pred_mask_np = pred_mask.detach().cpu().numpy()
        if len(pred_mask_np.shape) == 3:
            pred_mask_np = pred_mask_np[0]
        
        # 获取 GT 掩码
        gt_masks = input_dict.get("masks", None)
        if gt_masks is None or len(gt_masks) == 0:
            return False
        
        gt_mask = gt_masks[0]
        gt_mask_np = gt_mask.detach().cpu().numpy()
        if len(gt_mask_np.shape) == 3:
            gt_mask_np = gt_mask_np[0]
        
        # 调整掩码大小
        if pred_mask_np.shape != (h, w):
            pred_mask_np = cv2.resize(pred_mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        if gt_mask_np.shape != (h, w):
            gt_mask_np = cv2.resize(gt_mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        
        # 二值化
        pred_mask_np = (pred_mask_np > 0.5).astype(np.uint8)
        gt_mask_np = (gt_mask_np > 0.5).astype(np.uint8)
        
        # 创建叠加图像
        # GT掩码叠加（绿色）
        gt_overlay = image.copy()
        gt_overlay[gt_mask_np > 0] = (
            image[gt_mask_np > 0] * 0.5 + 
            np.array([0, 255, 0]) * 0.5
        ).astype(np.uint8)
        
        # 预测掩码叠加（红色）
        pred_overlay = image.copy()
        pred_overlay[pred_mask_np > 0] = (
            image[pred_mask_np > 0] * 0.5 + 
            np.array([255, 0, 0]) * 0.5
        ).astype(np.uint8)
        
        # 拼接图像：左侧GT，右侧预测
        combined_image = np.hstack([gt_overlay, pred_overlay])
        
        # 计算IoU
        intersection = np.logical_and(pred_mask_np > 0, gt_mask_np > 0)
        union = np.logical_or(pred_mask_np > 0, gt_mask_np > 0)
        current_iou = np.sum(intersection) / (np.sum(union) + 1e-8)
        
        # 获取当前 loss
        loss = output_dict.get("loss", None)
        loss_str = f"Loss: {loss.item():.4f}" if loss is not None else ""
        
        # 添加文字标题
        title_text = f"Train | Epoch: {epoch} | Step: {global_step} | IoU: {current_iou:.3f} | {loss_str}"
        text_height = 40
        combined_image_with_text = np.ones((combined_image.shape[0] + text_height, combined_image.shape[1], 3), dtype=np.uint8) * 255
        combined_image_with_text[text_height:, :] = combined_image
        
        cv2.putText(combined_image_with_text, title_text, 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(combined_image_with_text, "GT (Green)", 
                   (10, combined_image_with_text.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 0), 1)
        cv2.putText(combined_image_with_text, "Pred (Red)", 
                   (w + 10, combined_image_with_text.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 0, 0), 1)
        
        # 保存图像
        save_dir = os.path.join(args.vis_dir, "train")
        os.makedirs(save_dir, exist_ok=True)
        
        image_name = os.path.basename(image_path)
        save_path = os.path.join(save_dir, f"epoch{epoch}_step{global_step}_sample{vis_count}_{image_name}")
        
        # 转换为BGR格式保存
        combined_image_bgr = cv2.cvtColor(combined_image_with_text, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, combined_image_bgr)
        
        print(f"  [训练可视化] 已保存: {save_path}")
        return True
        
    except Exception as e:
        print(f"  [训练可视化] 保存失败: {e}")
        return False


def main(args):
    args = parse_args(args)
    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    
    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.vis_dir, exist_ok=True)
        
        # 初始化 SwanLab
        if SWANLAB_AVAILABLE and swanlab is not None:
            try:
                os.environ['SWANLAB_API_KEY'] = "BBd5HKuM6sIhTwyWmgZ6Z"
                swanlab.init(
                    project="GLOVER-VIGOR",
                    experiment_name=args.exp_name,
                    config={
                        "exp_name": args.exp_name,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "steps_per_epoch": args.steps_per_epoch,
                        "grad_accumulation_steps": args.grad_accumulation_steps,
                        "precision": args.precision,
                        "image_size": args.image_size,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "lora_dropout": args.lora_dropout,
                        "vigor_data_dir": args.vigor_data_dir,
                        "vigor_split": args.vigor_split,
                        "vigor_val_split": args.vigor_val_split,
                    }
                )
                print("SwanLab initialized successfully!")
            except Exception as e:
                print(f"Warning: swanlab init failed: {e}, continuing without SwanLab")
        elif not SWANLAB_AVAILABLE:
            print("Warning: swanlab not installed, skipping SwanLab logging")


    # Create tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    # 使用 additional_special_tokens 注册 [SEG]
    tokenizer.add_special_tokens({'additional_special_tokens': ["[SEG]"]})
    args.seg_token_idx = tokenizer.convert_tokens_to_ids("[SEG]")

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )

    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "ce_loss_weight": args.ce_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "kl_loss_weight": args.kl_loss_weight,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
    }
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    # Load GLOVER++ model
    print(f"Loading GLOVER++ model from {args.version}...")
    model = GloverForCausalLM.from_pretrained(
        args.version, torch_dtype=torch_dtype, low_cpu_mem_usage=True, **model_args
    )
    
    # Resize token embeddings for [SEG] token
    model.resize_token_embeddings(len(tokenizer))
    
    # Load SAM weights
    print(f"Loading SAM weights from {args.sam_vit_path}...")
    suffix_sam_weight = torch.load(args.sam_vit_path, map_location="cpu")
    model.get_model().visual_model1.load_state_dict(suffix_sam_weight, strict=True)

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=args.local_rank)

    # Freeze vision tower and mm_projector
    for p in vision_tower.parameters():
        p.requires_grad = False
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]

    # Initialize LoRA
    lora_r = args.lora_r
    if lora_r > 0:

        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if (
                    isinstance(module, cls)
                    and all(
                        [
                            x not in name
                            for x in [
                                "visual_model",
                                "visual_model1",
                                "vision_tower",
                                "mm_projector",
                                "text_hidden_fcs",
                            ]
                        ]
                    )
                    and any([x in name for x in lora_target_modules])
                ):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))

        lora_alpha = args.lora_alpha
        lora_dropout = args.lora_dropout
        lora_target_modules = find_linear_layers(
            model, args.lora_target_modules.split(",")
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    model.resize_token_embeddings(len(tokenizer))
    
    # Set requires_grad for specific layers
    for n, p in model.named_parameters():
        if any(
            [
                x in n
                for x in [
                    "lora_A",
                    "lora_B",
                    "lm_head",
                    "embed_tokens",
                    "text_hidden_fcs",
                ]
            ]
        ):
            p.requires_grad = not (args.ce_loss_weight == 0.0)

    for n, p in model.named_parameters():
        if "visual_model1." in n:
            if "prompt_encoder" in n:
                p.requires_grad = args.train_sec_prompt_encoder
            elif "image_encoder" in n:
                p.requires_grad = False
            elif "mask_decoder" in n:
                p.requires_grad = True
        if "visual_model." in n:
            p.requires_grad = False

    if args.train_firs_mask_decoder:
        for n, p in model.named_parameters():
            if "visual_model." and "mask_decoder" in n:
                p.requires_grad = True

    world_size = torch.cuda.device_count()
    args.distributed = world_size > 1
    
    # Create VIGOR dataset
    print(f"\nLoading VIGOR training dataset from {args.vigor_data_dir}...")
    train_dataset = VIGORDataset(
        base_image_dir=args.vigor_data_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        samples_per_epoch=args.batch_size
        * args.grad_accumulation_steps
        * args.steps_per_epoch
        * world_size,
        precision=args.precision,
        image_size=args.image_size,
        data_name="vigor",
        split=args.vigor_split,
        max_samples=args.vigor_max_samples,
        use_hard=args.vigor_use_hard,
        debug=args.debug,
    )
    print(f"Training with {len(train_dataset)} samples from VIGOR dataset.")

    # Create validation dataset
    val_dataset = init_validation_dataset(args, tokenizer)

    # DeepSpeed config
    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "gradient_clipping": 1.0,
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": args.steps_per_epoch * args.epochs // 10,
                "warmup_type": "linear",
            },
        },
        "fp16": {
            "enabled": args.precision == "fp16",
        },
        "bf16": {
            "enabled": args.precision == "bf16",
        },

        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
        },
    }

    if args.use_diff_lr:
        param_groups = []
        visual_model_params = []
        visual_model1_params = []
        other_params = []

        for n, p in model.named_parameters():
            if "visual_model." in n and p.requires_grad:
                visual_model_params.append(p)
            elif "visual_model1." in n and p.requires_grad:
                visual_model1_params.append(p)
            elif p.requires_grad:
                other_params.append(p)

        if visual_model_params:
            param_groups.append(
                {"params": visual_model_params, "lr": args.lr * args.lr_ratio}
            )
        if visual_model1_params:
            param_groups.append({"params": visual_model1_params, "lr": args.lr})
        if other_params:
            param_groups.append({"params": other_params, "lr": args.lr})
        
        optimizer = torch.optim.AdamW(param_groups, betas=(args.beta1, args.beta2), weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=0.0
        )

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        training_data=train_dataset,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
        ),
        config=ds_config,
    )

    # Create validation dataloader
    val_loader = None
    if val_dataset is not None:
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset, shuffle=False, drop_last=False
        ) if args.distributed else None
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=val_sampler,
            collate_fn=partial(
                collate_fn,
                tokenizer=tokenizer,
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                local_rank=args.local_rank,
            ),
        )

    # Resume checkpoint
    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume and os.path.exists(args.resume):
        print(f"\n{'='*60}")
        print(f"  正在加载 Checkpoint: {args.resume}")
        print(f"{'='*60}")
        
        # 1. 加载 LoRA 适配器权重
        lora_path = os.path.join(args.resume, "lora_adapter")
        if os.path.exists(lora_path):
            from peft import PeftModel
            # 注意：model_engine.module 是 PeftModel，我们需要加载 adapter 权重
            model_engine.module.load_adapter(lora_path, adapter_name="default")
            print(f"  ✅ LoRA 权重加载成功: {lora_path}")
        
        # 2. 加载 SAM mask decoder 权重
        sam_decoder_path = os.path.join(args.resume, "sam_mask_decoder.pt")
        if os.path.exists(sam_decoder_path):
            sam_state = torch.load(sam_decoder_path, map_location="cpu", weights_only=False)
            base_model = model_engine.module.base_model.model if hasattr(model_engine.module, 'base_model') else model_engine.module
            for name, param in base_model.named_parameters():
                if name in sam_state:
                    param.data.copy_(sam_state[name].to(param.device))
            print(f"  ✅ SAM Mask Decoder 权重加载成功: {sam_decoder_path}")
        
        # 注意：DeepSpeed ZeRO-2 优化器状态格式复杂，跳过加载
        # 模型权重（LoRA + SAM decoder）已正确加载，这是最重要的
        print(f"  ℹ️ 优化器/Scheduler 状态将从头初始化（DeepSpeed ZeRO-2 不支持手动加载）")
        
        # 5. 加载训练元信息
        meta_path = os.path.join(args.resume, "training_meta.json")
        if os.path.exists(meta_path):
            import json
            with open(meta_path, "r") as f:
                meta = json.load(f)
            args.start_epoch = meta.get("epoch", 0) + 1  # 从下一个 epoch 开始
            best_score = meta.get("best_giou", 0.0)
            cur_ciou = meta.get("best_ciou", 0.0)
            print(f"  ✅ 训练元信息加载成功")
            print(f"     - 从 Epoch {args.start_epoch} 继续训练")
            print(f"     - 历史最佳 gIoU: {best_score:.4f}, cIoU: {cur_ciou:.4f}")
        
        print(f"{'='*60}\n")

    train_iter = iter(train_loader)
    
    # 如果不是 Resume，则使用默认值
    if not (args.resume and os.path.exists(args.resume)):
        best_score, cur_ciou = 0.0, 0.0
    
    # 获取 swanlab logger
    swanlab_logger = swanlab if (args.local_rank == 0 and SWANLAB_AVAILABLE and swanlab is not None) else None

    try:
        for epoch in range(args.start_epoch, args.epochs):
            # Train for one epoch
            train_iter = train(
                train_loader,
                model_engine,
                epoch,
                scheduler,
                train_iter,
                args,
                swanlab_logger=swanlab_logger,
            )

            # Validate
            is_best = False
            if val_loader is not None and not args.no_eval:
                giou, ciou = validate(val_loader, model_engine, epoch, args, swanlab_logger)
                # 第一个 epoch 或者 giou 超过历史最高时都算 is_best
                is_best = (epoch == args.start_epoch) or (giou > best_score)
                best_score = max(giou, best_score)
                cur_ciou = ciou if is_best else cur_ciou

            # Save checkpoint (only best or if no_eval)
            if args.no_eval or is_best:
                save_dir = os.path.join(args.log_dir, "ckpt_model")
                if args.local_rank == 0:
                    # 安全删除旧 checkpoint：先重命名再异步删除
                    if os.path.exists(save_dir):
                        try:
                            backup_dir = save_dir + f"_backup_epoch{epoch}"
                            if os.path.exists(backup_dir):
                                shutil.rmtree(backup_dir, ignore_errors=True)
                            os.rename(save_dir, backup_dir)
                            # 异步删除备份目录
                            import threading
                            def delete_backup():
                                try:
                                    shutil.rmtree(backup_dir, ignore_errors=True)
                                except:
                                    pass
                            threading.Thread(target=delete_backup, daemon=True).start()
                        except Exception as e:
                            print(f"  [警告] 重命名checkpoint目录失败: {e}，尝试直接删除")
                            try:
                                shutil.rmtree(save_dir, ignore_errors=True)
                            except Exception as e2:
                                print(f"  [警告] 删除checkpoint目录也失败: {e2}")
                    print(f"\n  [保存] 新的最佳模型: gIoU={best_score:.4f}, cIoU={cur_ciou:.4f}")
                
                # 保存轻量级权重（只保存 LoRA + SAM mask decoder）
                if args.local_rank == 0:
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # 1. 保存 LoRA 适配器权重 (~30-50 MB)
                    lora_save_path = os.path.join(save_dir, "lora_adapter")
                    # 获取基础模型（去掉 DeepSpeed 包装）
                    base_model = model_engine.module
                    base_model.save_pretrained(lora_save_path)
                    print(f"  [保存] LoRA 权重已保存到: {lora_save_path}")
                    
                    # 2. 保存 SAM mask decoder 权重（如果训练了的话）
                    if args.train_firs_mask_decoder:
                        sam_decoder_path = os.path.join(save_dir, "sam_mask_decoder.pt")
                        # 提取 mask decoder 的 state_dict
                        mask_decoder_state = {}
                        for name, param in base_model.named_parameters():
                            if "visual_model.mask_decoder" in name or "visual_model1.mask_decoder" in name:
                                mask_decoder_state[name] = param.data.cpu()
                        torch.save(mask_decoder_state, sam_decoder_path)
                        print(f"  [保存] SAM Mask Decoder 权重已保存到: {sam_decoder_path}")
                    
                    # 3. 保存训练元信息
                    meta_path = os.path.join(save_dir, "training_meta.json")
                    import json
                    meta = {
                        "epoch": epoch,
                        "best_giou": float(best_score),
                        "best_ciou": float(cur_ciou),
                        "base_model": args.version,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                    }
                    with open(meta_path, "w") as f:
                        json.dump(meta, f, indent=2)
                    print(f"  [保存] 训练元信息已保存到: {meta_path}")
                    
                    # 注意：DeepSpeed ZeRO-2 优化器状态格式复杂，不再保存
                    # Resume 时优化器会从头初始化，但模型权重是正确的

    except KeyboardInterrupt:
        if args.local_rank == 0:
            print("\n[信息] 收到中断信号（Ctrl+C），正在优雅退出...")
            print("[信息] 训练已停止，可以安全退出")
        sys.exit(0)

    print(f"\n{'='*60}")
    print(f"  训练完成!")
    print(f"  最佳 gIoU: {best_score:.4f}")
    print(f"  对应 cIoU: {cur_ciou:.4f}")
    print(f"  权重保存: {args.log_dir}/ckpt_model")
    print(f"  可视化图: {args.vis_dir}")
    print(f"{'='*60}")


def train(
    train_loader,
    model,
    epoch,
    scheduler,
    train_iter,
    args,
    swanlab_logger=None,
):
    """Main training loop."""
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    ce_losses = AverageMeter("CeLoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")
    kl_losses = AverageMeter("KlLoss", ":.4f")

    progress = ProgressMeter(
        args.steps_per_epoch,
        [
            batch_time,
            losses,
            ce_losses,
            mask_losses,
            kl_losses,
        ],
        prefix="Epoch: [{}]".format(epoch),
    )

    # Switch to train mode
    model.train()
    end = time.time()
    
    for global_step in range(args.steps_per_epoch):
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)

            if args.precision == "fp16":
                input_dict["images"] = input_dict["images"].half()
                input_dict["images_clip"] = input_dict["images_clip"].half()
            elif args.precision == "bf16":
                input_dict["images"] = input_dict["images"].bfloat16()
                input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
            else:
                input_dict["images"] = input_dict["images"].float()
                input_dict["images_clip"] = input_dict["images_clip"].float()
                
            output_dict = model(
                **input_dict,
                use_text_emb_in_suffix_sam=args.use_text_emb_in_suffix_sam,
            )

            loss = output_dict["loss"]
            ce_loss = output_dict["ce_loss"]
            mask_loss = output_dict["mask_loss"]
            kl_loss = output_dict["kl_loss"]

            losses.update(loss.item(), input_dict["images"].size(0))
            ce_losses.update(ce_loss.item(), input_dict["images"].size(0))
            mask_losses.update(mask_loss.item(), input_dict["images"].size(0))
            kl_losses.update(kl_loss.item(), input_dict["images"].size(0))
            model.backward(loss)
            model.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()

                losses.all_reduce()
                ce_losses.all_reduce()
                mask_losses.all_reduce()
                kl_losses.all_reduce()

            if args.local_rank == 0:
                progress.display(global_step + 1)
                
                # 记录到 SwanLab
                if swanlab_logger is not None:
                    try:
                        swanlab_logger.log({
                            "train/loss": losses.avg,
                            "train/ce_loss": ce_losses.avg,
                            "train/mask_loss": mask_losses.avg,
                            "train/kl_loss": kl_losses.avg,
                            "metrics/total_secs_per_batch": batch_time.avg,
                            "metrics/data_secs_per_batch": data_time.avg,
                            "epoch": epoch,
                            "global_step": global_step + epoch * args.steps_per_epoch,
                        })
                    except Exception as e:
                        print(f"Warning: swanlab log failed: {e}")

            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            mask_losses.reset()
            kl_losses.reset()

        if global_step != 0:
            curr_lr = scheduler.get_last_lr()
            if args.local_rank == 0:
                # 记录学习率到 SwanLab
                if swanlab_logger is not None:
                    try:
                        swanlab_logger.log({"train/lr": curr_lr[0]})
                    except Exception as e:
                        print(f"Warning: swanlab log lr failed: {e}")

    return train_iter


if __name__ == "__main__":
    main(sys.argv[1:])
