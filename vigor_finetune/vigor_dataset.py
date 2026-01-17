"""
VIGOR-100K Dataset for GLOVER++ Training

基于 VIGOR 项目的 vigor_dataset_multi_instance.py 改编
适配 GLOVER++ 模型的数据格式要求

特点：
- 使用数据集自带的 3 条指令 (instructions 字段)
- Easy 和 Hard 数据混合训练
- 使用 gt_object 字段作为物体名称
- 每个样本展开为 3 个训练实例
"""
import json
import os
import random
import re
from typing import List, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.segment_anything.utils.transforms import ResizeLongestSide

# GLOVER 使用的常量
DEFAULT_IMAGE_TOKEN = "<image>"
ANSWER_LIST = [
    "You can interact with the highlighted area [SEG].",
    "The interaction region is [SEG].",
    "Sure, [SEG].",
    "It is [SEG].",
]


class VIGORDataset(torch.utils.data.Dataset):
    """
    VIGOR-100K Dataset for GLOVER++ Training (多实例版本)
    
    特点：
    - 每个样本包含 3 条指令，全部用于训练
    - Easy 和 Hard 数据混合
    - 使用 gt_object 字段作为物体名称
    - 输出格式与 GLOVER 原有数据集兼容
    """
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        base_image_dir: str,
        tokenizer,
        vision_tower: str,
        samples_per_epoch: int = 500 * 8 * 2 * 10,
        precision: str = "bf16",
        image_size: int = 1024,
        data_name: str = "vigor",
        split: str = "train",
        max_samples: Optional[int] = None,
        use_hard: bool = True,
        debug: bool = False,
    ):
        """
        Args:
            base_image_dir: VIGOR-100K 数据集根目录
            tokenizer: HuggingFace tokenizer
            vision_tower: CLIP 模型路径
            samples_per_epoch: 每个 epoch 的样本数
            precision: 训练精度 (fp32/fp16/bf16)
            image_size: 图像尺寸
            data_name: 数据集名称
            split: 数据划分 (train/test/unseen)
            max_samples: 最大原始样本数限制 (展开前)
            use_hard: 是否同时使用 Hard 数据
            debug: 是否开启调试模式
        """
        self.samples_per_epoch = samples_per_epoch
        self.base_image_dir = base_image_dir
        self.image_size = image_size
        self.img_size = image_size  # 兼容 preprocess 方法
        self.tokenizer = tokenizer
        self.precision = precision
        self.split = split
        self.debug = debug
        self.use_hard = use_hard
        self.transform = ResizeLongestSide(image_size)
        
        # 加载 CLIP 处理器
        local_files_only = os.path.exists(vision_tower) and os.path.isdir(vision_tower)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            vision_tower, local_files_only=local_files_only
        )
        
        self.answer_list = ANSWER_LIST
        self.data_name = data_name
        
        # 加载并展开样本 (每个原始样本 -> 3个训练实例)
        self.samples, self.stats = self._load_and_expand_samples(max_samples, use_hard)
        
        # 打印初始化信息
        self._print_init_info()

    def _load_and_expand_samples(
        self, 
        max_samples: Optional[int], 
        use_hard: bool
    ) -> tuple:
        """
        加载 Easy 和 Hard 数据，并将每个原始样本展开为 3 个训练实例
        
        Returns:
            tuple: (展开后的样本列表, 统计信息字典)
        """
        all_raw_samples = []
        easy_raw_samples = []
        hard_raw_samples = []
        stats = {
            'easy_count': 0,
            'hard_count': 0,
            'total_raw': 0,
            'total_expanded': 0,
            'hard_samples': [],  # 用于调试打印
        }
        
        # 1. 加载 Easy 数据
        easy_json_path = os.path.join(
            self.base_image_dir, self.split, "open_vocab_grasp_easy.json"
        )
        if os.path.exists(easy_json_path):
            with open(easy_json_path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "samples" in data:
                easy_raw_samples = data["samples"]
            elif isinstance(data, list):
                easy_raw_samples = data
            stats['easy_count'] = len(easy_raw_samples)
            all_raw_samples.extend(easy_raw_samples)
        
        # 2. 加载 Hard 数据 (如果开启)
        if use_hard:
            hard_json_path = os.path.join(
                self.base_image_dir, self.split, "open_vocab_grasp_hard.json"
            )
            if os.path.exists(hard_json_path):
                with open(hard_json_path, "r") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "samples" in data:
                    hard_raw_samples = data["samples"]
                elif isinstance(data, list):
                    hard_raw_samples = data
                stats['hard_count'] = len(hard_raw_samples)
                stats['hard_samples'] = hard_raw_samples[:5]  # 保存前5个用于调试
                all_raw_samples.extend(hard_raw_samples)
        
        # 3. 限制原始样本数
        if max_samples is not None:
            all_raw_samples = all_raw_samples[:max_samples]
        
        stats['total_raw'] = len(all_raw_samples)
        
        # 4. 将每个原始样本展开为 3 个训练实例 (对应 3 条指令)
        expanded_samples = []
        for raw_sample in all_raw_samples:
            expanded = self._expand_sample(raw_sample)
            expanded_samples.extend(expanded)
        
        stats['total_expanded'] = len(expanded_samples)
        
        return expanded_samples, stats

    def _print_init_info(self):
        """打印初始化信息，调试模式下打印更详细的信息"""
        print("\n" + "=" * 60)
        print("  VIGOR Dataset 初始化完成")
        print("=" * 60)
        print(f"  数据目录: {self.base_image_dir}")
        print(f"  数据划分: {self.split}")
        print(f"  混合模式: {'Easy + Hard' if self.use_hard else 'Easy Only'}")
        print("-" * 60)
        print(f"  Easy 原始样本数: {self.stats['easy_count']}")
        print(f"  Hard 原始样本数: {self.stats['hard_count']}")
        print(f"  原始样本总数: {self.stats['total_raw']}")
        print(f"  展开后实例数: {self.stats['total_expanded']} (每样本 3 条指令)")
        print(f"  samples_per_epoch: {self.samples_per_epoch}")
        print("=" * 60)
        
        # 调试模式：打印示例样本
        if self.debug and self.stats['hard_samples']:
            print("\n" + "=" * 60)
            print("  [调试模式] Hard 样本示例")
            print("=" * 60)
            for i, sample in enumerate(self.stats['hard_samples'][:3]):
                print(f"\n--- Hard 样本 #{i+1} ---")
                print(f"  object (被遮挡物体): {sample.get('object', 'N/A')}")
                print(f"  gt_object (目标物体): {sample.get('gt_object', 'N/A')}")
                print(f"  scene: {sample.get('scene', 'N/A')}")
                print(f"  gt_mask_path: {sample.get('gt_mask_path', 'N/A')}")
                instructions = sample.get('instructions', [])
                print(f"  instructions ({len(instructions)} 条):")
                for j, inst in enumerate(instructions):
                    print(f"    [{j+1}] {inst}")
            print("=" * 60 + "\n")

    def _expand_sample(self, raw_sample: Dict) -> List[Dict]:
        """
        将一个原始样本展开为多个训练实例
        每条 instruction 对应一个训练实例
        
        Args:
            raw_sample: 原始 JSON 样本
            
        Returns:
            展开后的样本列表
        """
        gt_mask_path_rel = raw_sample.get('gt_mask_path', '')
        if not gt_mask_path_rel:
            return []
        
        # 提取图像编号
        mask_filename = os.path.basename(gt_mask_path_rel)
        # 支持任意位数的图像编号 (1, 12, 123, 1234 等)
        match = re.match(r'^(\d+)_', mask_filename)
        if not match:
            return []
        
        img_num = match.group(1)
        img_name = f"{img_num}.png"
        
        # 构建完整路径
        image_path = os.path.join(self.base_image_dir, self.split, img_name)
        gt_mask_path = os.path.join(self.base_image_dir, self.split, gt_mask_path_rel)
        
        # ✅ 使用 gt_object 字段作为物体名称 (优先于 object)
        object_name = raw_sample.get('gt_object', raw_sample.get('object', 'object'))
        
        # 获取指令列表 (通常有 3 条)
        instructions = raw_sample.get('instructions', [])
        if not instructions:
            # 如果没有指令，使用默认指令
            instructions = [f"segment the {object_name}"]
        
        # 展开：每条指令对应一个训练实例
        expanded = []
        for instruction in instructions:
            expanded.append({
                'image_path': image_path,
                'gt_mask_path': gt_mask_path,
                'instruction': instruction,  # 使用数据集自带的指令
                'gt_object': object_name,    # 使用 gt_object
                'scene': raw_sample.get('scene', ''),
                'img_name': img_name,
            })
        
        return expanded

    def __len__(self):
        return self.samples_per_epoch

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.img_size - h
        padw = self.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def __getitem__(self, idx):
        """
        获取一个训练样本
        
        Returns:
            tuple: (image_path, image, image_clip, conversations, masks, resize, question)
            与 GLOVER 原有数据集格式兼容
        """
        # 随机选择一个展开后的样本
        sample_idx = random.randint(0, len(self.samples) - 1)
        sample = self.samples[sample_idx]
        
        image_path = sample['image_path']
        gt_mask_path = sample['gt_mask_path']
        instruction = sample['instruction']  # 使用数据集自带的指令
        
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 预处理图像用于 CLIP
        image_clip = self.clip_image_processor.preprocess(image, return_tensors="pt")[
            "pixel_values"
        ][0]
        
        # 预处理图像用于 SAM
        image = self.transform.apply_image(image)
        resize = image.shape[:2]
        
        # 读取 GT mask
        label = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            print(f"Warning: GT mask not found: {gt_mask_path}")
            label = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        else:
            # VIGOR 使用 0 表示目标区域，转换为 1 表示目标
            label = (label == 0).astype(np.float32)
        
        # 构建问题 (使用数据集自带的指令)
        question = f"{DEFAULT_IMAGE_TOKEN}\n{instruction}"
        if "Please output segmentation mask" not in instruction:
            question = question + " Please output segmentation mask."
        
        # 随机选择回答模板
        answer = random.choice(self.answer_list)
        
        # 构建对话
        conversations = []
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        conversations.append(conv.get_prompt())
        
        # 归一化和 padding
        image = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
        
        # 处理 mask
        masks = torch.from_numpy(label).float()
        masks = masks.unsqueeze(0)
        
        return (
            image_path,
            image,
            image_clip,
            conversations,
            masks,
            resize,
            question,
            False,
        )


class VIGORDatasetMultiInstance(torch.utils.data.Dataset):
    """
    VIGOR-100K 多实例数据集 (完整版)
    
    与 VIGOR 项目的 vigor_dataset_multi_instance.py 保持一致的接口
    支持传入预加载的 samples 列表
    """
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        json_path: Optional[str],
        tokenizer,
        vision_tower: str,
        precision: str = "bf16",
        image_size: int = 1024,
        data_base_dir: str = "/opt/data/private/LLMSeg/dataset/VIGOR-100K",
        split: str = "train",
        sam_mask_helper = None,  # 保留接口兼容性
        max_samples: Optional[int] = None,
        is_train: bool = True,
        samples: Optional[List[Dict]] = None,  # 预加载的样本列表
        debug_meta: bool = False,
    ):
        """
        Args:
            json_path: JSON 文件路径 (如果 samples 不为 None 则忽略)
            tokenizer: HuggingFace tokenizer
            vision_tower: CLIP 模型路径
            precision: 训练精度
            image_size: 图像尺寸
            data_base_dir: VIGOR-100K 数据集根目录
            split: 数据划分
            sam_mask_helper: SAM mask 辅助类 (保留接口兼容)
            max_samples: 最大样本数限制
            is_train: 是否为训练模式
            samples: 预加载的原始样本列表
            debug_meta: 是否打印调试信息
        """
        self.json_path = json_path
        self.data_base_dir = data_base_dir
        self.split = split
        self.image_size = image_size
        self.img_size = image_size
        self.tokenizer = tokenizer
        self.precision = precision
        self.is_train = is_train
        self.debug_meta = debug_meta
        self.transform = ResizeLongestSide(image_size)
        
        # 加载 CLIP 处理器
        local_files_only = os.path.exists(vision_tower) and os.path.isdir(vision_tower)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            vision_tower, local_files_only=local_files_only
        )
        
        self.max_samples = max_samples
        self.answer_list = ANSWER_LIST
        
        # 加载并标准化样本
        if samples is not None:
            # 使用传入的样本列表
            self.samples = self._normalize_and_expand_samples(samples)
        elif json_path is not None:
            # 从 JSON 文件加载
            self.samples = self._load_from_json(json_path)
        else:
            self.samples = []
        
        print(f"VIGORDatasetMultiInstance: {len(self.samples)} 个训练实例")

    def _normalize_and_expand_samples(self, raw_samples: List[Dict]) -> List[Dict]:
        """
        将原始样本列表标准化并展开为训练实例
        """
        if self.max_samples is not None:
            raw_samples = raw_samples[:self.max_samples]
        
        expanded = []
        for raw in raw_samples:
            gt_mask_path_rel = raw.get('gt_mask_path', '')
            if not gt_mask_path_rel:
                continue
            
            # 提取图像编号
            mask_filename = os.path.basename(gt_mask_path_rel)
            match = re.match(r'^(\d+)_', mask_filename)
            if not match:
                continue
            
            img_num = match.group(1)
            img_name = f"{img_num}.png"
            
            image_path = os.path.join(self.data_base_dir, self.split, img_name)
            gt_mask_path = os.path.join(self.data_base_dir, self.split, gt_mask_path_rel)
            
            # ✅ 使用 gt_object 字段
            object_name = raw.get('gt_object', raw.get('object', 'object'))
            
            # 获取指令列表
            instructions = raw.get('instructions', [])
            if not instructions:
                instructions = [f"segment the {object_name}"]
            
            # 展开每条指令
            for instruction in instructions:
                expanded.append({
                    'image_path': image_path,
                    'gt_mask_path': gt_mask_path,
                    'instruction': instruction,
                    'gt_object': object_name,
                    'scene': raw.get('scene', ''),
                    'img_name': img_name,
                })
        
        return expanded

    def _load_from_json(self, json_path: str) -> List[Dict]:
        """从 JSON 文件加载并展开样本"""
        with open(json_path, "r") as f:
            data = json.load(f)
        
        if isinstance(data, dict) and "samples" in data:
            raw_samples = data["samples"]
        elif isinstance(data, list):
            raw_samples = data
        else:
            raise ValueError(f"Unexpected JSON format in {json_path}")
        
        return self._normalize_and_expand_samples(raw_samples)

    def __len__(self):
        # 返回实际样本数（展开后）
        return len(self.samples)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.img_size - h
        padw = self.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def __getitem__(self, idx):
        """
        根据索引获取样本
        """
        sample = self.samples[idx % len(self.samples)]
        
        image_path = sample['image_path']
        gt_mask_path = sample['gt_mask_path']
        instruction = sample['instruction']
        
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 预处理图像用于 CLIP
        image_clip = self.clip_image_processor.preprocess(image, return_tensors="pt")[
            "pixel_values"
        ][0]
        
        # 预处理图像用于 SAM
        image = self.transform.apply_image(image)
        resize = image.shape[:2]
        
        # 读取 GT mask
        label = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            print(f"Warning: GT mask not found: {gt_mask_path}")
            h, w = resize
            label = np.zeros((h, w), dtype=np.uint8)
        else:
            # VIGOR 使用 0 表示目标区域
            label = (label == 0).astype(np.float32)
        
        # 构建问题
        question = f"{DEFAULT_IMAGE_TOKEN}\n{instruction}"
        if "Please output segmentation mask" not in instruction:
            question = question + " Please output segmentation mask."
        
        answer = random.choice(self.answer_list)
        
        # 构建对话
        conversations = []
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        conversations.append(conv.get_prompt())
        
        # 归一化和 padding
        image = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
        
        # 处理 mask
        masks = torch.from_numpy(label).float()
        masks = masks.unsqueeze(0)
        
        return (
            image_path,
            image,
            image_clip,
            conversations,
            masks,
            resize,
            question,
            False,
        )
