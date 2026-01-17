"""
GLOVER++ 使用 VIGOR-100K 数据集进行 LoRA 微调的训练脚本

基于 train_glover_plus.py 改编，集成 VIGOR 数据集加载
"""
import argparse
import os
import shutil
import sys
import time
from functools import partial

import deepspeed
import numpy as np
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter

# 导入 SwanLab（参考 VIGOR 项目的 finetune_llmseg_vigor_simple.py）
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
from vigor_dataset import VIGORDataset


def parse_args(args):
    parser = argparse.ArgumentParser(description="GLOVER++ VIGOR LoRA Finetuning")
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
                        help="数据集划分 (train/test/unseen)")
    parser.add_argument("--vigor_max_samples", default=None, type=int,
                        help="最大样本数限制 (None 表示使用全部)")
    parser.add_argument("--vigor_use_hard", action="store_true", default=True,
                        help="是否使用 Hard 数据")
    
    parser.add_argument("--dataset", default="vigor", type=str)
    parser.add_argument("--sample_rates", default="1", type=str)
    parser.add_argument(
        "--sam_vit_path",
        default="/path/to/sam_vit_h_4b8939.pth",
        type=str,
    )
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="glover++_vigor", type=str)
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
    # 调试模式参数
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="开启调试模式，打印数据集统计信息和示例样本"
    )
    return parser.parse_args(args)


def main(args):
    args = parse_args(args)
    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    
    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
        
        # 初始化 SwanLab
        if SWANLAB_AVAILABLE and swanlab is not None:
            try:
                # 设置环境变量
                os.environ['SWANLAB_API_KEY'] = "BBd5HKuM6sIhTwyWmgZ6Z"
                # 初始化 SwanLab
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
                    }
                )
                print("SwanLab initialized successfully!")
            except Exception as e:
                print(f"Warning: swanlab init failed: {e}, continuing without SwanLab")
        elif not SWANLAB_AVAILABLE:
            print("Warning: swanlab not installed, skipping SwanLab logging")
    else:
        writer = None

    # Create tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token  # <unk>
    num_added_tokens = tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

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
    print(f"Loading VIGOR dataset from {args.vigor_data_dir}...")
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
        debug=args.debug,  # 传递调试模式标志
    )
    print(f"Training with {len(train_dataset)} samples from VIGOR dataset.")

    # DeepSpeed config
    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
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
        "gradient_clipping": 1.0,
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

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters() if not args.use_diff_lr else param_groups,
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

    # Resume checkpoint
    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume:
        load_path, client_state = model_engine.load_checkpoint(args.resume)
        with open(os.path.join(args.resume, "latest"), "r") as f:
            ckpt_dir = f.readlines()[0].strip()
        args.start_epoch = (
            int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
        )
        print(
            "Resume training from {}, start from epoch {}".format(
                args.resume, args.start_epoch
            )
        )

    train_iter = iter(train_loader)
    best_score, cur_ciou = 0.0, 0.0
    
    # 获取 swanlab logger（仅在 local_rank == 0 时使用）
    swanlab_logger = swanlab if (args.local_rank == 0 and SWANLAB_AVAILABLE and swanlab is not None) else None

    for epoch in range(args.start_epoch, args.epochs):
        # Train for one epoch
        train_iter = train(
            train_loader,
            model_engine,
            epoch,
            scheduler,
            writer,
            train_iter,
            args,
            swanlab_logger=swanlab_logger,
        )

        save_dir = os.path.join(args.log_dir, "ckpt_model")
        if args.local_rank == 0:
            torch.save(
                {"epoch": epoch},
                os.path.join(
                    args.log_dir,
                    "meta_log_giou{:.3f}_ciou{:.3f}.pth".format(best_score, cur_ciou),
                ),
            )
            if os.path.exists(save_dir):
                shutil.rmtree(save_dir)
        torch.distributed.barrier()
        model_engine.save_checkpoint(save_dir)


def train(
    train_loader,
    model,
    epoch,
    scheduler,
    writer,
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
                writer.add_scalar(
                    "train/loss", losses.avg, global_step + epoch * args.steps_per_epoch
                )
                writer.add_scalar(
                    "train/ce_loss",
                    ce_losses.avg,
                    global_step + epoch * args.steps_per_epoch,
                )
                writer.add_scalar(
                    "train/mask_loss",
                    mask_losses.avg,
                    global_step + epoch * args.steps_per_epoch,
                )
                writer.add_scalar(
                    "train/kl_loss",
                    kl_losses.avg,
                    global_step + epoch * args.steps_per_epoch,
                )
                writer.add_scalar(
                    "metrics/total_secs_per_batch",
                    batch_time.avg,
                    global_step + epoch * args.steps_per_epoch,
                )
                writer.add_scalar(
                    "metrics/data_secs_per_batch",
                    data_time.avg,
                    global_step + epoch * args.steps_per_epoch,
                )
                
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
                writer.add_scalar(
                    "train/lr", curr_lr[0], global_step + epoch * args.steps_per_epoch
                )
                # 记录学习率到 SwanLab
                if swanlab_logger is not None:
                    try:
                        swanlab_logger.log({"train/lr": curr_lr[0]})
                    except Exception as e:
                        print(f"Warning: swanlab log lr failed: {e}")

    return train_iter


if __name__ == "__main__":
    main(sys.argv[1:])
