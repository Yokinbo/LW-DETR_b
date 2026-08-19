"""LW-DETR 火电厂目标检测训练入口：直接修改本文件顶部配置后运行 python train.py。"""

from __future__ import annotations

import json
from pathlib import Path

from experiment_config import (
    EPOCHS, LR_DROP_EPOCH, MODEL_IMAGE_SIZE, MODEL_SIZE, MODEL_TAG,
    NUM_CLASSES, SELECTED_MODEL, apply_model_config,
)
from lwdetr_common import deformable_attention_backend, validate_split_paths
from main import get_args_parser, main as official_main


# =============================================================================
# 用户训练参数配置区（路径均使用 Windows 绝对路径）
# =============================================================================
TRAIN_IMAGES_DIR = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\train\images")
TRAIN_ANNOTATION = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\train\annotations\train.json")
VAL_IMAGES_DIR = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\val\images")
VAL_ANNOTATION = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\val\annotations\val.json")

# COCO 完整检测预训练权重；迁移到单类时自动跳过尺寸不同的分类头。
PRETRAINED_WEIGHTS = Path(SELECTED_MODEL["pretrained_weights"])

PROJECT = Path(r"E:\YOLO\LW-DETR\output")
# RUN_NAME 只决定 PROJECT 下的训练结果子目录名，不参与模型结构或精度计算。
RUN_NAME = "s512_150epochs"
OUTPUT_DIR = PROJECT / RUN_NAME
EXIST_OK = False

DEVICE = "cuda"
SEED = 2026
NUM_WORKERS = 2
TRAIN_BATCH_SIZE = int(SELECTED_MODEL["train_batch_size"])

# 官方 LW-DETR 微调核心参数；150轮时第125轮衰减一次学习率。
BASE_LR = 1e-4
ENCODER_LR = 1.5e-4
WEIGHT_DECAY = 1e-4
CLIP_MAX_NORM = 0.1
USE_EMA = True
EMA_DECAY = 0.9997
CHECKPOINT_INTERVAL = 10
# 每隔多少个 batch 在终端打印一行；只影响显示，不影响训练和日志文件。
PRINT_FREQ = 20
# =============================================================================


def build_train_args():
    args = get_args_parser().parse_args([])
    apply_model_config(args)
    args.train_images_dir = str(TRAIN_IMAGES_DIR)
    args.train_annotation = str(TRAIN_ANNOTATION)
    args.val_images_dir = str(VAL_IMAGES_DIR)
    args.val_annotation = str(VAL_ANNOTATION)
    args.coco_path = None
    args.pretrained_encoder = None
    args.pretrain_weights = str(PRETRAINED_WEIGHTS)
    args.pretrain_exclude_keys = None
    args.pretrain_keys_modify_to_load = None
    args.output_dir = str(OUTPUT_DIR)
    args.device = DEVICE
    args.seed = SEED
    args.num_workers = NUM_WORKERS
    args.batch_size = TRAIN_BATCH_SIZE
    args.epochs = EPOCHS
    args.lr_drop = LR_DROP_EPOCH
    args.lr = BASE_LR
    args.lr_encoder = ENCODER_LR
    args.weight_decay = WEIGHT_DECAY
    args.clip_max_norm = CLIP_MAX_NORM
    args.lr_component_decay = 0.7
    args.use_ema = USE_EMA
    args.ema_decay = EMA_DECAY
    args.checkpoint_interval = CHECKPOINT_INTERVAL
    args.print_freq = PRINT_FREQ
    args.skip_benchmark = True
    args.sync_bn = False
    args.resume = ""
    args.eval = False
    return args


def plot_training_curves(log_path: Path, output_path: Path) -> None:
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        epochs = [row["epoch"] + 1 for row in rows]
        ap_key = "ema_test_coco_eval_bbox" if "ema_test_coco_eval_bbox" in rows[-1] else "test_coco_eval_bbox"
        ap50 = [row.get(ap_key, [0, 0])[1] for row in rows]
        map5095 = [row.get(ap_key, [0])[0] for row in rows]
        losses = [row.get("train_loss", float("nan")) for row in rows]
        lr = [row.get("train_lr", float("nan")) for row in rows]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, values, title, color in zip(
            axes.flat, (losses, ap50, map5095, lr),
            ("Training loss", "Validation AP@0.5", "Validation mAP@0.5:0.95", "Learning rate"),
            ("tab:blue", "tab:green", "tab:red", "tab:purple"),
        ):
            ax.plot(epochs, values, color=color); ax.set_title(title); ax.set_xlabel("Epoch"); ax.grid(alpha=.25)
        fig.suptitle(f"{MODEL_TAG} Training Convergence Curves")
        fig.tight_layout(); fig.savefig(output_path, dpi=200); plt.close(fig)
    except Exception as exc:
        print(f"训练曲线绘制跳过：{exc}")


def main() -> None:
    validate_split_paths(TRAIN_IMAGES_DIR, TRAIN_ANNOTATION, "train")
    validate_split_paths(VAL_IMAGES_DIR, VAL_ANNOTATION, "val")
    if not PRETRAINED_WEIGHTS.exists():
        raise FileNotFoundError(f"预训练权重不存在：{PRETRAINED_WEIGHTS}")
    if OUTPUT_DIR.exists():
        if not EXIST_OK:
            raise FileExistsError(f"输出目录已存在：{OUTPUT_DIR}\n请修改 RUN_NAME，或确认后将 EXIST_OK=True。")
        print(f"警告：EXIST_OK=True，将复用现有目录但不会自动删除其中任何文件：{OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n========== LW-DETR 火电厂目标检测训练 ==========")
    print(f"模型：{MODEL_TAG} ({MODEL_SIZE}) | 输入：{MODEL_IMAGE_SIZE}×{MODEL_IMAGE_SIZE} | 类别：{NUM_CLASSES}")
    print(f"训练/验证：{len(list(TRAIN_IMAGES_DIR.iterdir()))}/{len(list(VAL_IMAGES_DIR.iterdir()))} 张")
    print(f"轮数：{EPOCHS} | LR衰减轮：{LR_DROP_EPOCH} | batch：{TRAIN_BATCH_SIZE} | device：{DEVICE}")
    print(f"预训练权重：{PRETRAINED_WEIGHTS}\n输出目录：{OUTPUT_DIR}\n")
    backend = deformable_attention_backend()
    print(f"可变形注意力后端：{backend}")
    if backend != "compiled_cuda_extension":
        print("警告：当前使用可训练的 PyTorch 后备实现，速度较慢；正式效率实验前应编译官方 CUDA 扩展。")
    official_main(build_train_args())
    log_path = OUTPUT_DIR / "log.txt"
    if log_path.exists():
        plot_training_curves(log_path, OUTPUT_DIR / "training_convergence_curves.png")
    print(f"\n训练完成。论文基线优先使用：{OUTPUT_DIR / 'best_map50.pth'}")


if __name__ == "__main__":
    main()
