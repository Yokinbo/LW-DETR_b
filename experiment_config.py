"""LW-DETR 论文对比实验的统一模型配置。

只需修改 MODEL_SIZE，即可让 train.py、valid.py 和 test.py 同步切换
small/medium 的网络结构。路径和实验名称仍在三个入口脚本顶部单独填写。
"""

from pathlib import Path

REPO_ROOT = Path(r"E:\YOLO\LW-DETR")

# 可选："small"（14.6M，推荐用于约 20M 参数量的横向对比）或 "medium"（28.2M）。
MODEL_SIZE = "small"
MODEL_IMAGE_SIZE = 512
NUM_CLASSES = 1

# 正式实验统一轮数。LR_DROP_EPOCH 在最后 25 轮前衰减一次学习率。
#LR_DROP_EPOCH 不会自动跟随 EPOCHS，必须一起修改。可以维持“最后20～25轮降低学习率”的规则
#200对应170～175    150对应125    100对应75～80    50对应35～40
EPOCHS = 150
LR_DROP_EPOCH = 125

MODEL_CONFIGS = {
    "small": {
        "tag": "lwdetr-small",
        "encoder": "vit_tiny",
        "vit_encoder_num_layers": 10,
        "lr_vit_layer_decay": 0.8,
        "train_batch_size": 4,
        "pretrained_weights": REPO_ROOT / "weights" / "LWDETR_small_60e_coco.pth",
    },
    "medium": {
        "tag": "lwdetr-medium",
        "encoder": "vit_small",
        "vit_encoder_num_layers": 10,
        "lr_vit_layer_decay": 0.7,
        "train_batch_size": 2,
        "pretrained_weights": REPO_ROOT / "weights" / "LWDETR_medium_60e_coco.pth",
    },
}

if MODEL_SIZE not in MODEL_CONFIGS:
    raise ValueError(f"MODEL_SIZE 必须是 {tuple(MODEL_CONFIGS)}，当前为 {MODEL_SIZE!r}")

SELECTED_MODEL = MODEL_CONFIGS[MODEL_SIZE]
MODEL_TAG = SELECTED_MODEL["tag"]


def apply_model_config(args):
    """把官方 small/medium 配置写入 argparse Namespace。"""
    args.encoder = SELECTED_MODEL["encoder"]
    args.vit_encoder_num_layers = SELECTED_MODEL["vit_encoder_num_layers"]
    args.lr_vit_layer_decay = SELECTED_MODEL["lr_vit_layer_decay"]
    args.window_block_indexes = [0, 1, 3, 6, 7, 9]
    args.out_feature_indexes = [2, 4, 5, 9]
    args.dec_layers = 3
    args.group_detr = 13
    args.two_stage = True
    args.projector_scale = ["P4"]
    args.hidden_dim = 256
    args.sa_nheads = 8
    args.ca_nheads = 16
    args.dec_n_points = 2
    args.bbox_reparam = True
    args.lite_refpoint_refine = True
    args.ia_bce_loss = True
    args.cls_loss_coef = 1
    args.num_select = 300
    args.num_queries = 300
    args.square_resize_div_64 = True
    args.input_size = MODEL_IMAGE_SIZE
    args.num_classes = NUM_CLASSES
    args.dataset_file = "coco"
    return args

