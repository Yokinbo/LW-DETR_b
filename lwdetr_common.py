"""train/valid/test 共用的 LW-DETR 构建、评估和论文报告工具。"""

from __future__ import annotations

import copy
import contextlib
import csv
import io
import json
import os
import time
import warnings
from pathlib import Path

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", message="Importing from timm.models.layers is deprecated")
warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release")

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

import util.misc as utils
from dataset import build_dataset, get_coco_api_from_dataset
from dataset.coco_eval import CocoEvaluator
from experiment_config import MODEL_IMAGE_SIZE, MODEL_TAG, NUM_CLASSES, apply_model_config
from main import get_args_parser
from models import build_model


COCO_METRIC_NAMES = (
    "mAP@0.5:0.95", "AP@0.5", "AP@0.75", "AP_small", "AP_medium", "AP_large",
    "AR@1", "AR@10", "AR@100", "AR_small", "AR_medium", "AR_large",
)


def deformable_attention_backend() -> str:
    from models.ops.functions.ms_deform_attn_func import MSDA
    return "compiled_cuda_extension" if MSDA is not None else "pytorch_fallback"


def make_args(images_dir: Path, annotation: Path, device: str = "cuda"):
    args = get_args_parser().parse_args([])
    apply_model_config(args)
    args.device = device
    args.coco_path = None
    args.val_images_dir = str(images_dir)
    args.val_annotation = str(annotation)
    args.test_images_dir = str(images_dir)
    args.test_annotation = str(annotation)
    args.fp16_eval = False
    args.distributed = False
    return args


def validate_split_paths(images_dir: Path, annotation: Path, expected_split: str) -> None:
    missing = [str(p) for p in (images_dir, annotation) if not p.exists()]
    if missing:
        raise FileNotFoundError("以下路径不存在：\n" + "\n".join(missing))
    if expected_split not in {part.lower() for part in images_dir.parts}:
        raise ValueError(f"影像目录不是明确的 {expected_split} 划分：{images_dir}")
    payload = json.loads(annotation.read_text(encoding="utf-8-sig"))
    if len(payload.get("categories", [])) != NUM_CLASSES:
        raise ValueError(f"JSON 类别数不是 {NUM_CLASSES}: {annotation}")
    ids = sorted(int(category["id"]) for category in payload["categories"])
    if ids != list(range(NUM_CLASSES)):
        raise ValueError(f"类别 ID 必须从 0 连续编号，当前为 {ids}")
    disk_names = {p.name for p in images_dir.iterdir() if p.is_file()}
    json_names = {item["file_name"] for item in payload.get("images", [])}
    if disk_names != json_names:
        raise ValueError(
            f"JSON 与影像目录不一致：JSON独有 {len(json_names-disk_names)}，磁盘独有 {len(disk_names-json_names)}"
        )


def build_eval_components(images_dir: Path, annotation: Path, batch_size: int, workers: int, device: str):
    args = make_args(images_dir, annotation, device)
    model, criterion, postprocessors = build_model(args)
    model.to(torch.device(device))
    criterion.to(torch.device(device))
    dataset = build_dataset("val", args)
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=SequentialSampler(dataset), drop_last=False,
        collate_fn=utils.collate_fn, num_workers=workers,
    )
    return args, model, criterion, postprocessors, dataset, loader


def load_checkpoint_strict(model: torch.nn.Module, checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "权重与当前 MODEL_SIZE/NUM_CLASSES 不完全一致。\n"
            f"missing={incompatible.missing_keys[:10]}\n"
            f"unexpected={incompatible.unexpected_keys[:10]}"
        )
    return checkpoint


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.float32)
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[:, 0] * wh[:, 1]
    area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-12)


def fixed_threshold_metrics(records: list[dict], confidence: float, match_iou: float = 0.50) -> dict:
    tp = fp = fn = 0
    for record in records:
        keep = record["scores"] >= confidence
        boxes = record["boxes"][keep]
        scores = record["scores"][keep]
        order = np.argsort(-scores)
        gt_boxes = record["gt_boxes"]
        matched = np.zeros(len(gt_boxes), dtype=bool)
        for box in boxes[order]:
            ious = _box_iou(box, gt_boxes)
            if len(ious):
                ious[matched] = -1
                index = int(np.argmax(ious))
                if ious[index] >= match_iou:
                    matched[index] = True
                    tp += 1
                    continue
            fp += 1
        fn += int((~matched).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "TPs": tp, "FPs": fp, "FNs": fn}


@torch.inference_mode()
def evaluate_detector(model, postprocessor, loader, dataset, device: torch.device,
                      fixed_confidence: float = 0.50, make_curve: bool = False):
    model.eval()
    evaluator = CocoEvaluator(get_coco_api_from_dataset(dataset), ("bbox",))
    records = []
    for samples, targets in loader:
        samples = samples.to(device)
        outputs = model(samples)
        sizes = torch.stack([target["orig_size"] for target in targets]).to(device)
        results = postprocessor["bbox"](outputs, sizes)
        evaluator.update({target["image_id"].item(): result for target, result in zip(targets, results)})
        for target, result in zip(targets, results):
            image_id = int(target["image_id"].item())
            annotations = dataset.coco.imgToAnns.get(image_id, [])
            gt = []
            for ann in annotations:
                x, y, w, h = ann["bbox"]
                if not ann.get("iscrowd", 0) and w > 0 and h > 0:
                    gt.append([x, y, x + w, y + h])
            records.append({
                "scores": result["scores"].detach().cpu().numpy(),
                "boxes": result["boxes"].detach().cpu().numpy(),
                "gt_boxes": np.asarray(gt, dtype=np.float32).reshape(-1, 4),
            })
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.summarize()
    coco_values = evaluator.coco_eval["bbox"].stats.tolist()
    coco_metrics = dict(zip(COCO_METRIC_NAMES, map(float, coco_values)))
    print(
        f"COCO精度: AP50={coco_metrics['AP@0.5']:.4f} | "
        f"AP75={coco_metrics['AP@0.75']:.4f} | "
        f"mAP50:95={coco_metrics['mAP@0.5:0.95']:.4f}"
    )
    fixed = fixed_threshold_metrics(records, fixed_confidence)
    curve = []
    if make_curve:
        for threshold in np.linspace(0, 1, 101):
            item = fixed_threshold_metrics(records, float(threshold))
            curve.append({"confidence": float(threshold), **item})
    return coco_metrics, fixed, curve, evaluator


def save_confidence_curve(output_dir: Path, curve: list[dict]) -> tuple[float, float]:
    if not curve:
        return 0.50, 0.0
    with (output_dir / "confidence_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=curve[0].keys())
        writer.writeheader()
        writer.writerows(curve)
    best = max(curve, key=lambda item: item["f1"])
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        x = [item["confidence"] for item in curve]
        fig, ax = plt.subplots(figsize=(9, 6))
        for key, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
            ax.plot(x, [item[key] for item in curve], label=label)
        ax.axvline(best["confidence"], color="gray", linestyle="--", label=f"best F1 @ {best['confidence']:.2f}")
        ax.set(xlabel="Confidence", ylabel="Metric", xlim=(0, 1), ylim=(0, 1.02), title="LW-DETR confidence metrics")
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(output_dir / "confidence_precision_recall_f1.png", dpi=200)
        plt.close(fig)
    except Exception as exc:
        print(f"置信度曲线绘制跳过：{exc}")
    return float(best["confidence"]), float(best["f1"])


@torch.inference_mode()
def benchmark_model(model, postprocessor, loader, device: torch.device,
                    confidence: float, warmup: int, iterations: int,
                    allow_pytorch_fallback: bool = False) -> dict:
    backend = deformable_attention_backend()
    if backend != "compiled_cuda_extension" and not allow_pytorch_fallback:
        print("速度测试跳过：当前使用 PyTorch 后备注意力。请先编译官方 CUDA 扩展再做论文 FPS 对比。")
        return {"backend": backend}
    if backend == "pytorch_fallback":
        print(
            "速度测试采用当前可复现的 PyTorch 后备实现；结果可作为同硬件、同PyTorch口径的实测值，"
            "报告中会明确标注后端。"
        )
    samples, targets = next(iter(loader))
    sample = utils.nested_tensor_from_tensor_list([samples.tensors[0].cpu()]).to(device)
    size = targets[0]["orig_size"].reshape(1, 2).to(device)
    def run():
        result = postprocessor["bbox"](model(sample), size)[0]
        return result["scores"] >= confidence
    for _ in range(warmup): run()
    if device.type == "cuda": torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations): run()
    if device.type == "cuda": torch.cuda.synchronize(device)
    latency = (time.perf_counter() - started) * 1000 / iterations
    return {"latency_ms_per_image": latency, "FPS": 1000 / latency, "backend": backend,
            "warmup_iterations": warmup, "test_iterations": iterations}


def calculate_flops(model: torch.nn.Module, device: torch.device) -> float | None:
    try:
        from calflops import calculate_flops as calflops_calculate
        # 与 D-FINE 等对比仓库保持相同口径：calflops、batch=1、固定 512×512。
        profile_model = copy.deepcopy(model).cpu().eval()
        flops, _, _ = calflops_calculate(
            model=profile_model,
            input_shape=(1, 3, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),
            print_results=False,
            print_detailed=False,
            output_as_string=False,
        )
        del profile_model
        return float(flops) / 1e9
    except Exception as exc:
        print(f"FLOPs 统计跳过：{exc}")
        return None


def save_metrics_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def paper_table_text(title: str, paper_model_name: str, coco: dict, fixed: dict,
                     params: int, flops_g: float | None, speed: dict, split: str) -> str:
    flops = "N/A" if flops_g is None else f"{flops_g:.3f}"
    accuracy_header = f"{'Model':<24}{'Input':>8}{'Params(M)':>12}{'AP50':>10}{'AP75':>10}{'mAP50:95':>12}{'P@0.5':>10}{'R@0.5':>10}{'F1@0.5':>10}"
    accuracy_row = f"{paper_model_name:<24}{MODEL_IMAGE_SIZE:>8}{params/1e6:>12.3f}{coco['AP@0.5']:>10.4f}{coco['AP@0.75']:>10.4f}{coco['mAP@0.5:0.95']:>12.4f}{fixed['precision']:>10.4f}{fixed['recall']:>10.4f}{fixed['f1']:>10.4f}"
    efficiency_header = f"{'Model':<24}{'Input':>8}{'Params(M)':>12}{'FLOPs(G)':>12}{'Latency(ms/image)':>20}{'FPS':>12}"
    latency = speed.get("latency_ms_per_image")
    fps = speed.get("FPS")
    latency_text = "N/A" if latency is None else f"{latency:.4f}"
    fps_text = "N/A" if fps is None else f"{fps:.4f}"
    efficiency_row = f"{paper_model_name:<24}{MODEL_IMAGE_SIZE:>8}{params/1e6:>12.3f}{flops:>12}{latency_text:>20}{fps_text:>12}"
    return "\n".join([
        title, "=" * 112, "一、精度对比表", accuracy_header, "-" * len(accuracy_header), accuracy_row,
        "", "二、效率对比表", efficiency_header, "-" * len(efficiency_header), efficiency_row,
        "", "评价口径：", f"1. 全部精度来自独立 {split} 集。",
        "2. P@0.5、R@0.5、F1@0.5：置信度≥0.50，匹配IoU≥0.50。",
        "3. AP50、AP75、mAP50:95：COCO标准检测评价。",
        f"4. FLOPs：batch=1，输入{MODEL_IMAGE_SIZE}×{MODEL_IMAGE_SIZE}。",
        "5. Latency与FPS：batch=1，模型前向+官方检测后处理，不含磁盘读取和DataLoader。",
        f"6. 可变形注意力后端：{speed.get('backend', deformable_attention_backend())}；"
        "若为pytorch_fallback，数值代表当前PyTorch实装速度，不等同于官方编译扩展/TensorRT速度。",
    ]) + "\n"


def print_summary(coco: dict, fixed: dict, params: int, flops_g: float | None, speed: dict) -> None:
    print("\n========== 统一评估结果 ==========")
    for key in ("AP@0.5", "AP@0.75", "mAP@0.5:0.95"):
        print(f"{key:18s}: {coco[key]:.4f}")
    for key in ("precision", "recall", "f1", "TPs", "FPs", "FNs"):
        print(f"{key:18s}: {fixed[key]}")
    print(f"Params(M)         : {params / 1e6:.3f}")
    print(f"FLOPs(G)          : {'N/A' if flops_g is None else f'{flops_g:.3f}'}")
    latency = speed.get("latency_ms_per_image")
    fps = speed.get("FPS")
    print(f"Latency(ms/image) : {'N/A' if latency is None else f'{latency:.4f}'}")
    print(f"FPS               : {'N/A' if fps is None else f'{fps:.4f}'}")
    print(f"Attention backend : {speed.get('backend', deformable_attention_backend())}")
