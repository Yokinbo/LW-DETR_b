"""LW-DETR 验证集评估：用于选权重、看消融趋势和确定置信度，不接触 test。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from experiment_config import MODEL_IMAGE_SIZE, MODEL_TAG
from lwdetr_common import (
    benchmark_model, build_eval_components, calculate_flops, evaluate_detector,
    load_checkpoint_strict, paper_table_text, print_summary, save_confidence_curve,
    save_metrics_json, validate_split_paths,
)


# =============================================================================
# 用户验证参数配置区（均可直接填写 Windows 绝对路径）
# =============================================================================
WEIGHTS_PATH = Path(r"E:\YOLO\LW-DETR\output\lwdetr-small_512_150epochs\best_map50.pth")
VAL_IMAGES_DIR = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\val\images")
VAL_ANNOTATION = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\val\annotations\val.json")
OUTPUT_DIR = Path(r"E:\YOLO\LW-DETR\output\validation\lwdetr-small_512_150epochs")
EXIST_OK = False

# PAPER_MODEL_NAME 只控制论文指标 TXT 中的显示名，不选择模型结构或权重。
PAPER_MODEL_NAME = "lwdetr-small-512-150"

DEVICE = "cuda"
VAL_BATCH_SIZE = 4
NUM_WORKERS = 2
FIXED_EVALUATION_CONFIDENCE = 0.50
MATCH_IOU = 0.50
ENABLE_FPS_BENCHMARK = True
# True：允许统计当前PyTorch后备实现的真实速度，并在报告中注明backend；False：无CUDA扩展时输出N/A。
ALLOW_PYTORCH_FALLBACK_FPS = True
FPS_WARMUP_ITERS = 10
FPS_TEST_ITERS = 100
# =============================================================================


def main() -> None:
    validate_split_paths(VAL_IMAGES_DIR, VAL_ANNOTATION, "val")
    if not WEIGHTS_PATH.exists(): raise FileNotFoundError(f"验证权重不存在：{WEIGHTS_PATH}")
    if OUTPUT_DIR.exists() and not EXIST_OK: raise FileExistsError(f"输出目录已存在：{OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(DEVICE)
    _, model, _, postprocessor, dataset, loader = build_eval_components(
        VAL_IMAGES_DIR, VAL_ANNOTATION, VAL_BATCH_SIZE, NUM_WORKERS, DEVICE
    )
    checkpoint = load_checkpoint_strict(model, WEIGHTS_PATH)
    started = time.perf_counter()
    coco, fixed, curve, evaluator = evaluate_detector(
        model, postprocessor, loader, dataset, device, FIXED_EVALUATION_CONFIDENCE, make_curve=True
    )
    best_confidence, best_f1 = save_confidence_curve(OUTPUT_DIR, curve)
    params = sum(p.numel() for p in model.parameters())
    flops_g = calculate_flops(model, device)
    speed = benchmark_model(model, postprocessor, loader, device, FIXED_EVALUATION_CONFIDENCE,
                            FPS_WARMUP_ITERS, FPS_TEST_ITERS,
                            allow_pytorch_fallback=ALLOW_PYTORCH_FALLBACK_FPS) if ENABLE_FPS_BENCHMARK else {}
    payload = {
        "evaluation_split": "val", "model": MODEL_TAG, "checkpoint": str(WEIGHTS_PATH),
        "input_size": MODEL_IMAGE_SIZE, "checkpoint_epoch": checkpoint.get("epoch"),
        "coco_metrics": coco, "fixed_threshold_metrics": fixed,
        "recommended_confidence": best_confidence, "recommended_confidence_f1": best_f1,
        "model_parameters": params, "FLOPs_G": flops_g, "speed_metrics": speed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_metrics_json(OUTPUT_DIR / "metrics.json", payload)
    torch.save(evaluator.coco_eval["bbox"].eval, OUTPUT_DIR / "eval.pth")
    report = [
        "LW-DETR 火电厂目标检测验证集精度报告", "=" * 56,
        f"模型权重：{WEIGHTS_PATH}", f"验证影像：{VAL_IMAGES_DIR}", f"验证标注：{VAL_ANNOTATION}",
        f"输入尺寸：{MODEL_IMAGE_SIZE}×{MODEL_IMAGE_SIZE}", "",
        f"Precision(P) @0.50 : {fixed['precision']:.4f}", f"Recall(R) @0.50    : {fixed['recall']:.4f}",
        f"F1-score @0.50     : {fixed['f1']:.4f}", f"AP@0.5             : {coco['AP@0.5']:.4f}",
        f"AP@0.75            : {coco['AP@0.75']:.4f}", f"mAP@0.5:0.95       : {coco['mAP@0.5:0.95']:.4f}",
        f"推荐最佳置信度     : {best_confidence:.2f}", f"该置信度下F1       : {best_f1:.4f}", "",
        "说明：推荐置信度仅来自验证集，可供部署参考；论文统一 P/R/F1 仍固定使用 0.50。",
    ]
    (OUTPUT_DIR / "验证集精度报告.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "论文指标.txt").write_text(
        paper_table_text("LW-DETR 论文对比实验指标（验证集）", PAPER_MODEL_NAME, coco, fixed,
                         params, flops_g, speed, "val"), encoding="utf-8"
    )
    print_summary(coco, fixed, params, flops_g, speed)
    print(f"\n验证结果已保存：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
