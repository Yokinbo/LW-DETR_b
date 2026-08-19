"""LW-DETR 独立测试集最终评估；禁止在 test 上选权重或搜索最佳置信度。"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from experiment_config import MODEL_IMAGE_SIZE, MODEL_TAG
from lwdetr_common import (
    benchmark_model, build_eval_components, calculate_flops, evaluate_detector,
    load_checkpoint_strict, paper_table_text, print_summary, save_metrics_json,
    validate_split_paths,
)


# =============================================================================
# 用户测试参数配置区（均可直接填写 Windows 绝对路径）
# =============================================================================
# 只能填写已经根据验证集 AP50 选定的最终权重，禁止根据 test 结果反复更换。
WEIGHTS_PATH = Path(r"E:\YOLO\LW-DETR\output\lwdetr-small_512_150epochs\best_map50.pth")
TEST_IMAGES_DIR = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\test\images")
TEST_ANNOTATION = Path(r"E:\YOLO\LW-DETR\datasets\mydatasets\test\annotations\test.json")
OUTPUT_DIR = Path(r"E:\YOLO\LW-DETR\output\test\lwdetr-small_512_150epochs")
EXIST_OK = False

# PAPER_MODEL_NAME 只控制最终核心指标 TXT 中的显示名，不选择模型或权重。
PAPER_MODEL_NAME = "lwdetr-small-512-150"

DEVICE = "cuda"
TEST_BATCH_SIZE = 4
NUM_WORKERS = 2
FIXED_EVALUATION_CONFIDENCE = 0.50
MATCH_IOU = 0.50
ENABLE_FPS_BENCHMARK = True
# True：测当前PyTorch后备实现；False：无官方CUDA扩展时Latency/FPS输出N/A。
ALLOW_PYTORCH_FALLBACK_FPS = True
FPS_WARMUP_ITERS = 10
FPS_TEST_ITERS = 100
# =============================================================================


def main() -> None:
    validate_split_paths(TEST_IMAGES_DIR, TEST_ANNOTATION, "test")
    if FIXED_EVALUATION_CONFIDENCE != 0.50 or MATCH_IOU != 0.50:
        raise ValueError("论文统一测试口径要求 confidence=0.50、matching IoU=0.50。")
    if not WEIGHTS_PATH.exists(): raise FileNotFoundError(f"测试权重不存在：{WEIGHTS_PATH}")
    if OUTPUT_DIR.exists() and not EXIST_OK: raise FileExistsError(f"输出目录已存在：{OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(DEVICE)
    _, model, _, postprocessor, dataset, loader = build_eval_components(
        TEST_IMAGES_DIR, TEST_ANNOTATION, TEST_BATCH_SIZE, NUM_WORKERS, DEVICE
    )
    checkpoint = load_checkpoint_strict(model, WEIGHTS_PATH)
    started = time.perf_counter()
    coco, fixed, _, evaluator = evaluate_detector(
        model, postprocessor, loader, dataset, device, FIXED_EVALUATION_CONFIDENCE, make_curve=False
    )
    params = sum(p.numel() for p in model.parameters())
    flops_g = calculate_flops(model, device)
    speed = benchmark_model(model, postprocessor, loader, device, FIXED_EVALUATION_CONFIDENCE,
                            FPS_WARMUP_ITERS, FPS_TEST_ITERS,
                            allow_pytorch_fallback=ALLOW_PYTORCH_FALLBACK_FPS) if ENABLE_FPS_BENCHMARK else {}
    payload = {
        "evaluation_split": "test", "test_set_used_for_tuning": False,
        "model": MODEL_TAG, "checkpoint": str(WEIGHTS_PATH), "checkpoint_epoch": checkpoint.get("epoch"),
        "input_size": MODEL_IMAGE_SIZE, "fixed_confidence": FIXED_EVALUATION_CONFIDENCE,
        "matching_iou": MATCH_IOU, "coco_metrics": coco, "fixed_threshold_metrics": fixed,
        "model_parameters": params, "FLOPs_G": flops_g, "speed_metrics": speed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_metrics_json(OUTPUT_DIR / "test_metrics.json", payload)
    torch.save(evaluator.coco_eval["bbox"].eval, OUTPUT_DIR / "test_eval.pth")
    detailed = [
        "LW-DETR 火电厂目标检测独立测试集精度报告", "=" * 58,
        f"模型权重：{WEIGHTS_PATH}", f"测试影像：{TEST_IMAGES_DIR}", f"测试标注：{TEST_ANNOTATION}",
        f"输入尺寸：{MODEL_IMAGE_SIZE}×{MODEL_IMAGE_SIZE}", "",
        "测试集未参与训练、选权重或调参；本脚本不输出推荐最佳置信度。", "",
        f"Precision(P) @0.50 : {fixed['precision']:.4f}", f"Recall(R) @0.50    : {fixed['recall']:.4f}",
        f"F1-score @0.50     : {fixed['f1']:.4f}", f"AP@0.5             : {coco['AP@0.5']:.4f}",
        f"AP@0.75            : {coco['AP@0.75']:.4f}", f"mAP@0.5:0.95       : {coco['mAP@0.5:0.95']:.4f}",
        f"TP/FP/FN           : {fixed['TPs']}/{fixed['FPs']}/{fixed['FNs']}",
    ]
    (OUTPUT_DIR / "测试集精度报告.txt").write_text("\n".join(detailed) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "测试集最终核心指标.txt").write_text(
        paper_table_text("LW-DETR 独立测试集最终核心对比指标", PAPER_MODEL_NAME, coco, fixed,
                         params, flops_g, speed, "test"), encoding="utf-8"
    )
    print_summary(coco, fixed, params, flops_g, speed)
    print(f"\n独立测试结果已保存：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
