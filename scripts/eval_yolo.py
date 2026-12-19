"""Pemilihan parameter inferensi di valid set, lalu evaluasi SEKALI di test set.

Tahap 1 (valid): sweep IoU threshold NMS x confidence threshold. Setiap citra
dataset berisi tepat satu objek, sehingga dipakai metrik tingkat citra:
  TP = deteksi dengan kelas benar dan IoU >= 0.5 terhadap ground truth
  FP = deteksi lain yang lolos threshold, FN = ground truth tanpa TP
Pasangan (conf, iou) dengan F1 tertinggi disimpan ke models/yolo/<task>_yolo11s.inference.json
dan dipakai GUI sebagai default.

Tahap 2 (test): mAP Ultralytics (split=test) + metrik tingkat citra memakai
parameter terpilih. Label test hanya dipakai sebagai target evaluasi.

    uv run python scripts/eval_yolo.py --task rps
"""

from __future__ import annotations

import argparse
import json
import time

from ultralytics import YOLO

from tugas4.config import ROOT, RUNS_DIR, TASKS
from tugas4.dataset import Sample, check_class_names, load_split
from tugas4.detection import box_iou

RESULTS_DIR = ROOT / "docs" / "results"

CONF_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
IOU_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
MATCH_IOU = 0.5


def predict_all(model, items: list[Sample], iou: float, imgsz: int = 640):
    """Prediksi seluruh citra dengan conf sangat rendah; filter conf dilakukan belakangan."""
    out = []
    paths = [str(s.image) for s in items]
    for i in range(0, len(paths), 32):
        for r in model.predict(paths[i:i + 32], conf=0.001, iou=iou, imgsz=imgsz,
                               max_det=50, verbose=False):
            b = r.boxes
            out.append((b.xyxyn.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
    return out


def image_metrics(items: list[Sample], preds, conf: float) -> dict:
    tp = fp = fn = 0
    top1 = 0
    for s, (boxes, confs, clss) in zip(items, preds):
        gcls, (xc, yc, w, h) = s.class_id, s.box
        g = (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)
        if len(confs) and clss[0] == gcls:  # deteksi teratas (urutan conf menurun)
            top1 += 1
        keep = confs >= conf
        matched = False
        for bb, cc in zip(boxes[keep], clss[keep]):
            if not matched and cc == gcls and box_iou(bb, g) >= MATCH_IOU:
                tp += 1
                matched = True
            else:
                fp += 1
        fn += 0 if matched else 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "top1_accuracy": top1 / len(items), "n_images": len(items)}


def ultra_val(model, data_yaml, split: str, iou: float, name: str) -> dict:
    m = model.val(data=str(data_yaml), split=split, iou=iou, conf=0.001, imgsz=640, batch=16,
                  plots=True, project=str(RUNS_DIR), name=name, exist_ok=True, verbose=False)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    args = ap.parse_args()
    task = TASKS[args.task]
    check_class_names(task)
    model = YOLO(str(task.yolo_weights))

    # ---------- Tahap 1: tuning di valid ----------
    val_items = load_split(task, "valid")
    sweep = []
    for iou in IOU_GRID:
        preds = predict_all(model, val_items, iou)
        for conf in CONF_GRID:
            m = image_metrics(val_items, preds, conf)
            sweep.append({"iou": iou, "conf": conf, **m})
    # F1 tertinggi. Jika seri: IoU terdekat ke 0.5 (nilai baku NMS), lalu conf di TENGAH
    # rentang conf yang mencapai F1 maksimum -> margin terbesar ke dua sisi (FP vs FN)
    # untuk citra di luar dataset.
    f1_max = max(round(s["f1"], 4) for s in sweep)
    ties = [s for s in sweep if round(s["f1"], 4) == f1_max]
    best_iou = min({s["iou"] for s in ties}, key=lambda v: abs(v - 0.5))
    plateau = sorted((s for s in ties if s["iou"] == best_iou), key=lambda s: s["conf"])
    best = plateau[(len(plateau) - 1) // 2]
    chosen = {"conf": best["conf"], "iou": best["iou"], "max_det": task.max_det, "imgsz": 640}
    task.yolo_inference_json.write_text(json.dumps(chosen, indent=2))
    print(f"[valid] parameter terpilih: {chosen}  F1={best['f1']:.4f}")
    val_map = ultra_val(model, task.data_yaml, "val", chosen["iou"], f"{args.task}_eval_valid")

    # ---------- Tahap 2: evaluasi akhir di test (sekali) ----------
    test_items = load_split(task, "test")
    test_preds = predict_all(model, test_items, chosen["iou"])
    test_img = image_metrics(test_items, test_preds, chosen["conf"])
    test_map = ultra_val(model, task.data_yaml, "test", chosen["iou"], f"{args.task}_eval_test")

    # kecepatan inferensi rata-rata (GPU/CPU yang tersedia), satu citra per panggilan
    sample = [str(s.image) for s in test_items[:50]]
    model.predict(sample[0], verbose=False, **chosen)  # warm-up
    t0 = time.perf_counter()
    for s in sample:
        model.predict(s, verbose=False, **chosen)
    ms = (time.perf_counter() - t0) * 1000 / len(sample)

    report = {
        "task": args.task,
        "weights": task.yolo_weights.relative_to(ROOT).as_posix(),
        "chosen_inference_params": chosen,
        "valid": {"image_level": {k: v for k, v in best.items() if k not in ("iou", "conf")},
                  "ultralytics": val_map},
        "test": {"image_level": test_img, "ultralytics": test_map},
        "avg_inference_ms_per_image": ms,
        "valid_sweep": sweep,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"hasil_yolo_{args.task}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "valid_sweep"}, indent=2))


if __name__ == "__main__":
    main()
