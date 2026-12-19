"""Evaluasi metode klasik pada test set (sekali).

    uv run python scripts/eval_classic.py            # kedua tugas
    uv run python scripts/eval_classic.py --task cards

Keluaran: ringkasan di terminal, docs/results/hasil_klasik_<task>.json,
dan confusion matrix CSV di docs/results/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tugas4.classic import ClassicDetector
from tugas4.config import ROOT, TASKS
from tugas4.dataset import check_class_names, load_split
from tugas4.detection import box_iou, imread_unicode

RESULTS_DIR = ROOT / "docs" / "results"


def evaluate(task_key: str) -> dict:
    task = TASKS[task_key]
    check_class_names(task)
    det = ClassicDetector(task_key)
    names = task.class_names

    y_true, y_pred, times, ious = [], [], [], []
    wrong = []
    for s in load_split(task, "test"):
        img = imread_unicode(str(s.image))
        if img is None:
            continue
        res = det.detect(img)
        top = res.top
        y_true.append(s.class_id)
        y_pred.append(top.class_id)
        times.append(res.elapsed_ms)
        h, w = img.shape[:2]
        xc, yc, bw, bh = s.box
        gt = ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)
        ious.append(box_iou(top.box, gt))
        if top.class_id != s.class_id:
            wrong.append(f"{s.image.name}: pred={top.label} ({top.confidence:.2f}), "
                         f"true={names[s.class_id]}")

    labels = list(range(len(names)))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ious_a = np.array(ious)
    report = {
        "task": task_key,
        "method": "klasik",
        "n_test": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        # lokalisasi kotak dari segmentasi (bukan tujuan utama metode klasik, sebagai pembanding YOLO)
        "mean_box_iou": float(ious_a.mean()),
        "box_iou_ge_0.5": float((ious_a >= 0.5).mean()),
        "correct_and_iou_ge_0.5": float(np.mean([(t == p) and i >= 0.5
                                                 for t, p, i in zip(y_true, y_pred, ious)])),
        "avg_ms_per_image": float(np.mean(times)),
        "wrong_examples": wrong[:20],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(RESULTS_DIR / f"klasik_{task_key}_confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(names), comments="")
    (RESULTS_DIR / f"hasil_klasik_{task_key}.json").write_text(json.dumps(report, indent=2))

    print(f"=== {task.title} (klasik) ===")
    print(f"Jumlah citra test : {len(y_true)}")
    print(f"Akurasi           : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro F1          : {macro_f1:.4f}")
    print(f"Mean IoU kotak    : {report['mean_box_iou']:.3f} "
          f"(IoU>=0.5: {report['box_iou_ge_0.5'] * 100:.1f}%)")
    print(f"Waktu rata-rata   : {report['avg_ms_per_image']:.2f} ms/citra")
    print("Contoh salah:")
    for ex in wrong[:5]:
        print(f"  - {ex}")
    print()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS) + ["all"], default="all")
    args = ap.parse_args()
    for key in TASKS:
        if args.task in (key, "all"):
            evaluate(key)


if __name__ == "__main__":
    main()
