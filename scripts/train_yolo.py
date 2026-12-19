"""Fine-tuning YOLO11s (pretrained COCO) pada dataset tugas.

- Bobot hanya diperbarui dengan train set (train/images).
- Validation set (valid/images) hanya dipakai Ultralytics untuk menghitung
  fitness tiap epoch -> pemilihan checkpoint best.pt dan early stopping.
- Test set tidak disentuh di sini (lihat eval_yolo.py).

Contoh:
    uv run python scripts/train_yolo.py --task rps
    uv run python scripts/train_yolo.py --task cards
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from tugas4.config import RUNS_DIR, SEED, TASKS, YOLO_BASE_MODEL
from tugas4.dataset import check_class_names

# Hiperparameter bersama untuk transfer learning.
COMMON = dict(
    imgsz=640,
    batch=16,
    optimizer="AdamW",
    lr0=0.001,          # LR kecil: bobot pretrained hanya disesuaikan
    lrf=0.01,           # LR akhir = lr0 * lrf (cosine)
    cos_lr=True,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    seed=SEED,
    deterministic=True,
    workers=4,
    cache="ram",
    plots=True,
    val=True,           # valid set dievaluasi tiap epoch untuk memilih best.pt
    amp=True,
    # augmentasi (hanya diterapkan pada train set)
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    translate=0.1,
    scale=0.5,
    mosaic=1.0,
    close_mosaic=10,
)

# Parameter spesifik tiap tugas.
PER_TASK = {
    "rps": dict(
        epochs=100,
        patience=25,
        degrees=10.0,
        fliplr=0.5,     # gestur tangan kiri/kanan tetap kelas yang sama
    ),
    "cards": dict(
        epochs=40,      # 3640 citra/epoch; konvergen cepat pada data sintetis
        patience=10,
        degrees=10.0,
        fliplr=0.0,     # flip mencerminkan angka/huruf indeks kartu -> dimatikan
        cache=False,    # 3640 citra 700x700 terlalu besar untuk cache RAM laptop
    ),
}


def train(task_key: str, epochs: int | None, batch: int | None, model_name: str) -> Path:
    task = TASKS[task_key]
    check_class_names(task)
    params = {**COMMON, **PER_TASK[task_key]}
    if epochs is not None:
        params["epochs"] = epochs
    if batch is not None:
        params["batch"] = batch

    run_name = f"{task_key}_{Path(model_name).stem}"
    model = YOLO(model_name)  # bobot pretrained COCO, head disesuaikan ke nc dataset
    model.train(
        data=str(task.data_yaml),
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        **params,
    )

    run_dir = RUNS_DIR / run_name
    best = run_dir / "weights" / "best.pt"
    task.yolo_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, task.yolo_weights)
    (run_dir / "train_params.json").write_text(
        json.dumps({"model": Path(model_name).name, "data": task.data_yaml.as_posix(), **params},
                   indent=2)
    )
    print(f"[OK] best.pt (dipilih berdasarkan fitness valid) disalin ke {task.yolo_weights}")
    return task.yolo_weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS) + ["all"], default="all")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--model", default=str(YOLO_BASE_MODEL))
    args = ap.parse_args()

    keys = list(TASKS) if args.task == "all" else [args.task]
    for k in keys:
        train(k, args.epochs, args.batch, args.model)


if __name__ == "__main__":
    main()
