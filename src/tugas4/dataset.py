"""Pembaca dataset format YOLO (data.yaml + images/ + labels/) yang dipakai semua skrip."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import Task

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    class_id: int
    box: tuple[float, float, float, float]  # x_center, y_center, width, height (ternormalisasi)


def read_data_yaml(task: Task) -> dict:
    if not task.data_yaml.exists():
        raise FileNotFoundError(
            f"{task.data_yaml} tidak ditemukan. Letakkan dataset di folder dataset/ (lihat README)."
        )
    return yaml.safe_load(task.data_yaml.read_text())


def check_class_names(task: Task) -> None:
    """Pastikan urutan kelas di config sama dengan data.yaml (class_id -> nama)."""
    names = read_data_yaml(task)["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if list(names) != task.class_names:
        raise ValueError(
            f"Urutan kelas config untuk '{task.key}' tidak sama dengan {task.data_yaml}:\n"
            f"  config   : {task.class_names}\n  data.yaml: {names}"
        )


def load_split(task: Task, split: str) -> list[Sample]:
    """split: 'train', 'valid'/'val', atau 'test'. Satu anotasi per citra (baris pertama)."""
    cfg = read_data_yaml(task)
    key = {"valid": "val"}.get(split, split)
    img_dir = task.data_yaml.parent / cfg[key]
    lbl_dir = img_dir.parent / "labels"
    samples: list[Sample] = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        lines = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        cls, xc, yc, w, h = int(lines[0][0]), *map(float, lines[0][1:5])
        if 0 <= cls < len(task.class_names):
            samples.append(Sample(img, cls, (xc, yc, w, h)))
    return samples
