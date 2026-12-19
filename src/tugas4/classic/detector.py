"""Pembungkus metode klasik (bagian B dan C) dengan keluaran seragam seperti YOLO."""

from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np

from ..config import TASKS
from ..detection import Detection, DetectionResult
from .cards import predict_card_image
from .rps import predict_rps_image

_PREDICT = {"rps": predict_rps_image, "cards": predict_card_image}


@lru_cache(maxsize=4)
def _load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


class ClassicDetector:
    def __init__(self, task_key: str):
        self.task = TASKS[task_key]
        if not self.task.classic_model.exists():
            raise FileNotFoundError(
                f"Model {self.task.classic_model.name} belum ada. Jalankan:\n"
                f"uv run python scripts/train_classic.py --task {task_key}"
            )
        self.model = _load_model(str(self.task.classic_model))
        self._predict = _PREDICT[task_key]

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        """Satu prediksi per citra: kotak dari segmentasi (tangan/kartu) + label + confidence."""
        res = self._predict(image_bgr, self.model)
        det = Detection(label=res.label, confidence=res.confidence, box=res.box,
                        class_id=res.class_id)
        return DetectionResult([det], res.elapsed_ms, dict(res.intermediates))
