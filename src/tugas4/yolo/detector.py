"""Inferensi YOLO hasil fine-tuning (bounding box + label + confidence)."""

from __future__ import annotations

import json
import threading
import time
from functools import lru_cache

import numpy as np

from ..config import TASKS, Task
from ..detection import Detection, DetectionResult

# Predictor Ultralytics tidak thread-safe; GUI menjalankan inferensi di thread pool.
_LOCK = threading.Lock()


def inference_params(task: Task) -> dict:
    """Parameter inferensi: default config, ditimpa hasil tuning di valid set (jika ada)."""
    params = {"conf": task.conf, "iou": task.iou, "max_det": task.max_det, "imgsz": 640}
    if task.yolo_inference_json.exists():
        params.update(json.loads(task.yolo_inference_json.read_text()))
    return params


@lru_cache(maxsize=4)
def _load_model(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


class YoloDetector:
    def __init__(self, task_key: str):
        self.task = TASKS[task_key]
        if not self.task.yolo_weights.exists():
            raise FileNotFoundError(
                f"Bobot {self.task.yolo_weights.name} belum ada. Jalankan:\n"
                f"uv run python scripts/train_yolo.py --task {task_key}"
            )
        with _LOCK:
            self.model = _load_model(str(self.task.yolo_weights))
        self.defaults = inference_params(self.task)

    def detect(self, image_bgr: np.ndarray, conf: float | None = None, iou: float | None = None,
               max_det: int | None = None) -> DetectionResult:
        p = dict(self.defaults)
        for k, v in (("conf", conf), ("iou", iou), ("max_det", max_det)):
            if v is not None:
                p[k] = v
        t0 = time.perf_counter()
        with _LOCK:
            res = self.model.predict(image_bgr, verbose=False, **p)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        dets: list[Detection] = []
        if res.boxes is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, confs, clss):
                dets.append(Detection(label=self.model.names[int(k)], confidence=float(c),
                                      box=tuple(int(round(v)) for v in b), class_id=int(k)))
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return DetectionResult(dets, elapsed_ms)
