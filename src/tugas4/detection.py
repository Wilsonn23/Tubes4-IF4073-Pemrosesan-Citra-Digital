"""Struktur hasil deteksi bersama untuk metode klasik dan YOLO, plus utilitas gambar."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 (piksel citra asli)
    class_id: int = -1


@dataclass
class DetectionResult:
    """Keluaran seragam metode klasik dan YOLO untuk GUI dan skrip evaluasi."""

    detections: list[Detection]
    elapsed_ms: float
    # citra pemrosesan antara (BGR), mis. mask/segmentasi/HOG/SIFT pada metode klasik
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def top(self) -> Detection | None:
        return self.detections[0] if self.detections else None


def box_iou(a, b) -> float:
    """IoU dua kotak (x1, y1, x2, y2); satuan bebas asalkan sama."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _color_for(class_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(class_id * 7919 + 17)
    c = rng.integers(60, 255, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Gambar bounding box + label kelas + confidence di atas salinan citra."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 640.0
    thick = max(3, int(round(3 * scale)))
    font_scale = max(0.6, 0.8 * scale)
    for d in detections:
        x1, y1, x2, y2 = d.box
        color = _color_for(d.class_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{d.label} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = y1 - 4 if y1 - th - base - 4 > 0 else y1 + th + base + 4
        cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 4, ty + base // 2), color, -1)
        cv2.putText(out, text, (x1 + 2, ty - base // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thick, cv2.LINE_AA)
    return out


def imread_unicode(path: str) -> np.ndarray | None:
    """cv2.imread tidak mendukung path non-ASCII di Windows; pakai imdecode."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
