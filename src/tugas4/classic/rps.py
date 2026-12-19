"""Metode klasik batu-gunting-kertas: segmentasi kulit (YCbCr+HSV) -> HOG+LBP -> SVM."""

from dataclasses import dataclass
import time
from typing import Dict, Tuple

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import RPS_CLASSES  # urutan = data.yaml: paper, rock, scissors


@dataclass
class RPSPredictionResult:
    label: str
    class_id: int
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2 dari mask tangan (seluruh citra jika kosong)
    elapsed_ms: float
    intermediates: Dict[str, np.ndarray]


def segment_hand(bgr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Memisahkan area tangan dari latar belakang menggunakan YCbCr + HSV + morfologi."""
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    # Ambang batas warna kulit umum pada YCbCr dan HSV
    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    mask_hsv = cv2.inRange(hsv, np.array([0, 25, 40]), np.array([25, 255, 255]))

    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    if cv2.countNonZero(mask) < 500:
        mask = mask_ycrcb

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Ambil komponen terhubung terbesar sebagai kandidat tangan
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    hand_mask = np.zeros_like(mask)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        if stats[best_idx, cv2.CC_STAT_AREA] > 300:
            hand_mask[labels == best_idx] = 255

    segmented = cv2.bitwise_and(bgr_img, bgr_img, mask=hand_mask)
    return hand_mask, segmented


def mask_bbox(mask: np.ndarray, pad: int = 10) -> Tuple[int, int, int, int]:
    """Bounding box area putih pada mask (+padding); seluruh citra bila mask kosong."""
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, w, h
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad))


def extract_hand_crop(bgr_img: np.ndarray, hand_mask: np.ndarray, out_size: int = 128) -> np.ndarray:
    """Memotong area tangan (atau fallback ke tengah citra jika mask kosong) lalu resize."""
    if cv2.countNonZero(hand_mask) > 0:
        x1, y1, x2, y2 = mask_bbox(hand_mask)
        masked = cv2.bitwise_and(bgr_img, bgr_img, mask=hand_mask)
        crop = masked[y1:y2, x1:x2]
    else:
        crop = bgr_img

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_crop = cv2.equalizeHist(gray_crop)
    return cv2.resize(gray_crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def extract_rps_features(gray_128: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mengekstraksi fitur HOG + LBP dan mengembalikan visualisasi HOG."""
    hog_feat, hog_vis = hog(
        gray_128,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )

    lbp = local_binary_pattern(gray_128, P=8, R=1, method="uniform")
    n_bins = 10  # P + 2 untuk uniform LBP dengan P=8
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)

    feat = np.concatenate([hog_feat.astype(np.float32), lbp_hist.astype(np.float32)])
    hog_vis_u8 = np.clip(hog_vis * 255.0, 0, 255).astype(np.uint8)
    return feat, hog_vis_u8


def build_rps_classifier() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", CalibratedClassifierCV(
            SVC(C=10.0, gamma="scale", kernel="rbf", random_state=42),
            ensemble=False,
        )),
    ])


def predict_rps_image(bgr_img: np.ndarray, model: Pipeline) -> RPSPredictionResult:
    """Inferensi satu citra tanpa memakai metadata/label eksternal."""
    t0 = time.perf_counter()

    hand_mask, segmented = segment_hand(bgr_img)
    crop_gray = extract_hand_crop(bgr_img, hand_mask, out_size=128)
    feat, hog_vis = extract_rps_features(crop_gray)

    probs = model.predict_proba(feat.reshape(1, -1))[0]
    best = int(np.argmax(probs))
    class_id = int(model.classes_[best])  # kolom proba -> class_id data.yaml
    label = RPS_CLASSES[class_id]
    confidence = float(probs[best])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Buat visualisasi ringkas pemrosesan antara untuk GUI/laporan
    mask_vis = cv2.cvtColor(hand_mask, cv2.COLOR_GRAY2BGR)
    hog_vis_bgr = cv2.applyColorMap(hog_vis, cv2.COLORMAP_INFERNO)

    return RPSPredictionResult(
        label=label,
        class_id=class_id,
        confidence=confidence,
        box=mask_bbox(hand_mask),
        elapsed_ms=elapsed_ms,
        intermediates={
            "mask": mask_vis,
            "segmented": segmented,
            "hog": hog_vis_bgr,
        },
    )