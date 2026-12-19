"""Metode klasik kartu remi: segmentasi kartu + koreksi perspektif -> SIFT BoVW + histogram HSV -> LogReg."""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import CARD_CLASSES  # urutan = data.yaml: 10C, 10D, ..., QS

CARD_CLASSES_52: List[str] = CARD_CLASSES


@dataclass
class CardPredictionResult:
    label: str
    class_id: int
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2 dari kontur kartu (seluruh citra jika gagal)
    elapsed_ms: float
    intermediates: Dict[str, np.ndarray]


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Mengurutkan 4 titik sudut: [top-left, top-right, bottom-right, bottom-left].

    Titik diurutkan searah jarum jam berdasarkan sudut terhadap titik pusat, lalu diputar agar
    dimulai dari titik dengan x+y terkecil. (Heuristik argmin/argmax x+y dan y-x saja bisa memilih
    titik yang sama dua kali untuk kartu yang miring ~45 derajat -> homografi degenerate.)
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    rect = pts[np.argsort(angles)]
    start = int(np.argmin(rect.sum(axis=1)))
    return np.roll(rect, -start, axis=0)


def extract_warped_card(
    bgr_img: np.ndarray, width: int = 200, height: int = 300
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Mendeteksi kontur kartu (segmentasi warna putih kartu + morfologi) dan koreksi perspektif.

    Mengembalikan (kartu hasil warp, visualisasi kontur, 4 titik sudut kartu atau None).
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    # Kartu remi umumnya terang (V tinggi) dan tidak terlalu jenuh (S rendah)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 80, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    card_quad: Optional[np.ndarray] = None
    img_area = float(bgr_img.shape[0] * bgr_img.shape[1])

    for cnt in contours[:10]:
        area = cv2.contourArea(cnt)
        if area < 0.03 * img_area or area > 0.90 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            card_quad = approx.reshape(4, 2).astype("float32")
            break

    if card_quad is None and contours:
        for cnt in contours[:5]:
            area = cv2.contourArea(cnt)
            if 0.03 * img_area <= area <= 0.90 * img_area:
                rect = cv2.minAreaRect(cnt)
                card_quad = cv2.boxPoints(rect).astype("float32")
                break

    vis_contour = bgr_img.copy()
    if card_quad is not None:
        cv2.polylines(vis_contour, [card_quad.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=3)
        dst = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype="float32",
        )
        M = cv2.getPerspectiveTransform(_order_points(card_quad), dst)
        if np.isfinite(M).all() and abs(np.linalg.det(M)) > 1e-12:
            warped = cv2.warpPerspective(bgr_img, M, (width, height))
        else:  # sudut degenerate (titik berimpit) -> anggap kartu tidak ditemukan
            card_quad = None
    if card_quad is None:
        warped = cv2.resize(bgr_img, (width, height), interpolation=cv2.INTER_AREA)

    return warped, vis_contour, card_quad


def quad_bbox(quad: Optional[np.ndarray], shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    """Bounding box sumbu-sejajar dari 4 titik sudut kartu; seluruh citra bila tidak ada."""
    h, w = shape[:2]
    if quad is None:
        return 0, 0, w, h
    x1, y1 = np.floor(quad.min(axis=0)).astype(int)
    x2, y2 = np.ceil(quad.max(axis=0)).astype(int)
    return max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))


def extract_corner_roi(warped_bgr: np.ndarray) -> np.ndarray:
    """Mengambil area pojok kiri atas (tempat rank + suit berada) dan menormalisasi."""
    h, w = warped_bgr.shape[:2]
    corner = warped_bgr[0:int(0.32 * h), 0:int(0.28 * w)]
    gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (56, 96), interpolation=cv2.INTER_AREA)
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def extract_sift_descriptors(warped_bgr: np.ndarray, nfeatures: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """Ekstraksi deskriptor SIFT dan visualisasi keypoint pada kartu."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kps, desc = sift.detectAndCompute(gray, None)
    vis = cv2.drawKeypoints(warped_bgr, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    if desc is None:
        desc = np.zeros((0, 128), dtype=np.float32)
    return desc.astype(np.float32), vis


def build_bovw_feature(warped_bgr: np.ndarray, desc: np.ndarray, kmeans: MiniBatchKMeans) -> np.ndarray:
    """Bangun histogram SIFT BoVW (128) + histogram warna HSV (16)."""
    n_clusters = kmeans.n_clusters
    hist = np.zeros(n_clusters, dtype=np.float32)
    if len(desc) > 0:
        words = kmeans.predict(desc)
        counts = np.bincount(words, minlength=n_clusters).astype(np.float32)
        hist = counts / (np.linalg.norm(counts) + 1e-6)

    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten().astype(np.float32)
    hist_h = hist_h / (np.sum(hist_h) + 1e-6)
    return np.concatenate([hist, hist_h])


def build_card_classifier() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def predict_card_image(bgr_img: np.ndarray, model: dict) -> CardPredictionResult:
    """Inferensi satu citra kartu remi menggunakan SIFT BoVW."""
    t0 = time.perf_counter()

    warped, vis_contour, quad = extract_warped_card(bgr_img)
    desc, sift_vis = extract_sift_descriptors(warped)
    feat = build_bovw_feature(warped, desc, model["kmeans"])

    clf = model["clf"]
    probs = clf.predict_proba(feat.reshape(1, -1))[0]
    best = int(np.argmax(probs))
    class_id = int(clf.classes_[best])  # kolom proba -> class_id data.yaml
    label = CARD_CLASSES_52[class_id]
    confidence = float(probs[best])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return CardPredictionResult(
        label=label,
        class_id=class_id,
        confidence=confidence,
        box=quad_bbox(quad, bgr_img.shape),
        elapsed_ms=elapsed_ms,
        intermediates={
            "contour": vis_contour,
            "warped": warped,
            "sift": sift_vis,
        },
    )