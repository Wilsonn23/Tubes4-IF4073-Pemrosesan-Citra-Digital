"""Melatih model metode klasik (hanya train set).

    uv run python scripts/train_classic.py            # kedua tugas
    uv run python scripts/train_classic.py --task rps

Keluaran: models/classic/rps_svm.pkl dan models/classic/cards_clf.pkl
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from tugas4.classic.cards import (
    build_bovw_feature,
    build_card_classifier,
    extract_sift_descriptors,
    extract_warped_card,
)
from tugas4.classic.rps import build_rps_classifier, extract_hand_crop, extract_rps_features, segment_hand
from tugas4.config import TASKS
from tugas4.dataset import check_class_names, load_split
from tugas4.detection import imread_unicode


def iter_train_images(task_key: str):
    """Citra utuh train set (tanpa crop bbox, agar konsisten dengan inferensi) + class_id.

    Dibaca satu per satu agar memori tidak penuh (3640 citra kartu = ~5 GB bila dimuat sekaligus).
    """
    task = TASKS[task_key]
    check_class_names(task)
    for s in load_split(task, "train"):
        img = imread_unicode(str(s.image))
        if img is not None:
            yield img, s.class_id


def train_rps() -> None:
    task = TASKS["rps"]
    feats, y = [], []
    for im, cls in iter_train_images("rps"):
        mask, _ = segment_hand(im)
        crop = extract_hand_crop(im, mask)
        feat, _ = extract_rps_features(crop)
        feats.append(feat)
        y.append(cls)
    y = np.array(y, dtype=np.int64)
    clf = build_rps_classifier()
    clf.fit(np.vstack(feats), y)
    task.classic_model.parent.mkdir(parents=True, exist_ok=True)
    with open(task.classic_model, "wb") as f:
        pickle.dump(clf, f)
    print(f"[rps] {len(y)} citra latih -> {task.classic_model}")


def train_cards() -> None:
    task = TASKS["cards"]
    warped_cards, per_img_descs, all_descs, y = [], [], [], []
    for im, cls in iter_train_images("cards"):
        warped, _, _ = extract_warped_card(im)  # hanya kartu 200x300 yang disimpan
        desc, _ = extract_sift_descriptors(warped)
        warped_cards.append(warped)
        per_img_descs.append(desc)
        y.append(cls)
        if len(desc) > 0:
            all_descs.append(desc)
    y = np.array(y, dtype=np.int64)

    stacked = np.vstack(all_descs)
    if len(stacked) > 50000:
        rng = np.random.default_rng(42)
        stacked = stacked[rng.choice(len(stacked), size=50000, replace=False)]

    kmeans = MiniBatchKMeans(n_clusters=128, random_state=42, batch_size=2048, n_init=3)
    kmeans.fit(stacked)

    feats = [build_bovw_feature(w, d, kmeans) for w, d in zip(warped_cards, per_img_descs)]
    clf = build_card_classifier()
    clf.fit(np.vstack(feats), y)
    task.classic_model.parent.mkdir(parents=True, exist_ok=True)
    with open(task.classic_model, "wb") as f:
        pickle.dump({"kmeans": kmeans, "clf": clf}, f)
    print(f"[cards] {len(y)} citra latih -> {task.classic_model}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS) + ["all"], default="all")
    args = ap.parse_args()
    for key, fn in (("rps", train_rps), ("cards", train_cards)):
        if args.task in (key, "all"):
            t0 = time.perf_counter()
            fn()
            print(f"[{key}] selesai dalam {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
