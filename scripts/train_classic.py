# scripts/train_classical.py
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classic_rps import RPS_CLASSES, build_rps_classifier, extract_hand_crop, extract_rps_features, segment_hand
from src.classic_cards import (
    CARD_CLASSES_52,
    build_bovw_feature,
    build_card_classifier,
    extract_sift_descriptors,
    extract_warped_card,
)


def load_yolo_split(split_dir: Path, class_names: list[str], use_bbox_crop: bool = False):
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    X, y = [], []

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            continue

        cls_id = int(lines[0].split()[0])
        if cls_id < 0 or cls_id >= len(class_names):
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        if use_bbox_crop:
            _, xc, yc, w, h = map(float, lines[0].split()[:5])
            ih, iw = img.shape[:2]
            x1 = max(0, int((xc - w / 2) * iw))
            x2 = min(iw, int((xc + w / 2) * iw))
            y1 = max(0, int((yc - h / 2) * ih))
            y2 = min(ih, int((yc + h / 2) * ih))
            if x2 > x1 and y2 > y1:
                img = img[y1:y2, x1:x2]

        X.append(img)
        y.append(cls_id)

    return X, np.array(y, dtype=np.int64)


def main(dataset_root: str = "dataset", artifacts_dir: str = "artifacts"):
    root = Path(dataset_root)
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train RPS (hanya train set, tanpa bbox crop agar konsisten dengan inferensi)
    rps_imgs, rps_y = load_yolo_split(root / "rock-paper-scissors" / "train", RPS_CLASSES, use_bbox_crop=False)
    rps_feats = []
    for im in rps_imgs:
        mask, _ = segment_hand(im)
        crop = extract_hand_crop(im, mask)
        feat, _ = extract_rps_features(crop)
        rps_feats.append(feat)
    rps_clf = build_rps_classifier()
    rps_clf.fit(np.vstack(rps_feats), rps_y)
    with open(out_dir / "rps_svm.pkl", "wb") as f:
        pickle.dump(rps_clf, f)

    # 2. Train Cards 52 kelas dengan SIFT + Bag of Visual Words (hanya train set)
    card_imgs, card_y = load_yolo_split(root / "playing-cards" / "train", CARD_CLASSES_52, use_bbox_crop=False)
    warped_cards = []
    all_descs = []
    per_img_descs = []
    for im in card_imgs:
        warped, _ = extract_warped_card(im)
        desc, _ = extract_sift_descriptors(warped)
        warped_cards.append(warped)
        per_img_descs.append(desc)
        if len(desc) > 0:
            all_descs.append(desc)

    stacked_descs = np.vstack(all_descs)
    if len(stacked_descs) > 50000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(stacked_descs), size=50000, replace=False)
        stacked_descs = stacked_descs[idx]

    kmeans = MiniBatchKMeans(n_clusters=128, random_state=42, batch_size=2048, n_init=3)
    kmeans.fit(stacked_descs)

    card_feats = [
        build_bovw_feature(w, d, kmeans) for w, d in zip(warped_cards, per_img_descs)
    ]
    card_clf = build_card_classifier()
    card_clf.fit(np.vstack(card_feats), card_y)
    with open(out_dir / "cards_clf.pkl", "wb") as f:
        pickle.dump({"kmeans": kmeans, "clf": card_clf}, f)

    print("Selesai melatih model klasik pada train set.")


if __name__ == "__main__":
    main()