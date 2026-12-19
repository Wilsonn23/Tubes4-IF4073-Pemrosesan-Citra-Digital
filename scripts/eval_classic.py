from pathlib import Path
import pickle
import sys
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classic_cards import CARD_CLASSES_52, predict_card_image
from src.classic_rps import RPS_CLASSES, predict_rps_image


def load_test_samples(split_dir: Path, class_names: List[str]) -> List[Tuple[Path, int]]:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    samples: List[Tuple[Path, int]] = []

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
        if 0 <= cls_id < len(class_names):
            samples.append((img_path, cls_id))
    return samples


def evaluate_task(
    name: str,
    split_dir: Path,
    class_names: List[str],
    model_path: Path,
    predict_fn,
    cm_out_path: Path,
) -> None:
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    samples = load_test_samples(split_dir, class_names)
    y_true: List[int] = []
    y_pred: List[int] = []
    times_ms: List[float] = []
    correct_examples: List[str] = []
    wrong_examples: List[str] = []

    label_to_idx = {lbl: idx for idx, lbl in enumerate(class_names)}

    for img_path, true_idx in samples:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        res = predict_fn(bgr, model)
        pred_idx = label_to_idx[res.label]

        y_true.append(true_idx)
        y_pred.append(pred_idx)
        times_ms.append(res.elapsed_ms)

        if pred_idx == true_idx:
            if len(correct_examples) < 5:
                correct_examples.append(f"{img_path.name} -> {res.label} ({res.confidence:.2f})")
        else:
            if len(wrong_examples) < 5:
                wrong_examples.append(
                    f"{img_path.name} -> pred={res.label} ({res.confidence:.2f}), true={class_names[true_idx]}"
                )

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(len(class_names))), average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    avg_ms = float(np.mean(times_ms)) if times_ms else 0.0

    cm_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(cm_out_path, cm, fmt="%d", delimiter=",")

    print(f"=== {name} ===")
    print(f"Total test images : {len(y_true)}")
    print(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro F1-score    : {macro_f1:.4f}")
    print(f"Avg time / image  : {avg_ms:.2f} ms")
    print(f"Confusion matrix  : saved to {cm_out_path}")
    print("Sample benar:")
    for ex in correct_examples:
        print(f"  - {ex}")
    print("Sample salah:")
    for ex in wrong_examples:
        print(f"  - {ex}")
    print()


def main(dataset_root: str = "dataset", artifacts_dir: str = "artifacts") -> None:
    root = Path(dataset_root)
    art = Path(artifacts_dir)

    for task_kwargs in [
        dict(
            name="Rock-Paper-Scissors (Klasik)",
            split_dir=root / "rock-paper-scissors" / "test",
            class_names=RPS_CLASSES,
            model_path=art / "rps_svm.pkl",
            predict_fn=predict_rps_image,
            cm_out_path=art / "rps_confusion_matrix.csv",
        ),
        dict(
            name="Playing Cards 52 Kelas (Klasik)",
            split_dir=root / "playing-cards" / "test",
            class_names=CARD_CLASSES_52,
            model_path=art / "cards_clf.pkl",
            predict_fn=predict_card_image,
            cm_out_path=art / "cards_confusion_matrix.csv",
        ),
    ]:
        try:
            evaluate_task(**task_kwargs)
        except (FileNotFoundError, ValueError) as exc:
            print(f"=== {task_kwargs['name']} ===")
            print(f"Gagal evaluasi: {exc}")
            print("Jalankan `uv run python scripts/train_classic.py` terlebih dahulu untuk menyinkronkan model.\n")


if __name__ == "__main__":
    main()
