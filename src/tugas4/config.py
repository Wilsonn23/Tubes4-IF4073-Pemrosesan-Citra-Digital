"""Konfigurasi bersama: lokasi dataset/model, daftar kelas, dan parameter default."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
CLASSIC_MODELS_DIR = MODELS_DIR / "classic"
YOLO_MODELS_DIR = MODELS_DIR / "yolo"
RUNS_DIR = ROOT / "runs"

# Bobot pretrained umum YOLO11s (COCO, 80 kelas) - tidak dilatih pada kelas tugas ini.
YOLO_BASE_MODEL = MODELS_DIR / "pretrained" / "yolo11s.pt"
SEED = 4073

# Urutan kelas = urutan `names` di data.yaml (indeks = class_id pada label YOLO).
# Dicek terhadap data.yaml oleh tugas4.dataset.check_class_names().
RPS_CLASSES = ["paper", "rock", "scissors"]
CARD_CLASSES = [
    f"{rank}{suit}"
    for rank in ["10", "2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "K", "Q"]
    for suit in ["C", "D", "H", "S"]
]


@dataclass(frozen=True)
class Task:
    key: str            # id singkat: "rps" / "cards"
    title: str          # nama tampilan
    data_yaml: Path     # data.yaml yang disediakan dataset
    class_names: list[str]
    classic_model: Path  # model klasik (pickle) hasil scripts/train_classic.py
    yolo_weights: Path   # best.pt YOLO (dipilih via valid set) hasil scripts/train_yolo.py
    conf: float          # confidence threshold default YOLO (ditimpa hasil tuning)
    iou: float           # IoU threshold NMS default YOLO (ditimpa hasil tuning)
    max_det: int         # batas jumlah deteksi YOLO per citra

    @property
    def yolo_inference_json(self) -> Path:
        return self.yolo_weights.with_suffix(".inference.json")


TASKS: dict[str, Task] = {
    "rps": Task(
        key="rps",
        title="Batu-Gunting-Kertas",
        data_yaml=DATASET_DIR / "rock-paper-scissors" / "data.yaml",
        class_names=RPS_CLASSES,
        classic_model=CLASSIC_MODELS_DIR / "rps_svm.pkl",
        yolo_weights=YOLO_MODELS_DIR / "rps_yolo11s.pt",
        conf=0.25,
        iou=0.5,
        max_det=10,
    ),
    "cards": Task(
        key="cards",
        title="Kartu Remi (52 kelas)",
        data_yaml=DATASET_DIR / "playing-cards" / "data.yaml",
        class_names=CARD_CLASSES,
        classic_model=CLASSIC_MODELS_DIR / "cards_clf.pkl",
        yolo_weights=YOLO_MODELS_DIR / "cards_yolo11s.pt",
        conf=0.25,
        iou=0.5,
        max_det=10,
    ),
}
