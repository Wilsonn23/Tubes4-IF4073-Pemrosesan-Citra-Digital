"""GUI utama IF4073 Tugas 4: metode klasik vs YOLO.

Jalankan:  uv run tugas4-gui     (atau: uv run python main.py)
"""

from __future__ import annotations

import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox, QPushButton, QSizePolicy,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .classic import ClassicDetector
from .config import DATASET_DIR, ROOT, TASKS
from .detection import DetectionResult, draw_detections, imread_unicode
from .yolo import YoloDetector, inference_params

RESULT_STAGE = "Hasil deteksi (bbox)"
STAGE_NAMES = {  # nama tampilan citra pemrosesan antara metode klasik
    "mask": "Mask kulit (YCbCr+HSV)",
    "segmented": "Tangan tersegmentasi",
    "hog": "Visualisasi HOG",
    "contour": "Kontur kartu",
    "warped": "Kartu terkoreksi perspektif",
    "sift": "Keypoint SIFT",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def to_pixmap(image_bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class ImagePanel(QWidget):
    """Panel bertitel yang menampilkan citra dengan skala menyesuaikan ukuran."""

    def __init__(self, title: str, header: QWidget | None = None):
        super().__init__()
        self._pix: QPixmap | None = None
        self.title = QLabel(f"<b>{title}</b>")
        self.title.setAlignment(Qt.AlignCenter)
        self.header = header
        self.view = QLabel("—")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(240, 240)
        self.view.setWordWrap(True)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setStyleSheet("background:#1e1e1e;color:#aaa;border:1px solid #444;")
        self.caption = QLabel("")
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.title)
        if header is not None:
            lay.addWidget(header)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.caption)

    def set_image(self, image_bgr: np.ndarray | None, caption: str = "") -> None:
        self._pix = to_pixmap(image_bgr) if image_bgr is not None else None
        self.caption.setText(caption)
        self._rescale()
        if self._pix is None:
            self.view.setText("—")

    def set_message(self, text: str) -> None:
        self._pix = None
        self.view.setPixmap(QPixmap())
        self.view.setText(text)
        self.caption.setText("")

    def _rescale(self) -> None:
        if self._pix is not None:
            self.view.setPixmap(self._pix.scaled(self.view.size(), Qt.KeepAspectRatio,
                                                 Qt.SmoothTransformation))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._rescale()


class _Bridge(QObject):
    """Dibuat di thread GUI; emit dari thread pekerja otomatis diantrekan ke thread GUI."""

    done = Signal(int, str, object, object)  # job id, method, DetectionResult, error


def run_inference(method: str, task_key: str, image: np.ndarray, params: dict) -> DetectionResult:
    if method == "yolo":
        return YoloDetector(task_key).detect(image, **params)
    return ClassicDetector(task_key).detect(image)


def warmup(task_key: str) -> None:
    """Memuat model klasik + YOLO dan satu inferensi dummy agar deteksi pertama cepat."""
    for load in (lambda: ClassicDetector(task_key),
                 lambda: YoloDetector(task_key).detect(np.zeros((640, 640, 3), np.uint8))):
        try:
            load()
        except Exception:
            pass  # error ditampilkan saat deteksi sungguhan


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("IF4073 Tugas 4 — Pengenalan Objek: Metode Klasik vs YOLO")
        self.resize(1400, 820)
        # Thread Python biasa (bukan QThreadPool): memuat model PyTorch di thread milik Qt
        # dapat membuat interpreter Python 3.13 crash.
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="infer")
        self.bridge = _Bridge()
        self.bridge.done.connect(self._on_done)
        self.image: np.ndarray | None = None
        self.image_path: Path | None = None
        self.folder_files: list[Path] = []
        self.results: dict[str, DetectionResult] = {}
        self.job_id = 0

        # ---- kontrol ----
        self.task_box = QComboBox()
        for t in TASKS.values():
            self.task_box.addItem(t.title, t.key)
        self.task_box.currentIndexChanged.connect(self._task_changed)

        self.cb_classic = QCheckBox("Metode klasik")
        self.cb_yolo = QCheckBox("YOLO (fine-tuned)")
        self.cb_classic.setChecked(True)
        self.cb_yolo.setChecked(True)

        self.conf = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=0.99, singleStep=0.05)
        self.iou = QDoubleSpinBox(decimals=2, minimum=0.05, maximum=0.95, singleStep=0.05)
        self.max_det = QSpinBox(minimum=1, maximum=100)
        self.btn_reset = QPushButton("Reset ke nilai hasil tuning")
        self.btn_reset.clicked.connect(self._load_default_params)

        btn_open = QPushButton("Buka Citra…")
        btn_open.clicked.connect(self.open_image)
        btn_folder = QPushButton("Buka Folder…")
        btn_folder.clicked.connect(self.open_folder)
        self.btn_prev = QPushButton("◀ Sebelumnya")
        self.btn_next = QPushButton("Berikutnya ▶")
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.btn_run = QPushButton("Deteksi")
        self.btn_run.setStyleSheet("font-weight:bold;padding:6px;")
        self.btn_run.clicked.connect(self.run_detection)
        self.cb_auto = QCheckBox("Deteksi otomatis saat citra dibuka")
        self.cb_auto.setChecked(True)

        g_task = QGroupBox("Permasalahan && Metode")
        f1 = QFormLayout(g_task)
        f1.addRow("Dataset:", self.task_box)
        f1.addRow(self.cb_classic)
        f1.addRow(self.cb_yolo)

        g_par = QGroupBox("Parameter inferensi YOLO")
        f2 = QFormLayout(g_par)
        f2.addRow("Confidence threshold:", self.conf)
        f2.addRow("IoU threshold (NMS):", self.iou)
        f2.addRow("Maks. deteksi:", self.max_det)
        f2.addRow(self.btn_reset)

        g_in = QGroupBox("Masukan")
        v_in = QVBoxLayout(g_in)
        v_in.addWidget(btn_open)
        v_in.addWidget(btn_folder)
        h_nav = QHBoxLayout()
        h_nav.addWidget(self.btn_prev)
        h_nav.addWidget(self.btn_next)
        v_in.addLayout(h_nav)
        v_in.addWidget(self.cb_auto)
        v_in.addWidget(self.btn_run)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Metode", "Label", "Confidence", "BBox (x1,y1,x2,y2)"])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)  # kolom label (mis. "scissors")
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.addWidget(g_task)
        sv.addWidget(g_par)
        sv.addWidget(g_in)
        sv.addWidget(QLabel("<b>Hasil deteksi</b>"))
        sv.addWidget(self.table, 1)
        side.setMinimumWidth(340)
        side.setMaximumWidth(460)

        # ---- panel citra ----
        self.p_input = ImagePanel("Citra masukan")
        self.stage_box = QComboBox()
        self.stage_box.setToolTip("Tahap pemrosesan antara metode klasik")
        self.stage_box.currentIndexChanged.connect(self._show_classic_stage)
        self.p_classic = ImagePanel("Metode klasik", header=self.stage_box)
        self.p_yolo = ImagePanel("YOLO")
        imgs = QSplitter(Qt.Horizontal)
        for p in (self.p_input, self.p_classic, self.p_yolo):
            imgs.addWidget(p)

        root = QSplitter(Qt.Horizontal)
        root.addWidget(side)
        root.addWidget(imgs)
        root.setStretchFactor(1, 1)
        self.setCentralWidget(root)
        self.setAcceptDrops(True)

        for key, slot in ((QKeySequence.Open, self.open_image),
                          (QKeySequence(Qt.Key_Right), lambda: self._step(1)),
                          (QKeySequence(Qt.Key_Left), lambda: self._step(-1)),
                          (QKeySequence(Qt.Key_F5), self.run_detection)):
            act = QAction(self)
            act.setShortcut(key)
            act.triggered.connect(slot)
            self.addAction(act)

        self._load_default_params()
        self._update_nav()
        self.pool.submit(warmup, self.task_key)
        self.statusBar().showMessage("Buka citra (Ctrl+O), seret-lepas berkas, atau buka folder.")

    # ---------------- parameter ----------------
    @property
    def task_key(self) -> str:
        return self.task_box.currentData()

    def _load_default_params(self) -> None:
        p = inference_params(TASKS[self.task_key])
        self.conf.setValue(p["conf"])
        self.iou.setValue(p["iou"])
        self.max_det.setValue(p["max_det"])

    def _task_changed(self) -> None:
        self._load_default_params()
        self.pool.submit(warmup, self.task_key)
        self._clear_results()
        if self.image is not None and self.cb_auto.isChecked():
            self.run_detection()

    # ---------------- masukan ----------------
    def open_image(self) -> None:
        start = str(self.image_path.parent if self.image_path else
                    (DATASET_DIR if DATASET_DIR.exists() else ROOT))
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih citra", start, "Citra (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)")
        if path:
            self.folder_files = []
            self.load_image(Path(path))

    def open_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, "Pilih folder citra", str(DATASET_DIR if DATASET_DIR.exists() else ROOT))
        if not d:
            return
        files = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)
        if not files:
            QMessageBox.information(self, "Folder kosong", "Tidak ada citra di folder tersebut.")
            return
        self.folder_files = files
        self.load_image(files[0])

    def _step(self, delta: int) -> None:
        if not self.folder_files or self.image_path not in self.folder_files:
            return
        i = (self.folder_files.index(self.image_path) + delta) % len(self.folder_files)
        self.load_image(self.folder_files[i])

    def _update_nav(self) -> None:
        en = len(self.folder_files) > 1
        self.btn_prev.setEnabled(en)
        self.btn_next.setEnabled(en)

    def load_image(self, path: Path) -> None:
        img = imread_unicode(str(path))
        if img is None:
            QMessageBox.warning(self, "Gagal", f"Tidak dapat membaca citra:\n{path}")
            return
        self.image, self.image_path = img, path
        h, w = img.shape[:2]
        pos = ""
        if self.folder_files and path in self.folder_files:
            pos = f"  [{self.folder_files.index(path) + 1}/{len(self.folder_files)}]"
        self.p_input.set_image(img, f"{path.name} — {w}×{h}{pos}")
        self._clear_results()
        self._update_nav()
        if self.cb_auto.isChecked():
            self.run_detection()

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        p = Path(e.mimeData().urls()[0].toLocalFile())
        if p.is_dir():
            self.folder_files = sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT)
            if self.folder_files:
                self.load_image(self.folder_files[0])
        elif p.suffix.lower() in IMG_EXT:
            self.folder_files = []
            self.load_image(p)

    # ---------------- deteksi ----------------
    def run_detection(self) -> None:
        if self.image is None:
            self.statusBar().showMessage("Belum ada citra.")
            return
        self.job_id += 1
        self._clear_results()
        jobs = []
        if self.cb_classic.isChecked():
            self.p_classic.set_message("Memproses…")
            jobs.append(("classic", {}))
        else:
            self.p_classic.set_message("(tidak dipilih)")
        if self.cb_yolo.isChecked():
            self.p_yolo.set_message("Memproses… (pemuatan model pertama ±beberapa detik)")
            jobs.append(("yolo", {"conf": self.conf.value(), "iou": self.iou.value(),
                                  "max_det": self.max_det.value()}))
        else:
            self.p_yolo.set_message("(tidak dipilih)")
        for method, params in jobs:
            self.pool.submit(self._job, self.job_id, method, self.task_key, self.image, params)

    def _job(self, job_id: int, method: str, task_key: str, image: np.ndarray, params: dict) -> None:
        """Berjalan di thread pekerja."""
        try:
            res = run_inference(method, task_key, image, params)
            self.bridge.done.emit(job_id, method, res, None)
        except Exception as e:  # tampilkan di GUI, jangan crash
            if not isinstance(e, FileNotFoundError):
                traceback.print_exc()
            self.bridge.done.emit(job_id, method, None, e)

    def closeEvent(self, e):  # noqa: N802
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)

    def _clear_results(self) -> None:
        self.results.clear()
        self.table.setRowCount(0)
        self.p_classic.set_message("—")
        self.p_yolo.set_message("—")
        self.stage_box.blockSignals(True)
        self.stage_box.clear()
        self.stage_box.blockSignals(False)
        self.stage_box.setEnabled(False)

    def _on_done(self, job_id: int, method: str, res: DetectionResult | None, err: object) -> None:
        if job_id != self.job_id:  # hasil dari citra/permintaan lama
            return
        panel = self.p_yolo if method == "yolo" else self.p_classic
        name = "YOLO" if method == "yolo" else "Klasik"
        if err is not None:
            panel.set_message(f"{type(err).__name__}:\n{err}")
            self.statusBar().showMessage(f"{name}: gagal — {err}")
            return
        self.results[method] = res
        if method == "classic":
            self.stage_box.blockSignals(True)
            self.stage_box.clear()
            self.stage_box.addItem(RESULT_STAGE, "")
            for key in res.intermediates:
                self.stage_box.addItem(STAGE_NAMES.get(key, key), key)
            self.stage_box.blockSignals(False)
            self.stage_box.setEnabled(True)
            self._show_classic_stage()
        else:
            panel.set_image(draw_detections(self.image, res.detections), self._caption(res))
        self._fill_table()
        self.statusBar().showMessage(f"{name} selesai dalam {res.elapsed_ms:.1f} ms.")

    @staticmethod
    def _caption(res: DetectionResult) -> str:
        top = f"{res.top.label} ({res.top.confidence:.2f})" if res.top else "tidak ada deteksi"
        return f"{len(res.detections)} deteksi — teratas: {top} — {res.elapsed_ms:.1f} ms"

    def _show_classic_stage(self) -> None:
        res = self.results.get("classic")
        if res is None or self.image is None:
            return
        key = self.stage_box.currentData()
        if key:
            self.p_classic.set_image(res.intermediates[key], f"Tahap: {self.stage_box.currentText()}")
        else:
            self.p_classic.set_image(draw_detections(self.image, res.detections), self._caption(res))

    def _fill_table(self) -> None:
        rows = [(name, d) for key, name in (("classic", "Klasik"), ("yolo", "YOLO"))
                if key in self.results for d in self.results[key].detections]
        self.table.setRowCount(len(rows))
        for r, (m, d) in enumerate(rows):
            for c, v in enumerate((m, d.label, f"{d.confidence:.3f}", ", ".join(map(str, d.box)))):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, it)


def main() -> None:
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        w.load_image(Path(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
