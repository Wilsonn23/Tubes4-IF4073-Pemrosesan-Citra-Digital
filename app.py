from pathlib import Path
import pickle
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional

import cv2
import numpy as np

from src.classic_cards import predict_card_image
from src.classic_rps import predict_rps_image


def bgr_to_photoimage(bgr_img: np.ndarray, max_w: int = 380, max_h: int = 380) -> tk.PhotoImage:
    """Konversi citra BGR OpenCV ke tk.PhotoImage tanpa dependensi Pillow."""
    h, w = bgr_img.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    if scale < 1.0:
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        bgr_img = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".ppm", bgr_img)
    if not ok:
        raise ValueError("Gagal mengonversi citra ke format PPM untuk Tkinter.")
    return tk.PhotoImage(data=buf.tobytes())


class RecognitionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Tugas 4 IF4073 - Pengenalan Objek (Klasik & YOLO)")
        self.root.geometry("920x620")

        self.artifacts_dir = Path("artifacts")
        self.rps_model = self._load_model(self.artifacts_dir / "rps_svm.pkl")
        self.cards_model = self._load_model(self.artifacts_dir / "cards_clf.pkl")

        self.current_bgr: Optional[np.ndarray] = None
        self.current_intermediates: Dict[str, np.ndarray] = {}
        self._img_refs: Dict[str, tk.PhotoImage] = {}

        self._build_ui()

    @staticmethod
    def _load_model(path: Path):
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self.root, padding=10)
        ctrl.pack(fill=tk.X)

        ttk.Button(ctrl, text="Pilih Citra...", command=self.load_image).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(ctrl, text="Permasalahan:").pack(side=tk.LEFT)
        self.problem_var = tk.StringVar(value="Rock-Paper-Scissors")
        problem_cb = ttk.Combobox(
            ctrl,
            textvariable=self.problem_var,
            values=["Rock-Paper-Scissors", "Playing Cards (52 Kelas)"],
            state="readonly",
            width=24,
        )
        problem_cb.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(ctrl, text="Metode:").pack(side=tk.LEFT)
        self.method_var = tk.StringVar(value="Klasik")
        method_cb = ttk.Combobox(
            ctrl,
            textvariable=self.method_var,
            values=["Klasik", "YOLO (Belum tersedia)"],
            state="readonly",
            width=20,
        )
        method_cb.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Button(ctrl, text="Jalankan Prediksi", command=self.run_prediction).pack(side=tk.LEFT)

        # Info hasil
        info = ttk.LabelFrame(self.root, text="Hasil Pengenalan", padding=10)
        info.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.result_var = tk.StringVar(value="Label: -   |   Confidence: -   |   Waktu: -")
        ttk.Label(info, textvariable=self.result_var, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)

        inter_ctrl = ttk.Frame(info)
        inter_ctrl.pack(side=tk.RIGHT)
        ttk.Label(inter_ctrl, text="Pemrosesan Antara:").pack(side=tk.LEFT)
        self.inter_var = tk.StringVar(value="")
        self.inter_cb = ttk.Combobox(inter_ctrl, textvariable=self.inter_var, state="readonly", width=16)
        self.inter_cb.pack(side=tk.LEFT, padx=(5, 0))
        self.inter_cb.bind("<<ComboboxSelected>>", lambda _e: self._show_selected_intermediate())

        # Area gambar
        imgs = ttk.Frame(self.root, padding=10)
        imgs.pack(fill=tk.BOTH, expand=True)
        imgs.columnconfigure(0, weight=1)
        imgs.columnconfigure(1, weight=1)
        imgs.rowconfigure(0, weight=1)

        left_frame = ttk.LabelFrame(imgs, text="Citra Masukan", padding=8)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.left_label = ttk.Label(left_frame, text="Belum ada citra", anchor=tk.CENTER)
        self.left_label.pack(fill=tk.BOTH, expand=True)

        right_frame = ttk.LabelFrame(imgs, text="Hasil Pemrosesan Antara", padding=8)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self.right_label = ttk.Label(right_frame, text="Belum ada hasil", anchor=tk.CENTER)
        self.right_label.pack(fill=tk.BOTH, expand=True)

    def load_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Pilih Citra",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")],
        )
        if not path:
            return
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Error", f"Gagal membaca citra: {path}")
            return
        self.current_bgr = bgr
        photo = bgr_to_photoimage(bgr)
        self._img_refs["input"] = photo
        self.left_label.configure(image=photo, text="")
        self.result_var.set("Label: -   |   Confidence: -   |   Waktu: -")
        self.right_label.configure(image="", text="Klik 'Jalankan Prediksi'")

    def run_prediction(self) -> None:
        if self.current_bgr is None:
            messagebox.showwarning("Peringatan", "Pilih citra masukan terlebih dahulu.")
            return

        method = self.method_var.get()
        if method != "Klasik":
            messagebox.showinfo("Info", "Metode YOLO belum diintegrasikan pada aplikasi ini.")
            return

        problem = self.problem_var.get()
        if problem == "Rock-Paper-Scissors":
            if self.rps_model is None:
                messagebox.showerror("Error", "Model artifacts/rps_svm.pkl tidak ditemukan.")
                return
            res = predict_rps_image(self.current_bgr, self.rps_model)
        else:
            if self.cards_model is None:
                messagebox.showerror("Error", "Model artifacts/cards_clf.pkl tidak ditemukan.")
                return
            res = predict_card_image(self.current_bgr, self.cards_model)

        self.result_var.set(
            f"Label: {res.label}   |   Confidence: {res.confidence:.2%}   |   Waktu: {res.elapsed_ms:.2f} ms"
        )
        self.current_intermediates = res.intermediates
        keys = list(res.intermediates.keys())
        self.inter_cb["values"] = keys
        if keys:
            self.inter_var.set(keys[0])
            self._show_selected_intermediate()

    def _show_selected_intermediate(self) -> None:
        key = self.inter_var.get()
        if key not in self.current_intermediates:
            return
        photo = bgr_to_photoimage(self.current_intermediates[key])
        self._img_refs["inter"] = photo
        self.right_label.configure(image=photo, text="")


def main() -> None:
    root = tk.Tk()
    RecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
