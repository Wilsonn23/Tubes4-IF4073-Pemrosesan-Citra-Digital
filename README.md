# IF4073 Tugas 4 - Pengenalan Objek Gestur RPS dan Kartu Remi

Aplikasi Python dengan GUI untuk mengenali gestur rock-paper-scissors (3 kelas) dan kartu remi (52 kelas) memakai metode klasik dan deep learning (YOLO11s hasil fine-tuning). GUI menampilkan citra masukan, hasil kedua metode berdampingan lengkap dengan bounding box, label, dan confidence, serta tahap pemrosesan antara metode klasik.

## Dependensi

- Python 3.11 sampai 3.13.
- [uv](https://docs.astral.sh/uv/) sebagai package manager. Seluruh pustaka (OpenCV, scikit-learn, scikit-image, PyTorch, Ultralytics, PySide6) dipasang otomatis dari `pyproject.toml`.
- GPU NVIDIA dengan CUDA 12.8 bersifat opsional. Untuk mesin tanpa GPU, hapus blok `[tool.uv.sources]` di `pyproject.toml` agar uv memakai PyTorch versi CPU.

## Cara Menjalankan

1. Letakkan dataset pada folder `dataset/` sehingga terdapat `dataset/rock-paper-scissors/` dan `dataset/playing-cards/`, masing-masing dengan `data.yaml`.
2. Pasang dependensi lalu jalankan GUI dari folder proyek. Jika perintah `uv` tidak dikenali, gunakan `python -m uv`.

   ```bash
   uv sync
   uv run tugas4-gui
   ```

3. Pilih dataset (RPS atau kartu remi) dan centang metode yang ingin dipakai, yaitu **Metode klasik**, **YOLO (fine-tuned)**, atau keduanya.
4. Tekan **Buka Citra…** atau **Buka Folder…**, lalu tekan **Deteksi**. Gunakan **◀ Sebelumnya** dan **Berikutnya ▶** untuk berpindah citra dalam folder. Threshold confidence, IoU, dan jumlah deteksi YOLO dapat diubah, dan **Reset ke nilai hasil tuning** mengembalikannya ke nilai pilihan valid set.

Model hasil pelatihan sudah tersedia di `models/`. Untuk melatih dan mengevaluasi ulang, jalankan skrip berikut. Hasil evaluasi disimpan di `docs/results/`.

```bash
uv run python scripts/train_classic.py
uv run python scripts/eval_classic.py
uv run python scripts/train_yolo.py --task rps
uv run python scripts/eval_yolo.py --task rps
```

Ganti `rps` dengan `cards` untuk dataset kartu remi.
