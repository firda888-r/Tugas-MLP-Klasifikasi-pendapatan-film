# TUGAS Klasifikasi Pendapatan Film dengan MLP

Model Multi-Layer Perceptron (MLP) untuk memprediksi apakah sebuah film berpendapatan **rendah (0)** atau **tinggi (1)** berdasarkan karakteristiknya. Dataset: [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).

Dibuat oleh Firda Ridzki Utami (2401626).

## Alur Singkat

1. **Pembersihan data**: dari 45.466 baris, hanya film dengan revenue positif yang dipakai (7.408 film).
2. **Fitur**: budget (di-log), runtime, vote average, release year, indikator data hilang (misalnya `budget_missing`), dan genre (multi-hot). Revenue tidak dipakai sebagai fitur, hanya untuk membuat label.
3. **Label**: median revenue data training (≈ 16.819.964). Di bawah median = kelas 0, sama dengan atau di atasnya = kelas 1.
4. **Pembagian data**: 5.037 training, 889 validasi, 1.482 testing.
5. **Training**: MLP dilatih dengan loss BCE, lalu dievaluasi pada data testing.

## Arsitektur Model

```
Input (fitur film) -> Dense 64 + ReLU + Dropout 20%
                   -> Dense 32 + ReLU + Dropout 10%
                   -> Dense 1 (logit, lalu sigmoid saat prediksi)
```

## Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Loss | Binary Cross-Entropy (BCE) |
| Batch size | 128 |
| Learning rate awal | 0,001 |
| Maksimum epoch | 200 |
| Early stopping | berhenti jika validation loss tidak membaik |
| Scheduler | ReduceLROnPlateau (LR dibagi dua jika val loss tidak membaik 6 epoch) |
| Seed | 42 |

Hasil training: validation loss terbaik **0,3942** pada epoch ke-50, training berhenti di epoch ke-68.

## Evaluasi

Model dinilai pada data testing memakai accuracy, precision, recall, F1-score, dan confusion matrix.

## Cara Menjalankan

```bash
# 1. Install library
pip install -r requirements.txt

# 2. Unduh dataset dari Kaggle dan taruh movies_metadata.csv di folder data/

# 3. Jalankan notebook / script
jupyter notebook nama_notebook_kamu.ipynb
# atau
python nama_script_kamu.py
```

## Struktur Folder

```
.
├── data/                 # movies_metadata.csv (tidak di-upload ke GitHub)
├── nama_notebook.ipynb
└── README.md
```

## Catatan

- Dataset tidak disertakan di repo ini karena ukurannya besar; unduh dari tautan Kaggle 
  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- Jumlah fitur input harus sama dengan jumlah kolom fitur di kode.
