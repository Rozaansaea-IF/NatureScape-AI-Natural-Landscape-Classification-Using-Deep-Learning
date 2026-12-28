# NatureScape AI: Natural Landscape Classification Using Deep Learning

Aplikasi web untuk mengklasifikasikan foto pemandangan alam ke dalam empat kategori: **forest, glacier, mountain, dan sea**. Proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin, Universitas Muhammadiyah Malang.

## Latar Belakang dan Tujuan

Foto pemandangan alam sangat banyak, dan mengelompokkannya secara manual memakan waktu. Proyek ini bertujuan:

1. Membangun model deep learning untuk mengenali jenis pemandangan alam.
2. Membandingkan CNN buatan sendiri dengan MobileNetV2 (transfer learning).
3. Menyediakan aplikasi web Streamlit yang memakai kedua model.

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle, puneet6060). Dari enam kelas, dipakai empat kelas bertema alam. Dataset tidak disertakan di repositori ini.

| Kelas | Training | Validation | Testing | Total |
|---|---|---|---|---|
| Forest | 1.815 | 454 | 474 | 2.743 |
| Glacier | 1.918 | 480 | 552 | 2.950 |
| Mountain | 2.003 | 501 | 525 | 3.029 |
| Sea | 1.818 | 454 | 510 | 2.782 |
| **Total** | **7.554** | **1.889** | **2.061** | **11.504** |

## Preprocessing

- **Pembersihan data:** 16 file kembar berlabel beda dan 3 file kembar lain dibuang (dicek dengan hash MD5) untuk mengurangi data leakage.
- **Pembagian data:** folder `seg_test` menjadi data testing. Folder `seg_train` dibagi 80% training dan 20% validation secara stratified (seed 42). Kedua model memakai pembagian yang sama.
- **Resize:** semua gambar menjadi 160x160 piksel (RGB).
- **Normalisasi (di dalam model):** CNN memakai rentang 0 sampai 1, MobileNetV2 memakai rentang -1 sampai 1.
- **Augmentation (training saja):** flip horizontal, rotasi, zoom, dan kontras.

## Model

### CNN
Dibuat dari awal dengan empat blok `Conv2D` + `MaxPooling2D` (32, 64, 128, 128 filter), lalu `Flatten`, `Dense(128)`, `Dropout(0.5)`, dan `Dense(4, softmax)`. Jumlah parameter sekitar 1,88 juta. Optimizer Adam (0,001) dengan EarlyStopping. Epoch terbaik: 11.

### MobileNetV2 (Transfer Learning)
Memakai bobot pretrained ImageNet tanpa layer klasifikasi asli, ditambah `GlobalAveragePooling2D`, `Dropout(0.3)`, dan `Dense(4, softmax)`. Training dilakukan dua tahap:

1. Melatih layer klasifikasi saja (learning rate 0,001).
2. Fine-tuning 30 layer terakhir (learning rate 0,00001).

Epoch terbaik: 21.

## Hasil dan Analisis

Diuji pada 2.061 gambar testing. Precision, recall, dan F1-score adalah rata-rata macro.

| Metrik | CNN | MobileNetV2 |
|---|---|---|
| Accuracy | 86,56% | **91,95%** |
| Precision | 87,11% | **92,09%** |
| Recall | 86,93% | **92,25%** |
| F1-score | 86,92% | **92,15%** |
| Jumlah salah | 277 | **166** |

| F1-score per kelas | CNN | MobileNetV2 |
|---|---|---|
| Forest | 97,79% | **98,95%** |
| Glacier | 82,34% | **86,63%** |
| Mountain | 80,51% | **87,62%** |
| Sea | 87,05% | **95,39%** |

![Perbandingan metrik](hasil/perbandingan_grafik.png)

![Confusion matrix](hasil/perbandingan_confusion_matrix.png)

### Grafik Training

![Grafik CNN](hasil/cnn_grafik.png)

![Grafik MobileNetV2](hasil/mobilenet_grafik.png)

**Kesimpulan:** MobileNetV2 lebih baik pada semua metrik keseluruhan. Forest paling mudah dikenali. Kesalahan terbanyak terjadi antara glacier dan mountain, kemungkinan karena keduanya sama-sama bisa menampilkan salju, batu, dan lereng.

## Struktur Folder

```
NatureScape-AI/
├── .streamlit/config.toml     # tema aplikasi
├── models/
│   ├── cnn_model.keras
│   └── mobilenet_model.keras
├── hasil/                     # metrik dan grafik evaluasi
├── screenshots/aplikasi.png
├── app.py                     # aplikasi Streamlit
├── class_names.json           # urutan label
├── requirements.txt
└── README.md
```

## Instalasi dan Menjalankan Aplikasi

Gunakan Python 3.13.

```bash
git clone <URL-REPOSITORI-ANDA>
cd <NAMA-FOLDER>
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

Opsional, memakai virtual environment di Windows (jalankan sebelum instalasi):

```bash
python -m venv venv
venv\Scripts\activate
```

## Fitur Aplikasi

- Upload dan preview gambar (JPG/PNG).
- Prediksi oleh CNN dan MobileNetV2.
- Confidence tiap kelas dan grafik probabilitas.
- Perbandingan hasil kedua model.

## Screenshot

![Tampilan aplikasi](screenshots/aplikasi.png)

## Deployment

Aplikasi dapat di-deploy ke [Streamlit Community Cloud](https://share.streamlit.io): pilih repositori ini, isi `app.py` sebagai file utama, dan pilih Python 3.13.

**Demo langsung:** _belum di-deploy_

## Keterbatasan

Model hanya mengenal empat kelas. Foto di luar kategori tersebut tetap akan dimasukkan ke salah satu kelas.
