# 🏔️ NatureScape AI
### Klasifikasi Pemandangan Alam Menggunakan Deep Learning

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Intel%20Image-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)


<div align="center">
  <img src="https://img.shields.io/badge/Akurasi%20Terbaik-91.95%25-brightgreen" alt="Akurasi terbaik">
  <img src="https://img.shields.io/badge/Model-2-blue" alt="2 model">
  <img src="https://img.shields.io/badge/Kelas-4-purple" alt="4 kelas">
  <img src="https://img.shields.io/badge/Dataset-11.504%20Gambar-8B5CF6" alt="11.504 gambar">
</div>

---

## 🎯 Tentang Proyek

**NatureScape AI** adalah aplikasi web untuk mengenali foto pemandangan alam menjadi empat kelas: **forest, glacier, mountain, dan sea**. Proyek ini membandingkan CNN buatan sendiri dengan MobileNetV2 (transfer learning).

- **Nama:** Rozaan asyraf sae
- **NIM:** 202510370110233
- **Mata Kuliah:** Pembelajaran Mesin (UAP)
- **Institusi:** Universitas Muhammadiyah Malang
- **Tema:** Nature (Alam)
- **Jenis Data:** Gambar

## 📊 Dataset

Sumber: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle). Empat dari enam kelas digunakan.

| Kelas | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Forest | 1.815 | 454 | 474 | 2.743 |
| Glacier | 1.918 | 480 | 552 | 2.950 |
| Mountain | 2.003 | 501 | 525 | 3.029 |
| Sea | 1.818 | 454 | 510 | 2.782 |
| **Total** | **7.554** | **1.889** | **2.061** | **11.504** |

## ⚙️ Preprocessing

```text
Buang gambar kembar → Bagi data → Resize 160×160 → Augmentation (training) → Normalisasi
```

| Model | Normalisasi |
|---|---|
| CNN | 0 sampai 1 |
| MobileNetV2 | -1 sampai 1 |

## 🏗️ Arsitektur Model

### 1️⃣ CNN: belajar dari nol

```text
📷 Foto (160×160, berwarna)
        ↓
🔢 Normalisasi        → nilai piksel diubah menjadi 0 sampai 1
        ↓
🔍 Conv + Pooling ×4  → mencari ciri, lalu meringkasnya
        ↓
📋 Flatten            → semua ciri dijajarkan menjadi satu baris
        ↓
🧠 Dense + Dropout    → menimbang ciri, tanpa sekadar menghafal
        ↓
🎯 Softmax            → peluang forest, glacier, mountain, sea
```

Pada empat blok tersebut, gambar makin kecil tetapi informasinya makin kaya:

| Blok | Ukuran setelah blok | Gambaran sederhana |
|---|---|---|
| 1 | 80×80, 32 filter | Mengenali garis dan warna |
| 2 | 40×40, 64 filter | Mengenali tekstur |
| 3 | 20×20, 128 filter | Mengenali bentuk |
| 4 | 10×10, 128 filter | Mengenali pola yang lebih utuh |

### 2️⃣ MobileNetV2: memakai pengalaman yang sudah ada

```text
📷 Foto (160×160, berwarna)
        ↓
🔢 Normalisasi        → nilai piksel diubah menjadi -1 sampai 1
        ↓
📚 MobileNetV2        → sudah pandai mengenali ciri (dari ImageNet)
        ↓
📉 Global Pooling     → ciri diringkas menjadi 1.280 angka
        ↓
🎯 Dropout + Softmax  → peluang forest, glacier, mountain, sea
```

Dilatih dalam dua langkah:
1. **Latih bagian akhir saja**, agar model mengenal 4 kelas baru.
2. **Fine-tuning:** 30 layer terakhir disesuaikan pelan-pelan dengan foto pemandangan.

### 🆚 Perbedaan Singkat

| | CNN | MobileNetV2 |
|---|---|---|
| Ibaratnya | Murid yang belajar dari awal | Orang berpengalaman yang diajari hal baru |
| Bobot awal | Acak | ImageNet |
| Jumlah parameter | ±1,88 juta | ±2,26 juta |
| Akurasi testing | 86,56% | **91,95%** |

## 📈 Perbandingan Performa

| Metrik (testing) | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 86,56% | **91,95%** |
| Precision (macro) | 87,11% | **92,09%** |
| Recall (macro) | 86,93% | **92,25%** |
| F1-score (macro) | 86,92% | **92,15%** |
| Jumlah salah | 277 | **166** |

![Perbandingan model](hasil/perbandingan_grafik.png)
![Confusion matrix](hasil/perbandingan_confusion_matrix.png)

**Analisis:** MobileNetV2 lebih baik. Forest paling mudah dikenali, sedangkan glacier dan mountain paling sering tertukar.

## ✨ Fitur Aplikasi

- Upload dan preview gambar
- Prediksi dari kedua model beserta confidence tiap kelas
- Grafik probabilitas dan perbandingan hasil

![Tampilan aplikasi](screenshots/aplikasi.png)

## 🚀 Instalasi dan Menjalankan

```bash
git clone <URL-REPOSITORI-ANDA>
cd <NAMA-FOLDER>
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 🌐 Live Demo

_Isi link Streamlit setelah deploy._

## 📁 Struktur Proyek

```text
NatureScape-AI/
├── .streamlit/config.toml
├── models/            # cnn_model.keras, mobilenet_model.keras
├── hasil/             # grafik dan metrik
├── screenshots/
├── app.py
├── class_names.json
├── requirements.txt
└── README.md
```

## 🛠️ Teknologi

Python · TensorFlow/Keras · NumPy · Pandas · Scikit-learn · Matplotlib · Pillow · Streamlit · Google Colab · VS Code

## 🔮 Pengembangan Selanjutnya

- Menambah kelas pemandangan lain
- Mendeteksi foto yang bukan pemandangan alam
