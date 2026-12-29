import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).parent
IMG_SIZE = (160, 160)                      # sama dengan training
CLASS_NAMES = json.loads((BASE_DIR / "class_names.json").read_text())
MODEL_FILES = {"CNN": "cnn_model.keras", "MobileNetV2": "mobilenet_model.keras"}
METRIC_FILES = {"CNN": "cnn_metrics.json", "MobileNetV2": "mobilenet_metrics.json"}
LABEL = {"forest": "Hutan", "glacier": "Gletser", "mountain": "Gunung", "sea": "Laut"}

st.set_page_config(page_title="NatureScape AI", page_icon="🏔️", layout="centered")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    return {nama: keras.models.load_model(BASE_DIR / "models" / file, compile=False)
            for nama, file in MODEL_FILES.items()}


def siapkan_gambar(data):
    """Preprocessing sama dengan training. Normalisasi sudah ada di dalam model."""
    foto = Image.open(io.BytesIO(data))
    if foto.getexif().get(274, 1) != 1:    # foto HP yang tersimpan miring
        buffer = io.BytesIO()
        ImageOps.exif_transpose(foto).convert("RGB").save(buffer, format="PNG")
        data = buffer.getvalue()
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.expand_dims(img, 0)


st.html("""
<div style="border-radius:14px;overflow:hidden;border:1px solid #c5d8d2">
  <div style="padding:28px 24px;background:#123c35;color:#fff">
    <h1 style="margin:0;color:#fff;font-family:Georgia,serif">NatureScape AI</h1>
    <p style="margin:8px 0 0">Kenali foto pemandangan: hutan, gletser, gunung, atau laut.
    Dua model deep learning menebak, lalu Anda bandingkan hasilnya.</p>
  </div>
  <div style="height:14px;background:linear-gradient(90deg,#2f6b3c 25%,#a8d8e8 25% 50%,#6f6a73 50% 75%,#1f6f9f 75%)"></div>
</div>
""")

with st.sidebar:
    st.header("Akurasi data testing")

    for nama, file in METRIC_FILES.items():
        path = BASE_DIR / "hasil" / file

        if path.exists():
            with st.container(border=True):
                st.write(nama)
                st.metric(
                    label="Akurasi",
                    value=f"{json.loads(path.read_text())['accuracy']:.2%}"
                )

    st.caption(
        "Model hanya mengenal 4 kelas. Foto lain "
        "tetap akan dimasukkan ke salah satunya."
    )

unggahan = st.file_uploader("Unggah foto pemandangan (JPG atau PNG)", type=["jpg", "jpeg", "png"])
if unggahan is None:
    st.info("Unggah satu foto untuk memulai.")
    st.stop()

data = unggahan.getvalue()
try:
    gambar = siapkan_gambar(data)
except Exception:
    st.error("File ini tidak bisa dibaca sebagai gambar. Coba foto JPG atau PNG lain.")
    st.stop()

st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(data))), caption=unggahan.name, width="stretch")

if st.session_state.get("file_id") != unggahan.file_id:    # foto baru, hapus hasil lama
    st.session_state.pop("hasil", None)

if st.button("Prediksi gambar", type="primary", width="stretch"):
    try:
        models = muat_model()
    except Exception as e:
        st.error(f"Model gagal dimuat. Periksa folder models dan versi library.\n\n{e}")
        st.stop()
    st.session_state["hasil"] = {nama: m.predict(gambar, verbose=0)[0].tolist() for nama, m in models.items()}
    st.session_state["file_id"] = unggahan.file_id

hasil = st.session_state.get("hasil")
if not hasil:
    st.stop()

tebakan = {}
for kolom, (nama, prob) in zip(st.columns(2), hasil.items()):
    idx = max(range(len(prob)), key=prob.__getitem__)
    tebakan[nama] = CLASS_NAMES[idx]
    with kolom:
        st.subheader(nama)
        st.metric("Tebakan", LABEL[CLASS_NAMES[idx]])
        st.write(f"Confidence: **{prob[idx]:.2%}**")
        for kelas, p in zip(CLASS_NAMES, prob):
            st.progress(float(p), text=f"{LABEL[kelas]}: {p:.2%}")

st.subheader("Grafik probabilitas")
tabel = pd.DataFrame(hasil, index=[LABEL[k] for k in CLASS_NAMES]) * 100
st.bar_chart(tabel, stack=False, y_label="Probabilitas (%)", color=["#c9892b", "#1f6f9f"])

st.subheader("Perbandingan prediksi")
a, b = tebakan["CNN"], tebakan["MobileNetV2"]
if a == b:
    st.success(f"Kedua model sepakat: {LABEL[a]}.")
else:
    st.warning(f"Model berbeda pendapat. CNN: {LABEL[a]}. MobileNetV2: {LABEL[b]}.")
st.dataframe(tabel.round(2).rename(columns=lambda n: f"{n} (%)"), width="stretch")
