"""Klasifikasi Asal Kopi Arabika Single Origin (Aceh, Sidikalang, Toraja) - Streamlit.

Model: ResNet-50 hasil fine-tuning dari notebook PROJEK_DL_FINAL.ipynb
(file outputs/coffee_origin_final.keras). Bobotnya disimpan terpecah di folder
model/ (maks. 20 MB per file) agar bisa di-upload lewat web GitHub.
IS794 Deep Learning - Kelompok 2 Deep Learning C - Universitas Multimedia Nusantara.
"""
import glob
import hashlib
import os
import tempfile

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["aceh", "sidikalang", "toraja"]
LABELS = {"aceh": "Arabika Aceh", "sidikalang": "Arabika Sidikalang", "toraja": "Arabika Toraja"}
IMG_SIZE = (224, 224)
MAX_SIDE = 512
CONF_THRESHOLD = 0.80
# Penjaga foto di luar data latih (out-of-distribution). Skornya = 1 - rata-rata kemiripan kosinus
# embedding GAP terhadap 5 foto kopi latih terdekat. Pada 330 foto kopi (leave-one-out) skor
# tertinggi 0,233; pada 61 foto non-kopi (orang, grafik) skor terendah 0,319 dan foto orang >= 0,517.
OOD_K = 5
OOD_WARN = 0.30    # di atas ini: foto kurang mirip data latih, prediksi tetap ditampilkan dengan peringatan
OOD_REJECT = 0.45  # di atas ini: dianggap bukan foto biji kopi, prediksi asal tidak ditampilkan

st.set_page_config(page_title="Klasifikasi Asal Kopi Arabika", page_icon="☕", layout="wide")


# ---------------------------------------------------------------- model
def build_model():
    """Arsitektur identik dengan notebook: ResNet-50 + GAP + Dense128 + Dropout0.4 + Softmax.

    Nama layer ditulis eksplisit agar cocok dengan file bobot yang diekspor dari notebook.
    """
    base = ResNet50(weights=None, include_top=False, input_shape=IMG_SIZE + (3,), name="resnet50")
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,), name="input_image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    x = tf.keras.layers.Dropout(0.4, name="dropout")(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="output")(x)
    return tf.keras.Model(inputs, outputs, name="ResNet50_Coffee_Classification")


@st.cache_resource(show_spinner="Memuat model ResNet-50…")
def load_model():
    parts = sorted(glob.glob(os.path.join(HERE, "model", "model.weights.h5.part*")))
    if not parts:
        raise FileNotFoundError("Folder model/ kosong. Upload semua file model.weights.h5.part*.")
    data = b"".join(open(p, "rb").read() for p in parts)
    expected = open(os.path.join(HERE, "model", "weights.sha256")).read().strip()
    if hashlib.sha256(data).hexdigest() != expected:  # cek keutuhan setelah digabung
        raise ValueError(f"File bobot tidak utuh ({len(parts)} bagian ditemukan). Upload ulang folder model/.")
    path = os.path.join(tempfile.gettempdir(), "coffee_model.weights.h5")
    with open(path, "wb") as f:
        f.write(data)
    model = build_model()
    model.load_weights(path)
    return model


@st.cache_resource
def load_reference():
    """Embedding GAP (sudah dinormalisasi L2) dari 330 foto kopi dataset, untuk mendeteksi foto bukan kopi."""
    return np.load(os.path.join(HERE, "model", "ref_embeddings.npz"))["emb"].astype("float32")


def ood_score(emb, ref):
    """1 - rata-rata kemiripan kosinus ke OOD_K foto kopi terdekat. Makin besar, makin tidak mirip kopi."""
    e = emb / (np.linalg.norm(emb) + 1e-8)
    return float(1.0 - np.sort(ref @ e)[-OOD_K:].mean())


# ---------------------------------------------------------------- preprocessing & prediksi
def standardize(image):
    """Sama dengan notebook: koreksi orientasi EXIF, sisi terpanjang 512 px, lalu 224x224 nearest."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image.resize(IMG_SIZE, Image.Resampling.NEAREST)


def predict_with_gradcam(model, img224):
    """Prediksi + Grad-CAM dari feature map konvolusi terakhir ResNet-50 (sama dengan notebook)."""
    x = tf.convert_to_tensor(preprocess_input(np.asarray(img224, dtype="float32")[None, ...]))
    base, head = model.layers[1], model.layers[2:]
    with tf.GradientTape() as tape:
        conv = base(x, training=False)
        tape.watch(conv)
        out = conv
        for layer in head:
            out = layer(out, training=False)
            if layer.name == "gap":
                emb = out[0].numpy()  # embedding 2048 untuk cek foto bukan kopi
        idx = int(tf.argmax(out[0]))
        score = out[:, idx]
    grads = tape.gradient(score, conv)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    return out[0].numpy(), cam / (cam.max() + 1e-8), emb


def overlay(img224, cam):
    heat = Image.fromarray(np.uint8(255 * cam)).resize(IMG_SIZE, Image.Resampling.BILINEAR)
    h = np.asarray(heat, dtype="float32") / 255.0
    rgb = np.stack([np.clip(1.5 - np.abs(4 * h - k), 0, 1) for k in (3, 2, 1)], axis=-1) * 255
    mixed = 0.55 * np.asarray(img224, dtype="float32") + 0.45 * rgb
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 255))).resize((448, 448), Image.Resampling.BILINEAR)


@st.cache_data
def thumbnail(path):
    """Potongan persegi untuk galeri contoh agar ukurannya seragam."""
    return ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), (240, 240))


def pct(v, d=1):
    return f"{v:.{d}%}".replace(".", ",")


def dec(v):
    return f"{v:.2f}".replace(".", ",")


# ---------------------------------------------------------------- tampilan
st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 3.5rem;}
.hero {background: linear-gradient(135deg, #3b2418 0%, #7a4a2a 100%); color: #fbf3ea;
       border-radius: 18px; padding: 26px 28px; margin-bottom: 18px;}
.hero h1 {color: #fbf3ea; font-size: 2rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #ecd7c1; margin: 0;}
.chips {display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px;}
.chip {background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.25);
       padding: 3px 12px; border-radius: 999px; font-size: .85rem;}
.verdict {border-radius: 12px; padding: 14px 18px; border: 1px solid; margin-bottom: 14px;}
.verdict.ok {background: #eef6e8; border-color: #9cc58a; color: #24421a;}
.verdict.warn {background: #fff4de; border-color: #e0ad55; color: #5c3f07;}
.verdict.bad {background: #fdecea; border-color: #e3a19a; color: #6b1d14;}
.v-label {font-size: .75rem; text-transform: uppercase; letter-spacing: .07em; opacity: .85;}
.v-main {font-size: 1.7rem; font-weight: 700; line-height: 1.25;}
</style>
<div class="hero">
  <h1>☕ Klasifikasi Asal Kopi Arabika Single Origin</h1>
  <p>Unggah foto biji kopi sangrai, lalu model memperkirakan asal geografisnya: Aceh, Sidikalang, atau Toraja.</p>
  <div class="chips">
    <span class="chip">Model: ResNet-50 (fine-tuned)</span>
    <span class="chip">Akurasi uji hold-out 95,74%</span>
    <span class="chip">Validasi silang 5-fold 95,45%</span>
  </div>
</div>
""", unsafe_allow_html=True)

try:
    model = load_model()
    reference = load_reference()
except Exception as e:  # tampilkan pesan yang jelas bila file model belum lengkap
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

EXAMPLES = sorted(glob.glob(os.path.join(HERE, "examples", "*.jpg")))

left, right = st.columns(2, gap="large")

with left:
    st.subheader("Foto biji kopi")
    # yang dipakai selalu sumber foto yang terakhir dipilih pengguna
    def use(mode, value=None):
        st.session_state["mode"], st.session_state["example"] = mode, value

    uploaded = st.file_uploader("Unggah foto (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"],
                                key="upload", on_change=use, args=("upload",))
    shot = None
    if st.toggle("Ambil foto dengan kamera"):  # kamera baru diminta izinnya setelah toggle aktif
        shot = st.camera_input("Ambil foto", key="camera", on_change=use, args=("camera",))

    st.caption("Atau coba salah satu contoh foto:")
    cols = st.columns(3)
    for i, path in enumerate(EXAMPLES):
        name = os.path.splitext(os.path.basename(path))[0]
        with cols[i % 3]:
            st.image(thumbnail(path), width="stretch")
            st.button(name.replace("_", " ").title(), key=name, width="stretch",
                      on_click=use, args=("example", path))

    mode = st.session_state.get("mode")
    source = {"upload": uploaded, "camera": shot, "example": st.session_state.get("example")}.get(mode)
    if source is None:  # misalnya unggahan dihapus: pakai sumber lain yang masih ada
        source = uploaded or shot

    if source is not None:
        image = Image.open(source)
        st.image(ImageOps.exif_transpose(image), caption="Foto yang dianalisis", width=360)

with right:
    st.subheader("Hasil prediksi")
    if source is None:
        st.info("Unggah foto, ambil dengan kamera, atau klik salah satu tombol contoh foto.")
    else:
        with st.spinner("Menganalisis…"):
            img224 = standardize(image)
            probs, cam, emb = predict_with_gradcam(model, img224)
            ood = ood_score(emb, reference)
        top = int(np.argmax(probs))
        conf = float(probs[top])
        if ood > OOD_REJECT:
            st.markdown("<div class='verdict bad'><div class='v-label'>Foto tidak dikenali</div>"
                        "<div class='v-main'>Bukan foto biji kopi sangrai</div>"
                        "<div>Foto ini terlalu berbeda dari 330 foto biji kopi yang dipakai saat training, "
                        "jadi asalnya tidak ditebak. Model hanya mengenal biji kopi sangrai Aceh, Sidikalang, "
                        "dan Toraja yang difoto dari atas di latar putih polos.</div></div>", unsafe_allow_html=True)
            st.caption(f"Skor ketidakmiripan dengan data latih: {dec(ood)} (batas {dec(OOD_REJECT)})")
        elif ood > OOD_WARN:
            st.markdown(f"<div class='verdict warn'><div class='v-label'>Prediksi asal (foto kurang mirip data latih)</div>"
                        f"<div class='v-main'>{LABELS[CLASSES[top]]}</div>"
                        f"<div>Keyakinan model {pct(conf)}, tetapi foto ini cukup berbeda dari foto latih "
                        f"(skor {dec(ood)}). Untuk hasil yang lebih bisa dipercaya, foto biji kopi dari atas "
                        f"di latar putih polos.</div></div>", unsafe_allow_html=True)
        elif conf >= CONF_THRESHOLD:
            st.markdown(f"<div class='verdict ok'><div class='v-label'>Prediksi asal</div>"
                        f"<div class='v-main'>{LABELS[CLASSES[top]]}</div>"
                        f"<div>Keyakinan model {pct(conf)}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='verdict warn'><div class='v-label'>Prediksi asal (perlu dicek)</div>"
                        f"<div class='v-main'>{LABELS[CLASSES[top]]}</div>"
                        f"<div>Keyakinan hanya {pct(conf)}. Hasil di bawah {pct(CONF_THRESHOLD, 0)} sebaiknya "
                        f"diperiksa manual atau difoto ulang dengan latar putih.</div></div>", unsafe_allow_html=True)

        if ood <= OOD_REJECT:  # probabilitas dan Grad-CAM hanya bermakna untuk foto biji kopi
            st.markdown("**Probabilitas tiap asal**")
            for i in np.argsort(probs)[::-1]:
                st.progress(float(probs[i]), text=f"{LABELS[CLASSES[i]]}: {pct(float(probs[i]))}")

            st.markdown("**Grad-CAM**: area foto yang paling memengaruhi prediksi (merah = paling berpengaruh)")
            st.image(overlay(img224, cam), width="stretch")

with st.expander("Tentang model & tips penggunaan"):
    st.markdown("""
- Arsitektur **ResNet-50** dengan *transfer learning* dua tahap (feature extraction, lalu fine-tuning blok `conv5`), dilatih pada 330 foto biji kopi hasil pemotretan mandiri.
- ResNet-50 dipilih setelah dibandingkan dengan DenseNet-121 lewat validasi silang 5-fold: akurasi **95,45% vs 92,42%** (uji McNemar p = 0,041).
- Foto diproses sama seperti saat training: koreksi orientasi EXIF, sisi terpanjang 512 px, lalu 224 × 224 piksel.

- Foto yang terlalu berbeda dari foto latih (misalnya wajah, ruangan, atau gambar lain) ditolak. Caranya: embedding foto dibandingkan dengan embedding 330 foto kopi dataset, dan jika jaraknya di atas batas, asal tidak ditebak.

**Tips:** gunakan latar putih polos dan cahaya merata. Model hanya mengenal tiga asal, jadi kopi dari daerah lain tetap akan dipetakan ke salah satunya. Prediksi dengan keyakinan di bawah 80% sebaiknya diperiksa ulang.
""")

st.caption("IS794 Deep Learning · Kelompok 2 Deep Learning C · Universitas Multimedia Nusantara")
