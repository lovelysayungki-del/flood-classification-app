
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Klasifikasi Tingkat Banjir",
    page_icon="🌊",
    layout="centered",
)


# ============================================================
# 2. PATH DAN KONFIGURASI MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_PATH = OUTPUT_DIR / "best_flood_model.keras"
MODEL_NAME_PATH = OUTPUT_DIR / "best_model_name.txt"
CONFIG_PATH = OUTPUT_DIR / "deploy_config.json"


# Periksa keberadaan file konfigurasi
if not CONFIG_PATH.exists():
    st.error("File deploy_config.json tidak ditemukan.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(
        "File best_flood_model.keras tidak ditemukan. "
        "Pastikan file berada di folder outputs."
    )
    st.stop()

if not MODEL_NAME_PATH.exists():
    st.error("File best_model_name.txt tidak ditemukan.")
    st.stop()


# Membaca konfigurasi deployment
try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        deploy_config = json.load(f)

    MODEL_NAME = deploy_config["model_name"]
    IMAGE_SIZE = tuple(deploy_config["image_size"])
    THRESHOLD = float(deploy_config["threshold"])

    saved_model_name = MODEL_NAME_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if saved_model_name != MODEL_NAME:
        st.error(
            "Nama model pada best_model_name.txt "
            "tidak sesuai dengan deploy_config.json."
        )
        st.stop()

    if MODEL_NAME not in [
        "ResNet50",
        "EfficientNetB0",
        "MobileNetV2"
    ]:
        st.error(f"Model tidak dikenal: {MODEL_NAME}")
        st.stop()

    if not 0 < THRESHOLD < 1:
        st.error("Nilai threshold tidak valid.")
        st.stop()

except Exception as error:
    st.error(f"Gagal membaca konfigurasi model: {error}")
    st.stop()


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #e0f2fe 0%,
            #f0fdf4 100%
        );
    }

    .main-title {
        color: #0369a1;
        font-weight: 800;
    }

    .card-container {
        background-color: white;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #bae6fd;
        margin-bottom: 20px;
    }

    .stButton>button {
        background-color: #0284c7;
        color: white;
        font-weight: 700;
        border-radius: 10px;
        padding: 10px 20px;
        transition: all 0.2s ease-in-out;
    }

    .stButton>button:hover {
        background-color: #0369a1;
        box-shadow: 0 4px 10px rgba(2, 132, 199, 0.3);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. HEADER APLIKASI
# ============================================================

col_title, col_gif = st.columns(
    [3, 1],
    vertical_alignment="center"
)

with col_title:

    st.title("🌊 Klasifikasi Tingkat Keparahan Banjir")

    st.write(
        "Unggah foto kondisi banjir dan isi informasi lokasi "
        "pengambilan gambar. Model **"
        + MODEL_NAME
        + "** akan memprediksi tingkat keparahan sebagai "
        "**Ringan** atau **Berat**."
    )

with col_gif:

    st.image(
        "https://media.giphy.com/media/3oKIPnAiaMCws8nOsE/giphy.gif",
        width=110
    )


st.caption(
    "Prototipe akademik. Prediksi gambar bukan pengukuran "
    "kedalaman air dan tidak menggantikan laporan lapangan "
    "atau arahan resmi pemerintah."
)


# ============================================================
# 5. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


try:

    model = load_model(str(MODEL_PATH))

except Exception as error:

    st.error(f"Model gagal dimuat: {error}")
    st.stop()


# Informasi model
st.success(f"Model aktif: {MODEL_NAME}")

st.divider()


# ============================================================
# 6. FORM INPUT LOKASI DAN UPLOAD FOTO
# ============================================================

col1, col2 = st.columns(2, gap="medium")


with col1:

    st.subheader("1. 📍 Lokasi Kejadian")

    city_name = st.text_input(
        "Kota / Kabupaten *",
        placeholder="Contoh: Depok, Yogyakarta, Makassar",
        help="Kolom teks bebas lokasi kejadian."
    )

    province_name = st.text_input(
        "Provinsi (opsional)",
        placeholder="Contoh: Jawa Barat"
    )

    area_name = st.text_input(
        "Detail lokasi (opsional)",
        placeholder="Contoh: Kecamatan Beji, Jl. Margonda"
    )


with col2:

    st.subheader("2. 📸 Unggah Foto")

    uploaded_file = st.file_uploader(
        "Pilih gambar banjir",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp",
            "bmp"
        ]
    )


# ============================================================
# 7. PREPROCESSING GAMBAR
# ============================================================

def prepare_image(pil_image):

    image = pil_image.convert("RGB").resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Preprocessing berdasarkan arsitektur model
    if MODEL_NAME == "ResNet50":

        image_array = (
            tf.keras.applications.resnet50.preprocess_input(
                image_array
            )
        )

    elif MODEL_NAME == "MobileNetV2":

        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array
            )
        )

    elif MODEL_NAME == "EfficientNetB0":

        # EfficientNetB0 Keras memiliki preprocessing
        # internal pada model (Rescaling).
        pass

    return np.expand_dims(
        image_array,
        axis=0
    )


# ============================================================
# 8. PREVIEW GAMBAR
# ============================================================

pil_image = None

if uploaded_file is not None:

    try:

        pil_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            pil_image,
            caption="Pratinjau Foto yang akan dianalisis",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"File gambar tidak dapat dibuka: {error}"
        )

        st.stop()


# ============================================================
# 9. PREDIKSI TINGKAT BANJIR
# ============================================================

st.divider()


if st.button(
    "🚀 Jalankan Prediksi Tingkat Banjir",
    type="primary",
    use_container_width=True
):

    if uploaded_file is None:

        st.error(
            "Silakan unggah foto banjir terlebih dahulu."
        )

        st.stop()


    if not city_name or not city_name.strip():

        st.error(
            "Masukkan nama kota / kabupaten terlebih dahulu."
        )

        st.stop()


    try:

        # Preprocessing gambar
        input_array = prepare_image(pil_image)


        # Prediksi model
        output = np.asarray(
            model.predict(
                input_array,
                verbose=0
            )
        ).reshape(-1)


        if output.size != 1:

            st.error(
                "Output model tidak sesuai dengan klasifikasi biner."
            )

            st.stop()


        # Mengambil probabilitas kelas Berat
        probability_heavy = float(
            np.clip(output[0], 0.0, 1.0)
        )


        # Menggunakan threshold hasil tuning notebook
        predicted_class = (
            "Berat"
            if probability_heavy >= THRESHOLD
            else "Ringan"
        )


        # Menghitung confidence kelas terpilih
        confidence = (
            probability_heavy
            if predicted_class == "Berat"
            else 1.0 - probability_heavy
        )


        # ====================================================
        # 10. INFORMASI LOKASI
        # ====================================================

        location_parts = [
            city_name.strip()
        ]

        if province_name.strip():

            location_parts.append(
                province_name.strip()
            )

        if area_name.strip():

            location_parts.append(
                area_name.strip()
            )

        full_location = ", ".join(location_parts)


        # ====================================================
        # 11. HASIL ANALISIS
        # ====================================================

        st.subheader("3. 📊 Hasil Analisis")

        st.markdown(
            f"**Lokasi yang dilaporkan:** {full_location}"
        )

        st.markdown(
            f"**Nama file:** {uploaded_file.name}"
        )

        st.markdown(
            f"**Model yang digunakan:** {MODEL_NAME}"
        )


        # Menampilkan hasil klasifikasi
        if predicted_class == "Berat":

            st.error(
                "Prediksi tingkat banjir: **BERAT** 🚨"
            )

        else:

            st.success(
                "Prediksi tingkat banjir: **RINGAN** ✅"
            )


        # Persentase prediksi
        selected_label = (
            "Persentase Prediksi Berat"
            if predicted_class == "Berat"
            else "Persentase Prediksi Ringan"
        )

        st.metric(
            selected_label,
            f"{confidence * 100:.1f}%"
        )

        st.progress(
            float(confidence)
        )


        # Informasi debugging dan transparansi
        with st.expander("Detail Prediksi Model"):

            st.write(
                "Probabilitas kelas Berat:",
                f"{probability_heavy * 100:.2f}%"
            )

            st.write(
                "Probabilitas kelas Ringan:",
                f"{(1 - probability_heavy) * 100:.2f}%"
            )

            st.write(
                "Threshold:",
                THRESHOLD
            )

            st.write(
                "Ukuran gambar:",
                IMAGE_SIZE
            )


        st.caption(
            "Persentase merupakan skor keluaran model, bukan "
            "jaminan akurasi di lokasi dan belum tentu merupakan "
            "probabilitas yang terkalibrasi."
        )


        if confidence < 0.60:

            st.warning(
                "Skor model untuk kelas terpilih masih rendah. "
                "Minta petugas atau pihak berwenang memeriksa "
                "kondisi sebenarnya sebelum mengambil keputusan."
            )


        # ====================================================
        # 12. SARAN TINDAK LANJUT
        # ====================================================

        st.subheader("💡 Saran Tindak Lanjut")


        if predicted_class == "Berat":

            st.error(
                f"**Prioritas pemeriksaan: {full_location}.** "
                "Hasil ini dapat dijadikan indikasi awal untuk "
                "segera memverifikasi kondisi lapangan. Pemerintah "
                "daerah dan petugas kebencanaan terkait disarankan "
                "menindaklanjuti laporan ini dengan pengecekan "
                "langsung, pemantauan ketinggian dan arus air, "
                "penyampaian informasi kepada warga, serta "
                "pertimbangan bantuan atau evakuasi sesuai hasil "
                "asesmen resmi."
            )

        else:

            st.info(
                f"**Pemantauan lokasi: {full_location}.** "
                "Walaupun model memprediksi banjir ringan, petugas "
                "dan warga tetap perlu memantau perubahan kondisi, "
                "saluran air, dan informasi cuaca. Pemerintah "
                "setempat dapat mencatat laporan ini dan melakukan "
                "pemeriksaan jika terdapat laporan warga atau "
                "kondisi lapangan memburuk."
            )


        # ====================================================
        # 13. PERINGATAN
        # ====================================================

        st.warning(
            "⚠️ Jangan menentukan evakuasi atau menyimpulkan "
            "lokasi aman hanya dari prediksi aplikasi. Ikuti "
            "arahan BPBD, pemerintah setempat, dan layanan darurat. "
            "Lokasi pada hasil adalah lokasi yang dimasukkan "
            "pengguna, bukan lokasi yang dideteksi otomatis dari foto."
        )


    except Exception as error:

        st.error(
            f"Gagal memproses gambar: {error}"
        )
