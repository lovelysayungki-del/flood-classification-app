import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Flood Severity Classifier",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. PATH DAN KONFIGURASI MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "deploy_config.json"

HF_MODEL_REPO = "lovelysayungki/flood-classification-model"
MODEL_FILENAME = "best_flood_model.keras"


if not CONFIG_PATH.exists():
    st.error("File `deploy_config.json` tidak ditemukan di root project.")
    st.stop()

try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        deploy_config = json.load(f)

    MODEL_NAME = deploy_config["model_name"]
    IMAGE_SIZE = tuple(deploy_config["image_size"])
    THRESHOLD = float(deploy_config["threshold"])

    if MODEL_NAME not in ["ResNet50", "EfficientNetB0", "MobileNetV2"]:
        st.error(f"Model tidak dikenal: {MODEL_NAME}")
        st.stop()

    if not 0 < THRESHOLD < 1:
        st.error("Nilai threshold tidak valid.")
        st.stop()

except Exception as error:
    st.error(f"Gagal membaca konfigurasi model: {error}")
    st.stop()


# ============================================================
# 3. CUSTOM STYLING — modern dashboard look
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(160deg, #0c1929 0%, #0f2744 40%, #0a1628 100%);
        color: #e2e8f0;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .hero-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.15) 0%, rgba(6, 182, 212, 0.08) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 20px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(12px);
    }

    .metric-card {
        background: linear-gradient(145deg, rgba(30, 58, 95, 0.7) 0%, rgba(15, 39, 68, 0.9) 100%);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(14, 165, 233, 0.15);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.25rem 0;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }

    .result-card {
        background: linear-gradient(145deg, rgba(30, 58, 95, 0.6) 0%, rgba(15, 39, 68, 0.85) 100%);
        border-radius: 16px;
        padding: 1rem;
        border: 1px solid rgba(148, 163, 184, 0.15);
        height: 100%;
        transition: border-color 0.2s ease;
    }
    .result-card.berat {
        border-color: rgba(239, 68, 68, 0.45);
        box-shadow: 0 0 20px rgba(239, 68, 68, 0.08);
    }
    .result-card.ringan {
        border-color: rgba(34, 197, 94, 0.4);
        box-shadow: 0 0 20px rgba(34, 197, 94, 0.06);
    }

    .badge {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.03em;
    }
    .badge-berat {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
    }
    .badge-ringan {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        color: white;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%) !important;
        color: white !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.7rem 1.5rem !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.35) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #38bdf8 0%, #0ea5e9 100%) !important;
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.5) !important;
        transform: translateY(-1px);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1628 0%, #0f2744 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.12);
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #cbd5e1;
    }

    [data-testid="stFileUploader"] {
        background: rgba(15, 39, 68, 0.5);
        border-radius: 14px;
        padding: 0.5rem;
        border: 1px dashed rgba(56, 189, 248, 0.3);
    }

    .stTextInput > div > div > input {
        background: rgba(15, 39, 68, 0.6) !important;
        border: 1px solid rgba(56, 189, 248, 0.2) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    .stProgress > div > div > div {
        background: linear-gradient(90deg, #0ea5e9, #22d3ee) !important;
    }

    hr {
        border-color: rgba(56, 189, 248, 0.15) !important;
    }

    .stCaption, [data-testid="stCaption"] {
        color: #64748b !important;
    }

    [data-testid="stExpander"] {
        background: rgba(15, 39, 68, 0.4);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 12px;
    }

    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(15, 39, 68, 0.5);
        border-radius: 10px;
        color: #94a3b8;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0ea5e9, #0284c7) !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. SIDEBAR — info model & panduan
# ============================================================

with st.sidebar:
    st.markdown("### 🌊 Flood Classifier")
    st.markdown("---")
    st.markdown("**Model aktif**")
    st.markdown(
        f"""
        <div style="background:rgba(14,165,233,0.12);border:1px solid rgba(14,165,233,0.3);
        border-radius:12px;padding:0.9rem 1rem;margin-bottom:1rem;">
            <div style="font-size:1.25rem;font-weight:800;color:#38bdf8;">{MODEL_NAME}</div>
            <div style="font-size:0.8rem;color:#94a3b8;margin-top:0.3rem;">
                Threshold: <b style="color:#e2e8f0;">{THRESHOLD:.2f}</b><br>
                Input size: <b style="color:#e2e8f0;">{IMAGE_SIZE[0]}×{IMAGE_SIZE[1]}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Cara pakai**")
    st.markdown(
        """
        1. Isi lokasi kejadian  
        2. Unggah **satu atau banyak** foto  
        3. Klik **Jalankan Prediksi**  
        4. Lihat hasil per-gambar + ringkasan  
        5. Unduh hasil (CSV) bila perlu  
        """
    )

    st.markdown("---")
    st.caption(
        "Prototipe akademik. Prediksi visual bukan pengukuran "
        "kedalaman air dan tidak menggantikan asesmen lapangan "
        "atau arahan resmi pemerintah / BPBD."
    )


# ============================================================
# 5. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    """Download model dari Hugging Face Hub lalu load."""
    model_path = hf_hub_download(
        repo_id=HF_MODEL_REPO,
        filename=MODEL_FILENAME,
        repo_type="model",
    )
    return tf.keras.models.load_model(model_path, compile=False)


try:
    with st.spinner("Memuat model dari Hugging Face… (pertama kali bisa lebih lama)"):
        model = load_model()
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()


# ============================================================
# 6. HEADER / HERO
# ============================================================

st.markdown(
    f"""
    <div class="hero-card">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;">
            <div>
                <h1 style="margin:0;font-size:1.85rem;font-weight:800;color:#f0f9ff;">
                    🌊 Klasifikasi Tingkat Keparahan Banjir
                </h1>
                <p style="margin:0.5rem 0 0;color:#94a3b8;font-size:0.95rem;max-width:620px;">
                    Unggah satu atau banyak foto kondisi banjir. Model <b style="color:#38bdf8;">{MODEL_NAME}</b>
                    akan memprediksi setiap gambar sebagai <b style="color:#22c55e;">Ringan</b> atau
                    <b style="color:#ef4444;">Berat</b> beserta skor keyakinan.
                </p>
            </div>
            <div style="text-align:center;">
                <img src="https://media.giphy.com/media/3oKIPnAiaMCws8nOsE/giphy.gif"
                     width="100" style="border-radius:14px;border:2px solid rgba(56,189,248,0.3);"/>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 7. PREPROCESSING
# ============================================================

def prepare_image(pil_image: Image.Image) -> np.ndarray:
    image = pil_image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32)

    if MODEL_NAME == "ResNet50":
        image_array = tf.keras.applications.resnet50.preprocess_input(image_array)
    elif MODEL_NAME == "MobileNetV2":
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
    elif MODEL_NAME == "EfficientNetB0":
        pass

    return np.expand_dims(image_array, axis=0)


def predict_one(pil_image: Image.Image) -> dict:
    input_array = prepare_image(pil_image)
    output = np.asarray(model.predict(input_array, verbose=0)).reshape(-1)

    if output.size != 1:
        raise ValueError("Output model tidak sesuai klasifikasi biner.")

    probability_heavy = float(np.clip(output[0], 0.0, 1.0))
    predicted_class = "Berat" if probability_heavy >= THRESHOLD else "Ringan"
    confidence = (
        probability_heavy if predicted_class == "Berat" else 1.0 - probability_heavy
    )

    return {
        "prediksi": predicted_class,
        "prob_berat": probability_heavy,
        "prob_ringan": 1.0 - probability_heavy,
        "confidence": confidence,
    }


# ============================================================
# 8. FORM INPUT
# ============================================================

st.markdown('<div class="section-title">📍 Informasi Lokasi & Upload Foto</div>', unsafe_allow_html=True)

col_loc, col_up = st.columns([1, 1.15], gap="large")

with col_loc:
    st.markdown("**Lokasi kejadian**")
    city_name = st.text_input(
        "Kota / Kabupaten *",
        placeholder="Contoh: Depok, Yogyakarta, Makassar",
        help="Wajib diisi.",
    )
    province_name = st.text_input(
        "Provinsi (opsional)",
        placeholder="Contoh: Jawa Barat",
    )
    area_name = st.text_input(
        "Detail lokasi (opsional)",
        placeholder="Contoh: Kecamatan Beji, Jl. Margonda",
    )

with col_up:
    st.markdown("**Unggah foto (bisa banyak sekaligus)**")
    uploaded_files = st.file_uploader(
        "Pilih satu atau beberapa gambar banjir",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        help="Anda bisa memilih banyak file sekaligus (Ctrl/Cmd + klik).",
    )

    if uploaded_files:
        st.caption(f"✅ {len(uploaded_files)} file siap dianalisis")


# ============================================================
# 9. PREVIEW GRID
# ============================================================

if uploaded_files:
    st.markdown("---")
    st.markdown(
        f'<div class="section-title">🖼️ Pratinjau ({len(uploaded_files)} gambar)</div>',
        unsafe_allow_html=True,
    )

    n_preview = min(len(uploaded_files), 8)
    preview_cols = st.columns(min(n_preview, 4))

    for idx, uf in enumerate(uploaded_files[:n_preview]):
        with preview_cols[idx % len(preview_cols)]:
            try:
                img = Image.open(uf).convert("RGB")
                st.image(
                    img,
                    caption=uf.name[:28] + ("…" if len(uf.name) > 28 else ""),
                    use_container_width=True,
                )
            except Exception:
                st.warning(f"Gagal membuka: {uf.name}")

    if len(uploaded_files) > n_preview:
        st.caption(f"+ {len(uploaded_files) - n_preview} gambar lainnya tidak ditampilkan di pratinjau.")


# ============================================================
# 10. PREDIKSI BATCH
# ============================================================

st.markdown("---")

run_btn = st.button(
    "🚀 Jalankan Prediksi Tingkat Banjir",
    type="primary",
    use_container_width=True,
)

if run_btn:
    if not uploaded_files:
        st.error("Silakan unggah minimal satu foto banjir terlebih dahulu.")
        st.stop()

    if not city_name or not city_name.strip():
        st.error("Masukkan nama kota / kabupaten terlebih dahulu.")
        st.stop()

    location_parts = [city_name.strip()]
    if province_name and province_name.strip():
        location_parts.append(province_name.strip())
    if area_name and area_name.strip():
        location_parts.append(area_name.strip())
    full_location = ", ".join(location_parts)

    results = []
    progress = st.progress(0.0, text="Memproses gambar…")
    status_text = st.empty()

    for i, uf in enumerate(uploaded_files):
        status_text.markdown(f"Memproses **{uf.name}** ({i + 1}/{len(uploaded_files)})…")
        try:
            pil_image = Image.open(uf).convert("RGB")
            pred = predict_one(pil_image)
            results.append(
                {
                    "nama_file": uf.name,
                    "lokasi": full_location,
                    "prediksi": pred["prediksi"],
                    "prob_berat_%": round(pred["prob_berat"] * 100, 2),
                    "prob_ringan_%": round(pred["prob_ringan"] * 100, 2),
                    "confidence_%": round(pred["confidence"] * 100, 2),
                    "threshold": THRESHOLD,
                    "model": MODEL_NAME,
                    "_pil": pil_image,
                    "_prob_berat": pred["prob_berat"],
                    "_confidence": pred["confidence"],
                }
            )
        except Exception as err:
            results.append(
                {
                    "nama_file": uf.name,
                    "lokasi": full_location,
                    "prediksi": "ERROR",
                    "prob_berat_%": None,
                    "prob_ringan_%": None,
                    "confidence_%": None,
                    "threshold": THRESHOLD,
                    "model": MODEL_NAME,
                    "_pil": None,
                    "_prob_berat": None,
                    "_confidence": None,
                    "_error": str(err),
                }
            )

        progress.progress((i + 1) / len(uploaded_files), text=f"Selesai {i + 1}/{len(uploaded_files)}")

    progress.empty()
    status_text.empty()

    # ---- Ringkasan metrik ----
    valid = [r for r in results if r["prediksi"] in ("Berat", "Ringan")]
    n_berat = sum(1 for r in valid if r["prediksi"] == "Berat")
    n_ringan = sum(1 for r in valid if r["prediksi"] == "Ringan")
    n_error = len(results) - len(valid)
    avg_conf = (
        float(np.mean([r["_confidence"] for r in valid])) * 100 if valid else 0.0
    )

    st.markdown(
        f'<div class="section-title">📊 Ringkasan Hasil — {full_location}</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Gambar</div>
                <div class="metric-value" style="color:#38bdf8;">{len(results)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Prediksi Berat</div>
                <div class="metric-value" style="color:#ef4444;">{n_berat}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Prediksi Ringan</div>
                <div class="metric-value" style="color:#22c55e;">{n_ringan}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Rata-rata Confidence</div>
                <div class="metric-value" style="color:#fbbf24;">{avg_conf:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if n_error:
        st.warning(f"{n_error} gambar gagal diproses.")

    # ---- Tabs: Kartu hasil | Tabel | Unduh ----
    tab_cards, tab_table, tab_advice = st.tabs(
        ["🗂️ Hasil per Gambar", "📋 Tabel Lengkap", "💡 Saran Tindak Lanjut"]
    )

    with tab_cards:
        st.markdown("")
        for row_start in range(0, len(results), 3):
            cols = st.columns(3)
            for j, r in enumerate(results[row_start : row_start + 3]):
                with cols[j]:
                    if r["prediksi"] == "ERROR":
                        st.markdown(
                            f"""
                            <div class="result-card">
                                <div style="font-weight:600;color:#f87171;margin-bottom:0.4rem;">
                                    ❌ {r['nama_file'][:32]}
                                </div>
                                <div style="color:#94a3b8;font-size:0.85rem;">
                                    Gagal: {r.get('_error', 'Unknown error')}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        continue

                    badge_class = "badge-berat" if r["prediksi"] == "Berat" else "badge-ringan"
                    card_class = "berat" if r["prediksi"] == "Berat" else "ringan"
                    icon = "🚨" if r["prediksi"] == "Berat" else "✅"
                    conf_pct = r["confidence_%"]

                    if r["_pil"] is not None:
                        st.image(r["_pil"], use_container_width=True)

                    st.markdown(
                        f"""
                        <div class="result-card {card_class}" style="margin-top:0.5rem;">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                                <span style="font-weight:600;font-size:0.85rem;color:#cbd5e1;">
                                    {r['nama_file'][:26]}{'…' if len(r['nama_file']) > 26 else ''}
                                </span>
                                <span class="badge {badge_class}">{icon} {r['prediksi']}</span>
                            </div>
                            <div style="font-size:0.8rem;color:#94a3b8;">
                                Confidence: <b style="color:#e2e8f0;">{conf_pct:.1f}%</b><br>
                                P(Berat): {r['prob_berat_%']:.1f}% &nbsp;|&nbsp; P(Ringan): {r['prob_ringan_%']:.1f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(float(r["_confidence"]))

    with tab_table:
        df = pd.DataFrame(
            [
                {
                    "No": i + 1,
                    "Nama File": r["nama_file"],
                    "Lokasi": r["lokasi"],
                    "Prediksi": r["prediksi"],
                    "P(Berat) %": r["prob_berat_%"],
                    "P(Ringan) %": r["prob_ringan_%"],
                    "Confidence %": r["confidence_%"],
                    "Threshold": r["threshold"],
                    "Model": r["model"],
                }
                for i, r in enumerate(results)
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="⬇️ Unduh Hasil (CSV)",
            data=csv_bytes,
            file_name=f"hasil_prediksi_banjir_{ts}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with tab_advice:
        st.markdown(f"**Lokasi yang dilaporkan:** {full_location}")
        st.markdown(f"**Model:** {MODEL_NAME} &nbsp;·&nbsp; **Threshold:** {THRESHOLD}")

        if n_berat > 0:
            st.error(
                f"**Prioritas pemeriksaan: {full_location}.** "
                f"Terdapat **{n_berat}** gambar yang diprediksi **Berat**. "
                "Gunakan ini sebagai indikasi awal untuk segera memverifikasi "
                "kondisi lapangan. Pemerintah daerah / BPBD disarankan menindaklanjuti "
                "dengan pengecekan langsung, pemantauan ketinggian & arus air, "
                "penyampaian informasi kepada warga, serta pertimbangan bantuan "
                "atau evakuasi sesuai asesmen resmi."
            )
        if n_ringan > 0 and n_berat == 0:
            st.info(
                f"**Pemantauan lokasi: {full_location}.** "
                f"Semua gambar yang berhasil diproses diprediksi **Ringan**. "
                "Tetap pantau perubahan kondisi, saluran air, dan informasi cuaca. "
                "Catat laporan ini dan lakukan pemeriksaan jika ada laporan warga "
                "atau kondisi memburuk."
            )
        if n_berat > 0 and n_ringan > 0:
            st.warning(
                f"Hasil campuran: **{n_berat} Berat** dan **{n_ringan} Ringan**. "
                "Beberapa titik di lokasi yang sama tampak lebih parah. "
                "Prioritaskan verifikasi area yang diprediksi Berat."
            )

        st.warning(
            "⚠️ Jangan menentukan evakuasi atau menyimpulkan lokasi aman "
            "hanya dari prediksi aplikasi. Ikuti arahan BPBD, pemerintah "
            "setempat, dan layanan darurat. Lokasi pada hasil adalah lokasi "
            "yang dimasukkan pengguna, bukan deteksi otomatis dari foto."
        )

        low_conf = [r for r in valid if r["_confidence"] < 0.60]
        if low_conf:
            st.warning(
                f"**{len(low_conf)}** gambar memiliki skor confidence di bawah 60%. "
                "Hasil tersebut kurang yakin — sebaiknya dicek ulang secara visual "
                "atau dengan data lapangan."
            )
