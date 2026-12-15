# NAMA: MUHAMMAD RIFA TUHFATUZZAKY
# NIM: 2608364
# DESKRIPSI: Antarmuka Web Mobile-Friendly untuk Klasifikasi Penyakit Daun Padi
# PERINTAH EKSEKUSI: streamlit run app_2.py

import os
import io
import streamlit as st
import streamlit.components.v1 as components
import onnxruntime as ort
import numpy as np
from PIL import Image, ImageOps

# 1. Konfigurasi tata letak halaman agar optimal pada layar perangkat seluler
st.set_page_config(
    page_title="Sistem Deteksi Penyakit Daun Padi",
    layout="centered"
)

# Inisialisasi state untuk tombol info pengembang, penyimpanan citra, & hasil prediksi
if "show_dev_info" not in st.session_state:
    st.session_state.show_dev_info = False
if "saved_image_bytes" not in st.session_state:
    st.session_state.saved_image_bytes = None
if "last_file_id" not in st.session_state:
    st.session_state.last_file_id = None
if "predictions" not in st.session_state:
    st.session_state.predictions = None

# Skrip tak terlihat (0px) untuk menjaga koneksi tab browser HP saat kamera terbuka
components.html(
    """
    <script>
    (function() {
        let wakeLock = null;
        async function requestWakeLock() {
            try {
                if ('wakeLock' in navigator) {
                    wakeLock = await navigator.wakeLock.request('screen');
                }
            } catch (err) {}
        }
        requestWakeLock();
        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') {
                requestWakeLock();
            }
        });
    })();
    </script>
    """,
    height=0,
    width=0
)

# 2. CSS Adaptif untuk Mode Terang (Light) & Mode Gelap (Dark) pada seluruh komponen
st.markdown("""
    <style>
    /* Ukuran font dasar mobile-friendly */
    html, body, [class*="css"] {
        font-size: 18px !important;
        color: var(--text-color);
    }

    /* Judul Utama & Subjudul */
    h1 {
        font-size: 28px !important;
        text-align: center;
        color: #43A047 !important;
    }
    h2, h3 {
        color: var(--text-color) !important;
    }

    /* Teks paragraf, label uploader, dan caption */
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: var(--text-color) !important;
    }

    /* Area File Uploader agar kontras di mode gelap & terang */
    [data-testid="stFileUploader"] section {
        background-color: var(--secondary-background-color) !important;
        border: 1.5px dashed rgba(128, 128, 128, 0.45) !important;
        border-radius: 10px;
    }
    [data-testid="stFileUploader"] section small,
    [data-testid="stFileUploader"] section span {
        color: var(--text-color) !important;
    }

    /* Tombol Utama (Primary) untuk Analisis Citra */
    div[data-testid="stButton"] button[kind="primary"] {
        width: 100%;
        height: 62px;
        font-size: 19px !important;
        font-weight: bold !important;
        background-color: #2E7D32 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background-color: #1B5E20 !important;
    }

    /* Tombol Sekunder (Secondary) di bagian bawah agar tidak mencolok */
    div[data-testid="stButton"] button[kind="secondary"] {
        width: 100%;
        height: 44px;
        font-size: 15px !important;
        font-weight: 500 !important;
        background-color: transparent !important;
        color: var(--text-color) !important;
        border: 1px solid rgba(128, 128, 128, 0.35) !important;
        border-radius: 8px;
        opacity: 0.8;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover {
        opacity: 1;
        border-color: #43A047 !important;
        background-color: var(--secondary-background-color) !important;
    }

    /* Kotak Ringkasan Hasil Diagnosis */
    .result-box {
        padding: 18px;
        border-radius: 10px;
        background-color: var(--secondary-background-color);
        border-left: 6px solid #43A047;
        border-top: 1px solid rgba(128, 128, 128, 0.25);
        border-right: 1px solid rgba(128, 128, 128, 0.25);
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .result-box h3 {
        margin-top: 0;
        color: #43A047 !important;
    }
    .result-box p {
        color: var(--text-color) !important;
    }

    /* Kotak Alert (st.info, st.success, st.warning) agar teks selalu terbaca */
    [data-testid="stAlert"] {
        color: var(--text-color) !important;
        border-radius: 10px;
    }
    [data-testid="stAlert"] p {
        color: var(--text-color) !important;
    }

    /* Kontainer Border (st.container(border=True)) untuk Profil Pengembang */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--secondary-background-color) !important;
        border-color: rgba(128, 128, 128, 0.3) !important;
        border-radius: 10px !important;
    }

    /* Tipografi di dalam Kartu Profil Pengembang */
    .dev-title {
        margin-top: 0;
        margin-bottom: 12px;
        font-size: 17px !important;
        font-weight: 600;
        text-align: center;
        color: var(--text-color) !important;
    }
    .dev-item {
        margin-bottom: 8px;
        font-size: 15px !important;
        color: var(--text-color) !important;
        line-height: 1.4;
    }
    .dev-label {
        font-weight: 600;
        opacity: 0.75;
        color: var(--text-color) !important;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Memuat sesi inferensi ONNX Runtime dan menyimpannya dalam cache memori
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_onnx_session():
    """Memuat berkas model ONNX dari folder yang sama dengan skrip ini."""
    model_path = os.path.join(BASE_DIR, "model_padi.onnx")
    return ort.InferenceSession(model_path)

session = load_onnx_session()
input_name = session.get_inputs()[0].name

# 4. Daftar kelas penyakit (urutan alfabetis harus identik dengan saat pelatihan model)
CLASS_NAMES = ["BrownSpot", "Healthy", "Hispa", "LeafBlast"]

# Basis pengetahuan gejala klinis dan rekomendasi penanganan agronomis
DISEASE_INFO = {
    "BrownSpot": {
        "local_name": "Bercak Cokelat (Brown Spot)",
        "status": "infected",
        "symptoms": (
            "Muncul bercak-bercak berbentuk bulat atau lonjong berwarna cokelat tua "
            "yang tersebar merata pada permukaan helai daun."
        ),
        "recommendations": (
            "1. Penyakit ini umumnya dipicu oleh kekurangan unsur hara Kalium (K). "
            "Tambahkan pupuk KCl sesuai dosis anjuran.\n"
            "2. Perbaiki manajemen pengairan sawah agar tanaman tidak mengalami stres kekeringan.\n"
            "3. Gunakan benih sehat pada musim tanam berikutnya dan aplikasikan fungisida "
            "berbahan aktif mankozeb apabila serangan meluas."
        )
    },
    "Healthy": {
        "local_name": "Daun Padi Sehat",
        "status": "healthy",
        "symptoms": (
            "Permukaan daun berwarna hijau segar secara merata, tidak ditemukan bercak "
            "infeksi jamur maupun bekas kikisan hama."
        ),
        "recommendations": (
            "1. Kondisi tanaman padi terpantau sehat. Pertahankan jadwal pemupukan berimbang (NPK).\n"
            "2. Lakukan pemantauan rutin setiap minggu di area pematang sawah untuk mendeteksi "
            "gejala hama atau penyakit sejak dini.\n"
            "3. Jaga kebersihan saluran irigasi serta kendalikan gulma di sekitar petakan sawah."
        )
    },
    "Hispa": {
        "local_name": "Hama Hispa Padi (Kumbang Duri)",
        "status": "infected",
        "symptoms": (
            "Terlihat garis-garis putih memanjang menyerupai goresan transparan akibat "
            "lapisan hijau daun dikikis oleh kumbang kecil berduri atau larvanya."
        ),
        "recommendations": (
            "1. Pangkas dan musnahkan bagian ujung daun padi yang terinfeksi larva hispa "
            "guna mencegah penyebaran ke rumpun lain.\n"
            "2. Bersihkan gulma dan rumput liar di pematang sawah yang menjadi inang persembunyian hama.\n"
            "3. Apabila populasi hama melampaui ambang kendali, aplikasikan insektisida sesuai "
            "rekomendasi penyuluh pertanian Kecamatan Pagerageung."
        )
    },
    "LeafBlast": {
        "local_name": "Penyakit Blas Daun (Leaf Blast)",
        "status": "infected",
        "symptoms": (
            "Muncul bercak cokelat berbentuk belah ketupat (menyerupai mata) dengan bagian "
            "tengah berwarna abu-abu keputihan pada permukaan daun."
        ),
        "recommendations": (
            "1. Kurangi pemberian pupuk Urea (Nitrogen) dosis tinggi karena memicu jaringan daun "
            "menjadi lunak dan rentan terhadap infeksi jamur blas.\n"
            "2. Atur jarak tanam (misalnya sistem jajar legowo) untuk memperlancar sirkulasi udara "
            "dan menurunkan kelembapan mikro di sekitar rumpun padi.\n"
            "3. Aplikasikan fungisida berbahan aktif trisiklazol atau isoprotiolan sesuai anjuran."
        )
    }
}

# 5. Antarmuka utama pengguna
st.title("Sistem Deteksi Penyakit Daun Padi")
st.write("Tekan tombol di bawah untuk memotret daun padi menggunakan kamera HP atau memilih foto dari galeri.")

uploaded_image = st.file_uploader(
    "Pilih Kamera atau Galeri (format JPG, JPEG, atau PNG)",
    type=["jpg", "jpeg", "png"],
    key="uploader_daun"
)

# Simpan data gambar ke session_state agar tahan terhadap rerun halaman
if uploaded_image is not None:
    file_id = f"{uploaded_image.name}_{uploaded_image.size}"
    if st.session_state.last_file_id != file_id:
        st.session_state.saved_image_bytes = uploaded_image.getvalue()
        st.session_state.last_file_id = file_id
        st.session_state.predictions = None  # Reset hasil lama jika gambar diganti
elif uploaded_image is None and "uploader_daun" in st.session_state and st.session_state.uploader_daun is None:
    # Reset hanya jika pengguna menekan tombol silang (X) untuk menghapus file
    st.session_state.saved_image_bytes = None
    st.session_state.last_file_id = None
    st.session_state.predictions = None

# 6. Prapemrosesan citra, inferensi model ONNX, dan penyajian hasil diagnosis
if st.session_state.saved_image_bytes is not None:
    raw_image = Image.open(io.BytesIO(st.session_state.saved_image_bytes))
    oriented_image = ImageOps.exif_transpose(raw_image)
    image = oriented_image.convert("RGB")
    
    st.image(image, caption="Citra Daun Padi yang Diuji", use_container_width=True)

    # Jalankan inferensi hanya saat tombol ditekan dan simpan hasilnya ke session_state
    if st.button("ANALISIS CITRA DAUN", type="primary"):
        with st.spinner("Sedang memproses citra menggunakan model CNN..."):
            resized_image = image.resize((224, 224))
            image_array = np.array(resized_image, dtype=np.float32) / 255.0
            input_tensor = np.expand_dims(image_array, axis=0)

            st.session_state.predictions = session.run(None, {input_name: input_tensor})[0][0]

    # Tampilkan hasil diagnosis selama data prediksi masih tersimpan di session_state
    if st.session_state.predictions is not None:
        predictions = st.session_state.predictions
        top_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[top_index]
        confidence_score = float(predictions[top_index]) * 100.0
        disease_detail = DISEASE_INFO[predicted_class]

        # Menampilkan ringkasan hasil diagnosis utama
        st.markdown(f"""
        <div class="result-box">
            <h3>Hasil Diagnosis: {disease_detail['local_name']}</h3>
            <p style="font-size:19px; margin-bottom:5px;"><b>Kategori Model:</b> {predicted_class}</p>
            <p style="font-size:19px; margin-bottom:0;"><b>Tingkat Keyakinan:</b> {confidence_score:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

        if confidence_score < 60.0:
            st.warning(
                "Peringatan: Tingkat keyakinan prediksi berada di bawah 60%. "
                "Disarankan mengambil ulang foto daun dari jarak lebih dekat dengan pencahayaan yang terang."
            )

        st.subheader("Distribusi Probabilitas Prediksi")
        score_distribution = {
            CLASS_NAMES[i]: float(predictions[i]) * 100.0 for i in range(len(CLASS_NAMES))
        }
        st.bar_chart(score_distribution, color="#43A047")

        st.subheader("Identifikasi Gejala")
        st.write(disease_detail["symptoms"])

        st.subheader("Rekomendasi Penanganan")
        if disease_detail["status"] == "healthy":
            st.success(disease_detail["recommendations"])
        else:
            st.info(disease_detail["recommendations"])

# 7. Bagian Footer: Tombol & Informasi Pengembang (Posisi di bawah & tidak mencolok)
st.markdown("---")
label_tombol = (
    "Sembunyikan Info Pengembang"
    if st.session_state.show_dev_info
    else "Tentang Pengembang"
)
if st.button(label_tombol, key="btn_dev_info", type="secondary"):
    st.session_state.show_dev_info = not st.session_state.show_dev_info
    st.rerun()

if st.session_state.show_dev_info:
    with st.container(border=True):
        st.markdown('<p class="dev-title">Informasi Pengembang</p>', unsafe_allow_html=True)

        col_foto, col_bio = st.columns([1, 2.3])
        with col_foto:
            foto_path = os.path.join(BASE_DIR, "foto_pengembang.jpg")
            if os.path.exists(foto_path):
                foto_dev = ImageOps.exif_transpose(Image.open(foto_path))
                st.image(foto_dev, use_container_width=True)
            else:
                st.caption("Foto belum tersedia (`foto_pengembang.jpg`)")

        with col_bio:
            st.markdown(
                """
                <div class="dev-item"><span class="dev-label">Nama Pengembang:</span><br>Muhammad Rifa Tuhfatuzzaky</div>
                <div class="dev-item"><span class="dev-label">NIM:</span> 2608364</div>
                <div class="dev-item"><span class="dev-label">Mata Kuliah:</span><br>Algoritma dan Pemrograman</div>
                <div class="dev-item"><span class="dev-label">Dosen Pembimbing:</span><br>Dr. Selly Feranie, M.Si.</div>
                <div class="dev-item"><span class="dev-label">Asdos Pembimbing:</span><br>Lathifa Nur Ramadhania, S.T., M.Sc.</div>
                """,
                unsafe_allow_html=True
            )
