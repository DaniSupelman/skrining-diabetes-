from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from predictor import ArtifactError, load_artifacts, predict_one


st.set_page_config(
    page_title="Skrining Diabetes | BRFSS 2021",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

# Mapping labels are presentation-only. Values sent to the model stay numeric
# and follow the feature codes used by the BRFSS 2021-derived training dataset.
BINARY_LABELS = {
    "HighBP": "Tekanan darah tinggi pernah diberitahukan tenaga kesehatan",
    "HighChol": "Kolesterol tinggi pernah diberitahukan tenaga kesehatan",
    "CholCheck": "Pernah melakukan pemeriksaan kolesterol dalam 5 tahun terakhir",
    "Smoker": "Pernah merokok sedikitnya 100 batang seumur hidup",
    "Stroke": "Pernah mengalami stroke menurut laporan responden",
    "HeartDiseaseorAttack": "Riwayat penyakit jantung koroner atau serangan jantung",
    "PhysActivity": "Melakukan aktivitas fisik di luar pekerjaan dalam 30 hari terakhir",
    "Fruits": "Mengonsumsi buah setidaknya sekali sehari",
    "Veggies": "Mengonsumsi sayuran setidaknya sekali sehari",
    "HvyAlcoholConsump": "Termasuk kategori konsumsi alkohol berat pada dataset",
    "AnyHealthcare": "Memiliki jaminan atau cakupan layanan kesehatan",
    "NoDocbcCost": "Pernah tidak dapat menemui dokter karena biaya dalam 12 bulan terakhir",
    "DiffWalk": "Mengalami kesulitan serius berjalan atau menaiki tangga",
}

AGE_LABELS = {
    1: "18–24 tahun", 2: "25–29 tahun", 3: "30–34 tahun",
    4: "35–39 tahun", 5: "40–44 tahun", 6: "45–49 tahun",
    7: "50–54 tahun", 8: "55–59 tahun", 9: "60–64 tahun",
    10: "65–69 tahun", 11: "70–74 tahun", 12: "75–79 tahun",
    13: "80 tahun atau lebih",
}

EDUCATION_LABELS = {
    1: "Tidak pernah sekolah / hanya taman kanak-kanak",
    2: "Kelas 1–8 (pendidikan dasar)",
    3: "Kelas 9–11 (sebagian pendidikan menengah)",
    4: "Lulus SMA / sederajat atau GED",
    5: "Perguruan tinggi 1–3 tahun / diploma atau sebagian kuliah",
    6: "Perguruan tinggi 4 tahun atau lebih",
}

INCOME_LABELS_2021 = {
    1: "Kurang dari US$10.000",
    2: "US$10.000 hingga kurang dari US$15.000",
    3: "US$15.000 hingga kurang dari US$20.000",
    4: "US$20.000 hingga kurang dari US$25.000",
    5: "US$25.000 hingga kurang dari US$35.000",
    6: "US$35.000 hingga kurang dari US$50.000",
    7: "US$50.000 hingga kurang dari US$75.000",
    8: "US$75.000 hingga kurang dari US$100.000",
    9: "US$100.000 hingga kurang dari US$150.000",
    10: "US$150.000 hingga kurang dari US$200.000",
    11: "US$200.000 atau lebih",
}

GEN_HEALTH_LABELS = {
    1: "Sangat baik (Excellent)",
    2: "Sangat bagus (Very good)",
    3: "Baik (Good)",
    4: "Cukup (Fair)",
    5: "Buruk (Poor)",
}

FEATURE_GROUPS = [
    (
        "1. Kondisi dan riwayat kesehatan",
        ["HighBP", "HighChol", "CholCheck", "BMI", "Stroke", "HeartDiseaseorAttack", "GenHlth", "DiffWalk"],
    ),
    (
        "2. Perilaku dan kebiasaan kesehatan",
        ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"],
    ),
    (
        "3. Kondisi kesehatan dan akses layanan",
        ["MentHlth", "PhysHlth", "AnyHealthcare", "NoDocbcCost"],
    ),
    (
        "4. Karakteristik demografis dan sosial ekonomi",
        ["Sex", "Age", "Education", "Income"],
    ),
]


@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def get_artifacts():
    return load_artifacts()


def _get_feature_options(metadata, feature):
    values = metadata.get("feature_options", {}).get(feature)
    if not isinstance(values, list) or not values:
        raise ValueError(f"Daftar pilihan untuk fitur {feature} tidak tersedia di metadata.")
    # Sort numeric values to make the interface predictable.
    return sorted(values, key=float)


def _format_feature_value(feature, value):
    code = int(value) if float(value).is_integer() else value
    if feature in BINARY_LABELS:
        meaning = "Ya" if int(value) == 1 else "Tidak"
        return f"{meaning} (kode {code})"
    if feature == "Sex":
        label = {0: "Perempuan", 1: "Laki-laki"}.get(int(value), f"Kategori {code}")
        return f"{label} (kode {code})"
    if feature == "Age":
        return f"{AGE_LABELS.get(int(value), 'Kelompok usia')} (kode {code})"
    if feature == "Education":
        return f"{EDUCATION_LABELS.get(int(value), 'Kategori pendidikan')} (kode {code})"
    if feature == "Income":
        return f"{INCOME_LABELS_2021.get(int(value), 'Kategori pendapatan')} (kode {code})"
    if feature == "GenHlth":
        return f"{GEN_HEALTH_LABELS.get(int(value), 'Kategori kesehatan umum')} (kode {code})"
    if feature in ("MentHlth", "PhysHlth"):
        return f"{code} hari"
    return str(code)


def _render_input(feature, metadata):
    options = _get_feature_options(metadata, feature)
    default = metadata.get("feature_defaults", {}).get(feature, options[0])
    try:
        default_index = min(range(len(options)), key=lambda index: abs(float(options[index]) - float(default)))
    except (TypeError, ValueError):
        default_index = 0

    if feature == "BMI":
        return float(
            st.number_input(
                "Indeks Massa Tubuh (BMI)",
                min_value=12.0,
                max_value=99.0,
                value=float(default),
                step=1.0,
                help="Masukkan nilai BMI. Rentang mengikuti nilai yang ditemukan pada dataset penelitian (12–99).",
            )
        )

    if feature in ("MentHlth", "PhysHlth"):
        label = "Jumlah hari kesehatan mental tidak baik dalam 30 hari terakhir" if feature == "MentHlth" else "Jumlah hari kesehatan fisik tidak baik dalam 30 hari terakhir"
        return int(
            st.number_input(
                label,
                min_value=0,
                max_value=30,
                value=int(float(default)),
                step=1,
                help="Masukkan jumlah hari, dengan rentang 0 sampai 30 hari.",
            )
        )

    if feature in BINARY_LABELS or feature == "Sex":
        label = BINARY_LABELS.get(feature, "Jenis kelamin sesuai pengkodean dataset")
    elif feature == "Age":
        label = "Kelompok usia"
    elif feature == "Education":
        label = "Tingkat pendidikan"
    elif feature == "Income":
        label = "Pendapatan rumah tangga tahunan (kategori BRFSS 2021)"
    elif feature == "GenHlth":
        label = "Penilaian kesehatan secara umum"
    else:
        label = feature

    selected = st.selectbox(
        label,
        options=options,
        index=default_index,
        format_func=lambda item: _format_feature_value(feature, item),
        key=f"input_{feature}",
    )
    return float(selected)


try:
    model, metadata = get_artifacts()
except ArtifactError as exc:
    st.error("Aplikasi belum dapat memuat model.")
    st.code(str(exc))
    st.info(
        "Pastikan file `best_diabetes_model.joblib` dan `model_metadata.json` berada "
        "dalam folder yang sama dengan `streamlit_app.py`."
    )
    st.stop()

features = metadata["features"]
class_mapping = metadata["class_mapping"]

st.title("Skrining Kesehatan Mandiri")
st.subheader("Klasifikasi Indikator Kesehatan terkait Diabetes Mellitus")
st.caption("Prototipe penelitian berbasis Machine Learning dan dataset BRFSS 2021")

st.warning(
    "**Penting:** aplikasi ini merupakan prototipe akademik. Hasil hanya berupa "
    "klasifikasi berdasarkan pola pada dataset, bukan diagnosis medis dan bukan "
    "prediksi pasti bahwa seseorang akan mengalami diabetes. Hasil tidak menggantikan "
    "pemeriksaan laboratorium atau konsultasi tenaga kesehatan."
)

with st.sidebar:
    st.header("Informasi Model")
    st.markdown(f"**Algoritma:** {metadata.get('best_model_name', 'SVM')} (kernel linear)")
    st.markdown(f"**Jumlah fitur:** {len(features)}")
    st.markdown("**Data:** BRFSS 2021 (dataset turunan Kaggle)")

    svm_metrics = next(
        (row for row in metadata.get("test_metrics", []) if row.get("Algoritma") == metadata.get("best_model_name")),
        {},
    )
    if svm_metrics:
        st.metric("Accuracy data uji", f"{float(svm_metrics.get('Accuracy', 0)) * 100:.2f}%")
        st.metric("Macro F1 data uji", f"{float(svm_metrics.get('Macro F1', 0)) * 100:.2f}%")

    st.error(
        "Keterbatasan penting: Recall kelas Prediabetes pada data uji model SVM "
        "hanya sekitar **0,27%**. Model sangat terbatas dalam mengenali kelas ini. "
        "Keluaran ‘Tidak Diabetes’ tidak boleh digunakan untuk menyingkirkan kemungkinan prediabetes."
    )
    st.caption("Model dipilih berdasarkan Macro F1 tertinggi pada eksperimen, bukan karena unggul pada seluruh metrik.")
    st.divider()
    st.markdown("**Penggunaan data**")
    st.caption("Aplikasi ini tidak menyediakan fitur penyimpanan riwayat isian. Jangan masukkan nama, alamat, nomor telepon, atau identitas pribadi.")

st.markdown(
    "Isi nilai indikator berdasarkan informasi yang diketahui. Kode kategori pada "
    "antarmuka mengikuti nilai fitur pada dataset pelatihan."
)

input_values = {}
with st.form("diabetes_screening_form", clear_on_submit=False):
    for group_title, group_features in FEATURE_GROUPS:
        active_features = [feature for feature in group_features if feature in features]
        if not active_features:
            continue
        st.markdown(f"#### {group_title}")
        cols = st.columns(2)
        for index, feature in enumerate(active_features):
            with cols[index % 2]:
                input_values[feature] = _render_input(feature, metadata)
        st.divider()

    submitted = st.form_submit_button("Proses Klasifikasi", type="primary", use_container_width=True)

if submitted:
    try:
        predicted_code = predict_one(model, metadata, input_values)
        predicted_label = class_mapping.get(str(predicted_code), f"Kelas {predicted_code}")
        st.session_state["last_prediction"] = {
            "code": predicted_code,
            "label": predicted_label,
            "input": input_values.copy(),
        }
    except Exception as exc:
        st.error(f"Prediksi tidak dapat dilakukan: {exc}")

result = st.session_state.get("last_prediction")
if result:
    st.markdown("---")
    st.subheader("Hasil Klasifikasi")
    col_result, col_code = st.columns([3, 1])
    with col_result:
        st.success(f"Kategori hasil model: **{result['label']}**")
    with col_code:
        st.metric("Kode kelas", result["code"])

    if result["code"] == 1:
        st.warning(
            "Model mengelompokkan masukan ke kelas Prediabetes. Hasil ini tetap bukan "
            "diagnosis; pemeriksaan glukosa darah dan konsultasi tenaga kesehatan diperlukan."
        )
    elif result["code"] == 2:
        st.warning(
            "Model mengelompokkan masukan ke kelas Diabetes. Hasil ini bukan diagnosis "
            "dan perlu dikonfirmasi melalui pemeriksaan tenaga kesehatan."
        )
    else:
        st.info(
            "Model mengelompokkan masukan ke kelas Tidak Diabetes. Karena sensitivitas "
            "model terhadap kelas Prediabetes sangat rendah pada pengujian, hasil ini "
            "tidak dapat memastikan bahwa seseorang bebas dari diabetes atau prediabetes."
        )

    with st.expander("Lihat kembali nilai masukan yang diproses"):
        st.json({key: result["input"][key] for key in features})

st.markdown("---")
with st.expander("Tentang penelitian dan batasan model"):
    st.write(
        "Model yang digunakan adalah Support Vector Machine (SVM) kernel linear "
        "dengan StandardScaler. Model dilatih menggunakan 21 indikator prediktor "
        "dari dataset turunan BRFSS 2021. Label keluaran mengikuti tiga kelas yang "
        "tersedia pada dataset: Tidak Diabetes, Prediabetes, dan Diabetes."
    )
    st.write(
        "Data BRFSS bersumber dari survei dan banyak variabel merupakan laporan "
        "responden. Dataset turunan yang digunakan dalam penelitian ini tidak "
        "mewakili pemeriksaan klinis individual. Model belum divalidasi untuk "
        "penggunaan klinis atau populasi Indonesia."
    )
    st.markdown(
        "Dokumentasi sumber: [CDC BRFSS 2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html) · "
        "[Dataset Kaggle](https://www.kaggle.com/datasets/julnazz/diabetes-health-indicators-dataset)"
    )

st.caption("© Prototipe penelitian skripsi – klasifikasi indikator kesehatan BRFSS 2021. Bukan alat diagnosis medis.")
