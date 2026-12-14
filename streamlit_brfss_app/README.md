# Prototipe Skrining Kesehatan Mandiri – BRFSS 2021

Aplikasi Streamlit ini menjalankan model **SVM linear** hasil eksperimen skripsi. Aplikasi tidak melatih ulang model. File model dan metadata harus berada satu folder dengan `streamlit_app.py`.

## Isi folder

```text
streamlit_brfss_app/
├── streamlit_app.py
├── predictor.py
├── best_diabetes_model.joblib
├── model_metadata.json
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml
```

## Menjalankan di Windows (lokal)

Disarankan menggunakan Python 3.13, sama dengan runtime saat eksperimen disimpan. Pastikan Python tersedia melalui `py --version`.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Jika PowerShell memblokir aktivasi virtual environment, jalankan perintah berikut pada terminal PowerShell yang sedang digunakan, kemudian aktifkan kembali environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Aplikasi akan terbuka pada alamat lokal yang ditampilkan di terminal.

## Tentang model

- Model terpilih: SVM linear (`StandardScaler` + `LinearSVC`).
- Urutan 21 fitur diambil dari `model_metadata.json` dan diverifikasi saat aplikasi dimulai.
- Model tidak menyediakan `predict_proba`; aplikasi tidak menampilkan angka probabilitas atau persentase keyakinan.
- Hasil uji SVM: Accuracy 81,10%; Macro F1 44,60%.
- Recall kelas Prediabetes pada data uji sekitar 0,27%. Karena itu, model sangat terbatas dalam mengidentifikasi kelas Prediabetes. Keluaran "Tidak Diabetes" tidak dapat digunakan untuk menyingkirkan kemungkinan prediabetes.
- Label keluaran merupakan kelas sebagaimana tersedia pada dataset turunan Kaggle, bukan diagnosis atau prediksi pasti kejadian diabetes di masa depan.
- Jangan memasukkan identitas pribadi. Aplikasi tidak menyediakan fitur penyimpanan riwayat formulir.
