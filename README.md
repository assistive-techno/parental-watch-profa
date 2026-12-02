# Parental Watch ML

> **Klasifikasi komentar YouTube berbahasa Indonesia dengan NLP dan deep learning**

Proyek ini mengembangkan pipeline klasifikasi teks untuk membantu mengidentifikasi karakter komentar YouTube. Model membedakan komentar **Abusive**, **Criticism**, **Praise**, **Question**, dan **Request**. Eksperimen utama menggunakan **IndoBERTweet yang dipadukan dengan BiLSTM**, lalu membandingkannya dengan sejumlah baseline berbasis transformer dan jaringan saraf.

> **Status:** repositori berisi notebook eksperimen, dataset, visualisasi SHAP, dan konfigurasi tokenizer. Checkpoint model lengkap tersedia melalui tautan Google Drive pada bagian [Model dan checkpoint](#model-dan-checkpoint).

## Daftar Isi

- [Ringkasan Proyek](#ringkasan-proyek)
- [Tujuan](#tujuan)
- [Dataset](#dataset)
- [Metodologi](#metodologi)
- [Struktur Repositori](#struktur-repositori)
- [Persiapan Lingkungan](#persiapan-lingkungan)
- [Menjalankan Eksperimen](#menjalankan-eksperimen)
- [Model dan Checkpoint](#model-dan-checkpoint)
- [Evaluasi dan Interpretabilitas](#evaluasi-dan-interpretabilitas)
- [Catatan Reproduksibilitas](#catatan-reproduksibilitas)
- [Batasan dan Penggunaan yang Bertanggung Jawab](#batasan-dan-penggunaan-yang-bertanggung-jawab)

## Ringkasan Proyek

Komentar media sosial sering menggunakan bahasa informal, singkatan, variasi ejaan, dan konteks yang sulit ditangkap melalui pencocokan kata sederhana. Proyek ini mengeksplorasi penggunaan model bahasa Indonesia untuk mengklasifikasikan maksud atau karakter komentar secara kontekstual.

Eksperimen mencakup eksplorasi data, penanganan ketidakseimbangan kelas, tokenisasi, pelatihan, evaluasi pada data uji, perbandingan arsitektur, dan interpretasi prediksi. Hasilnya ditujukan sebagai dukungan analisis atau moderasi awal; prediksi model bukan pengganti penilaian manusia.

## Tujuan

- Mengklasifikasikan komentar ke dalam lima kategori yang tersedia pada dataset.
- Mengukur kinerja pendekatan utama IndoBERTweet + BiLSTM dan membandingkannya dengan model baseline.
- Mengamati kontribusi bagian teks terhadap prediksi menggunakan SHAP.
- Menyediakan artefak eksperimen agar proses dapat ditinjau dan dikembangkan kembali.

## Dataset

Dataset merupakan gabungan data komentar berbahasa Indonesia dari beberapa sumber. Berkas yang digunakan dalam notebook utama dan berkas gabungan berlabel Indonesia tersedia di:

- [Dataset dengan label bahasa Inggris](dataset/dataset_final_merged_20260711_140655_EnglishLabel.csv)
- [Dataset gabungan dengan label bahasa Indonesia](dataset_final_merged_20260711_140655.csv)

Statistik berikut dihitung dari berkas yang tersedia di repositori sebelum proses sampling atau pembagian data:

| Atribut | Nilai |
|---|---:|
| Jumlah baris | 25.257 |
| Jumlah kelas | 5 |
| Komentar terverifikasi (`label_verified = true`) | 18.610 |
| Komentar belum terverifikasi (`label_verified = false`) | 6.647 |

### Distribusi kelas

| Label pada dataset berbahasa Inggris | Label pada dataset berbahasa Indonesia | Jumlah |
|---|---|---:|
| Abusive | kasar | 7.659 |
| Criticism | kritik | 5.010 |
| Praise | pujian | 4.956 |
| Question | pertanyaan | 4.913 |
| Request | permintaan | 2.719 |
| **Total** |  | **25.257** |

### Sumber data

| Sumber | Jumlah |
|---|---:|
| `manual_project16` | 17.598 |
| `external_ibrohim_budi_2019` | 4.806 |
| `playstore` | 1.827 |
| `manual_project12` | 1.012 |
| `youtube_comment` | 14 |

Kolom dataset mencakup `text`, `text_original`, `label`, `source`, `label_confidence`, `matched_words`, dan `label_verified`. Notebook utama membaca dataset berlabel bahasa Inggris.

## Metodologi

Pipeline eksperimen yang tercermin dalam notebook meliputi:

1. **Eksplorasi data** — memeriksa distribusi label, sumber data, dan panjang teks.
2. **Penyiapan label dan sampling** — mengubah label menjadi indeks kelas; notebook juga menyediakan penanganan imbalance melalui sampling dan pembobotan loss. Pengaturan sampling dapat memengaruhi jumlah data yang benar-benar masuk ke pelatihan.
3. **Tokenisasi** — menggunakan tokenizer `indolem/indobertweet-base-uncased` dengan panjang maksimum 64 token.
4. **Pembagian data** — pemisahan stratified dengan rasio 70% train, 20% validasi, dan 10% test, menggunakan `random_state=42` pada notebook utama.
5. **Pelatihan model utama** — representasi kontekstual IndoBERTweet diteruskan ke BiLSTM dua arah dan layer klasifikasi. Notebook menggunakan class-weighted cross-entropy untuk memberi perhatian lebih pada kelas tertentu.
6. **Validasi tambahan** — notebook menyediakan Stratified 5-Fold Cross-Validation pada data train dan validasi; test set tetap terpisah.
7. **Perbandingan baseline** — eksperimen mencakup IndoBERTweet-only, IndoBERT-only, IndoBERT + BiGRU, serta BiLSTM, CNN, LSTM, dan GRU dengan embedding yang dilatih dari awal.
8. **Interpretabilitas dan ekspor** — SHAP digunakan untuk menganalisis kontribusi token pada prediksi; notebook juga menyediakan alur ekspor ONNX.

Arsitektur dan konfigurasi yang dijalankan dapat berbeda antarversi notebook. Untuk mereproduksi satu eksperimen, gunakan satu notebook dan catat konfigurasi, seed, serta versi dependensi yang sama.

## Struktur Repositori

```text
.
├── README.md
├── dataset_final_merged_20260711_140655.csv
├── dataset/
│   └── dataset_final_merged_20260711_140655_EnglishLabel.csv
├── Model_e_20261128_025010/
│   └── tokenizer/
│       └── tokenizer_config.json
├── hasil_shap_abusive.png
├── _parental_Youtube_app.ipynb
├── _parental_youtube_app_v1.ipynb
├── _parental_youtube_app_v2.ipynb
├── _parental_youtube_app_v2 (1).ipynb
└── _parental_youtube_app_v2 - up.ipynb
```

Folder model yang ada secara lokal saat ini hanya memuat konfigurasi tokenizer; file bobot/checkpoint model lengkap diunduh terpisah melalui Google Drive.

## Persiapan Lingkungan

Disarankan menggunakan Python 3.10 atau 3.11 serta lingkungan virtual terisolasi.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Pasang PyTorch yang sesuai dengan sistem operasi dan perangkat keras dari [petunjuk instalasi resmi PyTorch](https://pytorch.org/get-started/locally/). Setelah itu, pasang pustaka yang digunakan dalam notebook:

```powershell
python -m pip install transformers scikit-learn pandas matplotlib seaborn nltk wordcloud shap onnx onnxscript tqdm jupyter
```

Notebook mengambil model dasar dari Hugging Face (`indolem/indobertweet-base-uncased` dan, untuk sebagian baseline, `indobenchmark/indobert-base-p1`). Akses internet mungkin diperlukan saat pertama kali memuat model tersebut.

## Menjalankan Eksperimen

1. Clone atau unduh repositori dan masuk ke direktori proyek.
2. Siapkan lingkungan dan dependensi seperti dijelaskan di atas.
3. Buka notebook yang ingin dijalankan, misalnya:

   ```powershell
   jupyter notebook
   ```

4. Untuk notebook utama yang membaca label bahasa Inggris, pastikan variabel `csv_path` menunjuk ke berkas yang benar:

   ```python
   csv_path = "./dataset/dataset_final_merged_20260711_140655_EnglishLabel.csv"
   ```

   Beberapa salinan notebook masih menggunakan path CSV di direktori root. Sesuaikan path tersebut dengan lokasi dataset pada struktur repositori ini sebelum menjalankan sel.

5. Jalankan sel secara berurutan. Proses training, validasi silang, dan SHAP dapat memerlukan waktu serta memori yang besar; GPU yang kompatibel dengan PyTorch disarankan.

Notebook mengunduh backbone pretrained secara terpisah. Checkpoint hasil eksperimen disimpan pada direktori `Model_e_<timestamp>` sesuai konfigurasi notebook; lokasi dan nama file dapat berubah pada setiap sesi.

## Model dan Checkpoint

Artefak bobot model tidak seluruhnya disertakan dalam repositori. Gunakan tautan berikut untuk mengakses berkas model:

1. **Model `Model_e_20261128_025010` dan artefak tokenizer terkait**  
   [Buka folder model di Google Drive](https://drive.google.com/drive/folders/11VUsuKW1b8imGlzMyG6qxe7X_MxJ2L-o?usp=drive_link)
2. **Model tambahan**  
   [Buka folder model tambahan di Google Drive](https://drive.google.com/drive/folders/1jsjtUTddoi4ILVwxZNlzn7cEkl-MYcLT?usp=drive_link)

Pastikan mengunduh file checkpoint dan tokenizer yang sesuai dengan arsitektur yang digunakan. Loader pada notebook memerlukan konfigurasi seperti path checkpoint, path tokenizer, nama arsitektur, backbone, jumlah kelas, panjang token, dan urutan label. **Urutan label saat inferensi harus sama dengan urutan label pada saat pelatihan.**

## Evaluasi dan Interpretabilitas

Notebook menghitung metrik klasifikasi seperti accuracy, precision, recall, F1-score, classification report, dan confusion matrix. SHAP digunakan untuk melihat token yang mendorong keluaran kelas, termasuk kelas Abusive.

README ini tidak mencantumkan angka hasil evaluasi karena skor eksperimen tidak tersedia sebagai satu hasil tetap yang dapat diverifikasi di seluruh versi notebook. Untuk pelaporan, jalankan notebook dengan konfigurasi yang ditentukan, simpan keluaran evaluasi, dan laporkan metrik test set bersama konfigurasi serta versi model yang digunakan. Jangan menyamakan hasil validasi silang dengan hasil test set.

Visualisasi SHAP yang tersedia: [hasil_shap_abusive.png](hasil_shap_abusive.png).

## Catatan Reproduksibilitas

- Dataset memiliki ketimpangan jumlah sampel antarlabel. Terapkan sampling dan class weighting secara konsisten saat membandingkan model.
- Notebook menyertakan sejumlah pendekatan sampling yang berbeda. Laporkan distribusi data setelah preprocessing, bukan hanya distribusi dataset mentah.
- Gunakan pemisahan stratified dan seed yang sama untuk eksperimen yang hendak dibandingkan.
- Simpan versi Python, PyTorch, Transformers, nama backbone, konfigurasi training, checkpoint, dan urutan label bersama hasil eksperimen.
- Pastikan test set tidak digunakan untuk memilih model atau menyetel hyperparameter.
- Validasi kembali path dataset dan checkpoint sebelum menjalankan notebook; beberapa path di notebook merujuk ke direktori kerja atau penyimpanan eksternal.

## Batasan dan Penggunaan yang Bertanggung Jawab

- Kategori dan kualitas prediksi dibatasi oleh definisi label, cakupan sumber, serta mutu anotasi pada dataset.
- Bahasa informal, sarkasme, konteks percakapan, variasi ejaan, dan kata yang bermakna berbeda bergantung konteks dapat menyebabkan salah klasifikasi.
- Label **Abusive** adalah kategori klasifikasi pada dataset, bukan penilaian menyeluruh atas niat atau karakter seseorang.
- Gunakan model sebagai alat bantu penyaringan atau analisis. Keputusan moderasi yang berdampak pada pengguna sebaiknya ditinjau manusia dan menyediakan mekanisme koreksi.
- Periksa ketentuan penggunaan dataset dan model pretrained sebelum distribusi atau penggunaan di luar konteks penelitian.

---

Proyek ini disusun untuk eksperimen klasifikasi teks dan dokumentasi penelitian. Hasil yang dipublikasikan sebaiknya menyertakan konfigurasi eksperimen dan metrik yang dapat direproduksi.
