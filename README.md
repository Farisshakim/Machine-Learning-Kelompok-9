# Machine-Learning-Kelompok-9

# Final Project Machine Learning — Kelompok 9

## Judul Penelitian

**Analisis Perbandingan Algoritma Random Forest dan Decision Tree
untuk Prediksi Performa Akademik Siswa Berdasarkan Faktor
Akademik dan Sosial**

## Deskripsi Proyek

Proyek ini dikembangkan untuk memenuhi tugas Final Project
mata kuliah Machine Learning.

Penelitian ini bertujuan untuk memprediksi nilai ujian akhir
siswa menggunakan algoritma Decision Tree Regressor dan
Random Forest Regressor berdasarkan faktor akademik dan sosial.

Perbandingan dilakukan melalui beberapa skenario eksperimen
untuk mengetahui algoritma dengan performa terbaik, mengukur
manfaat penambahan fitur sosial, serta menganalisis kesalahan
dan keterbatasan model dalam melakukan prediksi.

## Anggota Kelompok

| No | Nama Anggota |
|---|---|
| 1 | M Azriel Yaqi Akbar |
| 2 | Khansa Fawwazy Adna |
| 3 | Faris Hakim Wicaksono |
| 4 | M Abrar Soleman |

## Pembagian Jobdesk

| Jobdesk | Tanggung Jawab |
|---|---|
| Data Processing & Model Development | Pengolahan dataset, preprocessing, pelatihan model, dan evaluasi awal (bagian 1–10). |
| Model Evaluation & Optimization | Visualisasi prediksi, analisis kesalahan, optimasi model, dan pengujian lanjutan (bagian 11–20). |
| Research & Methodology | Studi literatur, pendahuluan, dasar teori, dan metodologi penelitian. |
| Scientific Writing & Documentation | Interpretasi hasil, pembahasan, kesimpulan, dan finalisasi artikel ilmiah. |

## Tujuan Penelitian

- Membandingkan performa Decision Tree dan Random Forest.
- Menganalisis manfaat penambahan faktor sosial terhadap prediksi.
- Mengidentifikasi indikasi overfitting pada model.
- Menganalisis kesalahan prediksi berdasarkan rentang nilai siswa.
- Melakukan optimasi dan pengujian lanjutan terhadap model.
- Menentukan model terbaik berdasarkan hasil evaluasi.

## Informasi Dataset

Dataset yang digunakan adalah **Student Performance Factors**
yang bersumber dari Kaggle.

| Informasi | Keterangan |
|---|---|
| Jumlah data | 6.607 baris |
| Jumlah kolom | 20 kolom |
| Target prediksi | Exam_Score |
| Jenis pembelajaran | Supervised Learning |
| Jenis permasalahan | Regresi |
| Data latih | 5.285 siswa (80%) |
| Data uji | 1.322 siswa (20%) |
| Random seed | 42 |

[Download Dataset Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)


## Skenario Eksperimen

### Skenario A — Faktor Akademik

Menggunakan tiga fitur:

- Previous_Scores
- Attendance
- Hours_Studied

### Skenario B — Faktor Akademik dan Sosial

Menggunakan fitur akademik dengan tambahan empat fitur sosial:

- Parental_Involvement
- Parental_Education_Level
- Family_Income
- Peer_Influence

### Skenario C — Pengembangan Lanjutan

Menggunakan fitur skenario B dengan tambahan:

- Tutoring_Sessions
- Motivation_Level

Skenario C digunakan untuk analisis lanjutan terhadap Random Forest.

## Algoritma yang Digunakan

### Decision Tree Regressor

Algoritma berbasis pohon keputusan yang membagi data
berdasarkan karakteristik fitur untuk menghasilkan
prediksi nilai ujian siswa.

### Random Forest Regressor

Algoritma ensemble learning yang menggabungkan hasil
prediksi dari 100 pohon keputusan untuk menghasilkan
prediksi yang lebih stabil.

### Dummy Regressor

Digunakan sebagai baseline tambahan dengan memprediksi
nilai median dari data latih.

## Alur Penelitian

```mermaid
flowchart TD
    A[Input Dataset] --> B[Exploratory Data Analysis]
    B --> C[Feature Selection]
    C --> D[Train-Test Split]
    D --> E[Preprocessing Pipeline]
    E --> F[Model Training]
    F --> G[GridSearchCV dan Cross Validation]
    G --> H[Evaluasi Model]
    H --> I[Visualisasi dan Analisis Kesalahan]
    I --> J[Optimasi dan Pengujian Lanjutan]
    J --> K[Kesimpulan]
```

## Tahapan Implementasi

| Bagian | Tahapan | Cakupan Notebook |
|---|---|---|
| 1 | Data Preparation & Preprocessing | 1–6 |
| 2 | Model Training & Evaluation | 7–10 |
| 3 | Visualization & Error Analysis | 11–14 |
| 4 | Optimization & Advanced Analysis | 15–20 |

## Konfigurasi Eksperimen

- Train-test split: 80:20
- Random state: 42
- Cross-validation: 5-Fold
- Hyperparameter tuning: GridSearchCV
- Max depth: 5, 10, None
- Min samples leaf: 2, 5
- Random Forest estimators: 100
- Metrik evaluasi: MAE, RMSE, dan R²

## Hasil Evaluasi Model

| Model | Skenario | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Decision Tree | A | 1.588 | 2.506 | 0.556 |
| Decision Tree | B | 1.625 | 2.668 | 0.497 |
| Random Forest | A | 1.452 | 2.388 | 0.596 |
| **Random Forest** | **B** | **1.278** | **2.250** | **0.642** |

### Model Terbaik

Random Forest skenario B memperoleh performa terbaik
di antara empat eksperimen utama dengan:

- **MAE:** 1.278 poin
- **RMSE:** 2.250 poin
- **R²:** 0.642

Hasil tersebut menunjukkan bahwa rata-rata kesalahan absolut
prediksi model adalah sekitar 1,28 poin ujian dan model mampu
menjelaskan sekitar 64,2% variasi nilai pada data uji.

## Temuan Utama Penelitian

- Penambahan faktor sosial menurunkan MAE Random Forest
  sebesar 0,174 poin.
- Penambahan faktor sosial meningkatkan MAE Decision Tree
  sebesar 0,037 poin.
- Random Forest skenario B menurunkan MAE validasi sebesar
  52,5% dibandingkan baseline median.
- Interval kepercayaan bootstrap 95% untuk penurunan MAE
  Random Forest adalah 0,131 hingga 0,216 poin.
- Penyetelan lanjutan Decision Tree menurunkan MAE evaluasi
  nested cross-validation dari 1,706 menjadi 1,599 poin.

## Keterbatasan Penelitian

Model masih mengalami kesulitan dalam memprediksi siswa
dengan nilai aktual 80 ke atas.

Pada analisis validasi silang data latih, kelompok tersebut
terdiri atas 41 siswa dengan rata-rata nilai aktual 89,56,
sedangkan rata-rata hasil prediksi model hanya 67,19.

Penelitian juga terbatas pada satu dataset sehingga hasilnya
belum tentu dapat digeneralisasikan pada populasi siswa lainnya.
Hubungan yang ditemukan bersifat prediktif, bukan kausal.

## Tools & Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Gdown
- GitHub

## Struktur Repository

```text
Machine-Learning-Kelompok-9/
├── coding/
│   └── Source code dan notebook Machine Learning
├── jurnal/
│   └── Artikel ilmiah dan referensi penelitian
├── refleksi_individu/
│   └── Laporan refleksi masing-masing anggota
└── README.md
```

## Cara Menjalankan Program

1. Buka notebook lengkap melalui Google Colab.
2. Pastikan dataset dapat diakses.
3. Hubungkan notebook dengan runtime Google Colab.
4. Instal library tambahan apabila diperlukan.
5. Pilih Runtime > Run all.
6. Tunggu hingga seluruh tahapan pelatihan dan evaluasi selesai.


## Dokumentasi dan Hasil Final Project

- [Source Code](./coding/)
- [Artikel Ilmiah](./jurnal/)
- [Laporan Refleksi Individu](./refleksi_individu/)
- [Google Colab](https://colab.research.google.com/drive/1BDsYXuAw57QP2Ig8PTWCSNURpFAragiA)
- [Dataset](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- [Video Demo Final Project]((https://youtu.be/J9DNVjo6CW4))

## Kesimpulan

Random Forest dengan kombinasi faktor akademik dan sosial
merupakan model terbaik dalam empat eksperimen utama.

Penambahan faktor sosial dapat meningkatkan performa
Random Forest, tetapi tidak selalu memberikan peningkatan
pada Decision Tree.

Pengembangan selanjutnya dapat dilakukan dengan menggunakan
dataset yang lebih beragam, mengeksplorasi fitur tambahan,
dan menerapkan metode lain untuk meningkatkan kemampuan
prediksi terhadap siswa dengan nilai tinggi.


**Final Project Machine Learning — Kelompok 9**
