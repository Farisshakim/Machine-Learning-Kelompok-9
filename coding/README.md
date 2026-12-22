# coding

Folder ini berisi implementasi program Machine Learning.

- Bagian 1-10: Data Processing & Model Development.

# Data Processing & Model Development

## Identitas Anggota
- Nama: FARIS HAKIM WICAKSONO
- NPM: 23081010247
- Kelompok: 9
- Jobdesk: Data Processing & Model Development

## Deskripsi Kontribusi

Bertanggung jawab terhadap pengolahan dataset, perancangan
skenario eksperimen, prapemrosesan data, pengembangan model
Machine Learning, serta evaluasi awal performa model menggunakan
algoritma Decision Tree Regressor dan Random Forest Regressor.

## Rincian Pengerjaan

### 1. Data Preparation
- Mengimpor library yang dibutuhkan.
- Membaca dataset Student Performance Factors.
- Menentukan target prediksi (Exam_Score).
- Menentukan skenario fitur akademik dan sosial.

### 2. Exploratory Data Analysis (EDA)
- Memeriksa karakteristik dataset.
- Memeriksa data duplikat dan missing values.
- Menganalisis distribusi nilai ujian siswa.
- Membuat visualisasi kualitas data.

### 3. Data Preprocessing
- Membagi dataset menjadi 80% data latih dan 20% data uji.
- Mengimplementasikan imputasi median dan modus.
- Mengimplementasikan One Hot Encoding.
- Menggunakan ColumnTransformer dan Pipeline untuk
  mencegah data leakage.
- Menetapkan random seed sebesar 42.

### 4. Model Development
- Mengimplementasikan Decision Tree Regressor.
- Mengimplementasikan Random Forest Regressor.
- Menentukan ruang pencarian hyperparameter.
- Mengimplementasikan GridSearchCV dengan 5-Fold
  Cross Validation.
- Melatih empat kombinasi model dan skenario fitur.

### 5. Model Evaluation
- Mengevaluasi performa validasi silang.
- Menganalisis indikasi overfitting.
- Membandingkan performa model menggunakan MAE, RMSE,
  dan R-Squared.

## Hasil Eksperimen

| Model | Skenario | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Decision Tree | A | 1.588 | 2.506 | 0.556 |
| Decision Tree | B | 1.625 | 2.668 | 0.497 |
| Random Forest | A | 1.452 | 2.388 | 0.596 |
| Random Forest | B | 1.278 | 2.250 | 0.642 |

Random Forest skenario B memperoleh performa terbaik
di antara empat eksperimen utama dengan MAE sebesar
1.278 poin, RMSE sebesar 2.250 poin, dan R² sebesar 0.642.

## Tools & Libraries
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Gdown
- GitHub

## Kesimpulan

Kontribusi ini menghasilkan alur pengolahan data dan
pengembangan model yang terstruktur, mulai dari pembacaan
dataset hingga evaluasi awal model. Hasil implementasi
menjadi dasar untuk analisis kesalahan, visualisasi,
optimasi, dan pengujian lanjutan oleh anggota kelompok lainnya.
  
- Bagian 11-20: Model Evaluation & Optimization.

# Model Evaluation & Optimization

## Identitas Anggota
- Nama: MUHAMMAD ABRAR PUTRA SOLEMAN
- NPM: 23081010230
- Kelompok: 9
- Jobdesk: validasi dan analisis model

## Deskripsi Kontribusi

Bertanggung jawab terhadap visualisasi hasil prediksi, analisis
kesalahan model, optimasi Decision Tree Regressor, pengujian
skenario fitur tambahan, serta pengujian lanjutan untuk menilai
keandalan peningkatan performa model.

## Rincian Pengerjaan

### 1. Visualisasi dan Analisis Kesalahan
- Membuat grafik nilai aktual dan prediksi untuk empat model.
- Menganalisis lima kesalahan prediksi terbesar.
- Membandingkan dampak penambahan fitur sosial terhadap MAE.

### 2. Diagnosis Performa per Rentang Nilai
- Mengevaluasi kesalahan Random Forest pada setiap rentang
  nilai menggunakan prediksi validasi silang.
- Menghitung kontribusi setiap rentang nilai terhadap total
  kesalahan absolut.

### 3. Optimasi dan Pembanding Model
- Memperluas ruang pencarian hyperparameter Decision Tree.
- Membandingkan Random Forest dengan pembanding sederhana
  (DummyRegressor median).

### 4. Eksperimen Fitur Tambahan
- Menyusun Skenario C, yaitu Skenario B ditambah
  Tutoring_Sessions dan Motivation_Level.
- Membandingkan Skenario B dan C pada seluruh siswa dan
  kelompok nilai 80 ke atas.

### 5. Pengujian Lanjutan
- Menerapkan validasi silang bertingkat (nested cross
  validation) pada penyetelan Decision Tree.
- Menghitung interval kepercayaan 95% penurunan MAE Random
  Forest menggunakan bootstrap berpasangan (5.000 kali).

## Hasil Eksperimen

### Dampak Fitur Sosial (Data Uji)

| Model | MAE Skenario A | MAE Skenario B | Penurunan MAE (A − B) |
|---|---:|---:|---:|
| Decision Tree | 1.588 | 1.625 | -0.037 |
| Random Forest | 1.452 | 1.278 | 0.174 |

Interval kepercayaan 95% untuk penurunan MAE Random Forest
adalah 0.131 sampai 0.216 poin.

### Kesalahan Random Forest B per Rentang Nilai (Validasi Silang)

| Rentang Nilai | Jumlah Siswa | MAE | Persentase Total Galat |
|---|---:|---:|---:|
| Di bawah 65 | 1.177 | 1.36 | 22.49% |
| 65–69 | 2.831 | 1.07 | 42.56% |
| 70–79 | 1.236 | 1.27 | 22.06% |
| 80 ke atas | 41 | 22.37 | 12.89% |

### Penyetelan Decision Tree B (Validasi Silang)

| Percobaan | Kedalaman | Min. Siswa per Daun | MAE Latih | MAE Validasi |
|---|---:|---:|---:|---:|
| Awal | 10 | 5 | 1.186 | 1.678 |
| Lanjutan | None | 20 | 1.391 | 1.598 |

Pada validasi silang bertingkat, MAE turun dari 1.706 menjadi
1.599 (0.107 poin) dan membaik pada 5 dari 5 lipatan.

### Pembanding dan Skenario Tambahan (Validasi Silang)

| Metode | MAE Seluruh Siswa | MAE Nilai 80 ke Atas |
|---|---:|---:|
| Pembanding median | 2.832 | - |
| Random Forest B | 1.346 | 22.366 |
| Random Forest C | 1.261 | 22.363 |

Random Forest B menurunkan MAE sebesar 52.5% dibandingkan
pembanding median.

## Tools & Libraries
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- GitHub

## Kesimpulan

Penyetelan lanjutan berhasil memperbaiki performa Decision Tree
dan mengurangi selisih antara MAE latih dan validasi. Skenario C
menurunkan MAE Random Forest secara keseluruhan dari 1.346
menjadi 1.261, tetapi hampir tidak memperbaiki prediksi pada
siswa bernilai 80 ke atas. Kelompok ini masih diprediksi
rata-rata sekitar 22 poin terlalu rendah, sehingga menjadi
keterbatasan utama model dan perlu ditangani pada pengembangan
berikutnya.

