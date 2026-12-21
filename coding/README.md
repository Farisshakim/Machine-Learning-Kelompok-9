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

