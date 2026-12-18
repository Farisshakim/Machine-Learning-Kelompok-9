# 2. METODOLOGI

## 2.1 Alur Penelitian

Penelitian berjalan melalui delapan tahap berurutan sebagaimana tampak pada Gambar 1: (1) memasukkan dataset performa siswa, (2) memilih fitur untuk skenario A dan B, (3) membagi data menjadi data latih dan data uji, (4) prapemrosesan, (5) melatih DT dan RF, (6) menyetel *hyperparameter* dengan GridSearchCV, (7) mengevaluasi model pada data uji, dan (8) analisis lanjutan yang terdiri atas diagnosis galat per rentang nilai, penyetelan lanjutan DT dengan validasi silang bertingkat, pembanding median, skenario C, dan interval kepercayaan *bootstrap*.

![Gambar 1. Alur penelitian: input data, seleksi fitur, pembagian data, prapemrosesan, pemodelan, penyetelan, evaluasi, dan analisis lanjutan.](assets/alur-penelitian.webp)

*Gambar 1. Alur penelitian dari input data hingga analisis lanjutan.*

## 2.2 Dataset dan Variabel

Dataset yang dipakai ialah Student Performance Factors dari Kaggle [19], terdiri atas 6.607 baris dan 20 kolom. Variabel targetnya `Exam_Score`, yang bernilai 55 hingga 101 dengan rata-rata 67,24, simpangan baku 3,89, serta kuartil 65, 67, dan 69. Hanya tujuh dari 20 kolom yang dijadikan fitur, dan ketujuhnya dibagi menjadi faktor akademik dan faktor sosial (Tabel 2).

> **Catatan pemeriksaan dari naskah sumber:** Beberapa rujukan sekunder menyebut dataset ini sintetis; pastikan pada halaman sumber dan cantumkan sebagai keterbatasan.

**Tabel 2. Variabel penelitian**

| Variabel | Kelompok | Tipe | Prapemrosesan | Skenario |
|---|---|---|---|---|
| `Previous_Scores` | Akademik | Numerik | Imputasi median | A dan B |
| `Attendance` | Akademik | Numerik | Imputasi median | A dan B |
| `Hours_Studied` | Akademik | Numerik | Imputasi median | A dan B |
| `Parental_Involvement` | Sosial | Kategorikal | Imputasi modus, *one-hot* | B |
| `Parental_Education_Level` | Sosial | Kategorikal | Imputasi modus, *one-hot* | B |
| `Family_Income` | Sosial | Kategorikal | Imputasi modus, *one-hot* | B |
| `Peer_Influence` | Sosial | Kategorikal | Imputasi modus, *one-hot* | B |
| `Exam_Score` | Target | Numerik | Tidak diubah | A dan B |

## 2.3 Prapemrosesan Data

Perlakuan prapemrosesan sama untuk kedua model. Tidak ada baris duplikat yang ditemukan. Nilai hilang hanya muncul pada kolom `Parental_Education_Level`, yaitu 90 baris (sekitar 1,4%), sementara kolom lainnya terisi penuh. Ada satu skor melebihi 100 (bernilai 101) yang tetap dipertahankan seperti pada data sumber, sebab batas resmi skala ujian belum bisa dipastikan. Fitur numerik diisi dengan median dan fitur kategorikal dengan modus, lalu fitur kategorikal diubah dengan *one-hot encoding* dan kategori asing diabaikan. Penskalaan tidak dilakukan karena algoritma berbasis pohon menentukan titik pisah dari urutan nilai. Semua langkah digabung bersama model dalam satu *pipeline*, sehingga parameter imputasi dan pengodean hanya dipelajari dari lipatan latih saat validasi silang dan kebocoran data tidak terjadi.

## 2.4 Pembagian Data

Data dipisah menjadi 80% data latih dan 20% data uji dengan `random_state` 42. Data uji disimpan terpisah dan tidak digunakan untuk memilih parameter ataupun model, sehingga semua model dibandingkan pada siswa uji yang sama. Karena rata-rata nilai kedua bagian nyaris sama, pembagian ini dinilai representatif (Tabel 3).

**Tabel 3. Ringkasan pembagian data**

| Kelompok | Jumlah siswa | Persentase | Rata-rata nilai | Minimum | Maksimum |
|---|---:|---:|---:|---:|---:|
| Latih | 5.285 | 79,99% | 67,22 | 56 | 101 |
| Uji | 1.322 | 20,01% | 67,32 | 55 | 98 |

## 2.5 Model dan Penyetelan Hyperparameter

Model yang dibandingkan adalah regresi DT dan regresi RF dengan 100 pohon; keduanya memakai `random_state` 42 dan parameter lainnya mengikuti nilai bawaan scikit-learn [20]. Pada setiap simpul, DT regresi memilih fitur *j* dan titik pisah *s* yang meminimalkan jumlah kuadrat galat pada dua simpul anak [5], dan tiap daun memprediksi rata-rata target:

**Persamaan (1)**

\[
\min_{j,s}\left[\sum_{i\in L}(y_i-\bar{y}_L)^2+\sum_{i\in R}(y_i-\bar{y}_R)^2\right]
\]

dengan L dan R menyatakan simpul kiri dan kanan, serta ȳ menyatakan rata-rata target pada simpul tersebut. RF mengambil rata-rata prediksi dari B pohon h_b [6]:

**Persamaan (2)**

\[
\hat{y}(x)=\frac{1}{B}\sum_{b=1}^{B}h_b(x)
\]

Penyetelan dijalankan dengan GridSearchCV pada ruang pencarian yang identik bagi kedua model (Tabel 4), dengan validasi silang KFold 5 lipatan berpengacakan dan skor `neg_mean_absolute_error`, sehingga parameter terbaik ialah yang menghasilkan MAE validasi terendah. Tiap eksperimen mencoba 6 kombinasi pada 5 lipatan (30 kali pelatihan), kemudian model dilatih ulang pada seluruh data latih dengan parameter terbaik.

**Tabel 4. Ruang pencarian hyperparameter (sama untuk DT dan RF)**

| Hyperparameter | Nilai yang diuji |
|---|---|
| `max_depth` | 5, 10, tanpa batas (`None`) |
| `min_samples_leaf` | 2, 5 |

## 2.6 Skenario Eksperimen

Skenario A memakai fitur akademik (`Previous_Scores`, `Attendance`, `Hours_Studied`), sedangkan skenario B menambahkan fitur sosial (`Parental_Involvement`, `Parental_Education_Level`, `Family_Income`, `Peer_Influence`). Kombinasi dua model dan dua skenario menghasilkan empat eksperimen. Dengan semua pengaturan lain dibuat sama, sumbangan faktor sosial dihitung sebagai MAE uji skenario A dikurangi MAE uji skenario B; nilai positif berarti faktor sosial menurunkan galat. Di samping itu, skenario C, yang menambahkan `Tutoring_Sessions` dan `Motivation_Level` pada fitur skenario B, digunakan sebagai analisis lanjutan (Subbab 2.8).

## 2.7 Skema Evaluasi

Parameter dipilih berdasarkan MAE validasi silang, lalu model diuji sekali pada data uji dengan tiga metrik berikut, dengan yᵢ sebagai nilai aktual, ŷᵢ sebagai nilai prediksi, ȳ sebagai rata-rata nilai aktual, dan n sebagai banyaknya data uji.

**Persamaan (3) – Mean Absolute Error (MAE)**

\[
MAE=\frac{1}{n}\sum |y_i-\hat{y}_i|
\]

**Persamaan (4) – Root Mean Squared Error (RMSE)**

\[
RMSE=\sqrt{\frac{1}{n}\sum (y_i-\hat{y}_i)^2}
\]

**Persamaan (5) – Koefisien determinasi (R²)**

\[
R^2=1-\frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2}
\]

MAE adalah rata-rata selisih absolut dalam satuan poin ujian, RMSE lebih sensitif terhadap galat yang besar, dan R2 menunjukkan porsi varians target yang dapat dijelaskan model. Model terbaik dipilih dari MAE validasi paling kecil. Untuk menilai *overfitting*, dilaporkan MAE latih, MAE validasi, selisih keduanya, dan simpangan baku MAE validasi antarlipatan. Analisis galat menggunakan diagram pencar nilai aktual terhadap prediksi serta lima galat absolut terbesar. Analisis lanjutan yang melengkapi evaluasi ini dijelaskan pada Subbab 2.8.

## 2.8 Analisis Lanjutan

Seusai empat eksperimen utama, dilakukan lima analisis lanjutan untuk menggali hasilnya lebih dalam.

Pertama, diagnosis galat per rentang nilai, yang memakai prediksi validasi silang (`cross_val_predict`) RF skenario B pada data latih dengan lipatan yang sama. Nilai aktual dikelompokkan ke dalam empat rentang: di bawah 65, 65–69, 70–79, dan 80 ke atas. Setiap rentang dilaporkan dengan jumlah siswa, rata-rata nilai aktual dan prediksi, MAE, rata-rata selisih prediksi terhadap aktual, dan persentase sumbangannya pada total galat absolut.

Kedua, penyetelan lanjutan DT dilakukan pada skenario B, karena model inilah yang selisih MAE validasi dan latihnya paling besar. Ruang pencarian diperluas menjadi `max_depth` 3, 5, 7, 10, dan tanpa batas serta `min_samples_leaf` 2, 5, 10, 20, dan 40 (25 kombinasi). Mengingat parameter dipilih dan dinilai pada lipatan yang sama, manfaat penyetelan ini diuji dengan validasi silang bertingkat (*nested cross-validation*): pada lima lipatan luar, parameter dipilih lewat GridSearchCV pada lima lipatan dalam, kemudian model dinilai pada siswa di lipatan luar yang tidak terlibat dalam pemilihan parameter. Pencarian awal (Tabel 4) dan pencarian lanjutan dibandingkan dari MAE evaluasi luar yang dibobot dengan jumlah siswa, serta dari banyaknya lipatan luar yang menunjukkan perbaikan. Penyetelan lanjutan hanya berlaku untuk DT, sedangkan RF tetap memakai ruang pencarian pada Tabel 4.

Ketiga, pembanding median menggunakan DummyRegressor yang meramalkan median nilai pada bagian latih tiap lipatan untuk semua siswa, sehingga memperlihatkan galat yang dicapai tanpa memakai fitur sama sekali.

Keempat, skenario C menambahkan `Tutoring_Sessions` (numerik) dan `Motivation_Level` (kategorikal) pada tujuh fitur skenario B. Pengaturan RF terpilih pada skenario B dan pembagian lipatannya dipertahankan, dan perbandingan skenario B dengan C memakai prediksi validasi silang pada data latih, baik untuk seluruh siswa maupun khusus kelompok bernilai aktual ≥80.

Kelima, ketidakpastian penurunan MAE RF akibat faktor sosial ditaksir dengan *bootstrap* berpasangan. Galat absolut RF skenario A dan B dipasangkan untuk 1.322 siswa uji yang sama, selisihnya diambil ulang dengan pengembalian sebanyak 5.000 kali, dan persentil ke-2,5 serta ke-97,5 dari rata-rata selisih menjadi batas interval kepercayaan 95%. Interval ini hanya mencerminkan variasi dari sampel siswa uji untuk dua model yang telah dilatih.

## 2.9 Lingkungan Eksperimen

Semua eksperimen dijalankan di Google Colab dengan bahasa pemrograman Python. Pandas dan NumPy dipakai untuk memuat serta mengolah data, sedangkan scikit-learn [20] dipakai untuk pembagian data, prapemrosesan, pelatihan model, penyetelan *hyperparameter*, dan perhitungan metrik evaluasi. Visualisasi hasil, misalnya diagram batang galat validasi dan diagram pencar nilai aktual terhadap prediksi, dibuat dengan matplotlib.

> **Catatan pemeriksaan dari naskah sumber:** Cantumkan versi Python dan pustaka yang dipakai pada Colab, misalnya dari `sklearn.__version__`, agar eksperimen dapat diulang pada lingkungan yang sama.

Prapemrosesan disusun sebagai Pipeline yang menggabungkan ColumnTransformer (`SimpleImputer` dan `OneHotEncoder`) dengan `DecisionTreeRegressor` atau `RandomForestRegressor`, sedangkan penyetelan memakai GridSearchCV dan KFold. Semua proses yang melibatkan keacakan, yakni pembagian data latih dan uji, pengacakan lipatan validasi silang, dan inisialisasi model, menggunakan *seed* 42 agar hasilnya dapat direproduksi pada data dan versi pustaka yang sama. Keempat eksperimen dijalankan berurutan dengan prosedur yang sama dan hasil validasi silangnya dirangkum dalam satu tabel. Selanjutnya keempat model dievaluasi pada data uji, dan model dengan MAE validasi terendah dipilih untuk analisis galat.
