# coding

Folder ini berisi implementasi program Machine Learning.

- Bagian 1-10: Data Processing & Model Development.
6 Prapemrosesan fitur
Fitur numerik disiapkan dengan aturan pengisian median jika terdapat nilai kosong. Untuk fitur kategorikal, nilai kosong diisi dengan kategori yang paling sering muncul, lalu OneHotEncoder mengubah setiap kategori menjadi kolom penanda 0 atau 1. Langkah ini dimasukkan ke dalam Pipeline agar median, kategori pengisi, dan pengodean dipelajari dari bagian pelatihan pada setiap lipatan.

def buat_praproses(fitur):
    numerik = [kolom for kolom in fitur if kolom in akademik]
    kategori = [kolom for kolom in fitur if kolom in sosial]
    olah_kategori = Pipeline([
        ("isi_kosong", SimpleImputer(strategy="most_frequent")),
        ("kodekan", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numerik", SimpleImputer(strategy="median"), numerik),
        ("kategori", olah_kategori, kategori),
    ])

7 Pemilihan model dan parameter

Decision Tree Regressor menghasilkan prediksi melalui satu pohon keputusan. Random Forest Regressor menggabungkan prediksi dari 100 pohon dengan mengambil rata-ratanya. Dua parameter yang diuji adalah max_depth, yang mengatur batas kedalaman pohon, dan min_samples_leaf, yang mengatur jumlah minimum contoh pada setiap daun. Jumlah 100 pohon pada Random Forest ditetapkan sebagai pengaturan tetap dalam eksperimen awal.

model_dasar = {
    "Decision Tree": DecisionTreeRegressor(random_state=SEED),
    "Random Forest": RandomForestRegressor(random_state=SEED, n_estimators=100),
}
parameter = {
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [2, 5],
}

8 Pelatihan empat kombinasi model dan fitur
Decision Tree dan Random Forest masing-masing dilatih pada skenario A dan B, sehingga terdapat empat kombinasi. Untuk setiap kombinasi, GridSearchCV memilih parameter berdasarkan rata-rata MAE validasi terkecil, lalu melatih model dengan parameter terpilih pada seluruh data latih. Hasil pelatihan disimpan dalam percobaan untuk digunakan pada tahap evaluasi.

percobaan = {}
for nama_skenario, fitur in skenario.items():
    for nama_model, model in model_dasar.items():
        print(f"Melatih {nama_model} | {nama_skenario}", flush=True)
        pipeline = Pipeline([
            ("praproses", buat_praproses(fitur)),
            ("model", model),
        ])

        pencarian = GridSearchCV(
              pipeline,
              parameter,
              cv=lipatan,
              scoring="neg_mean_absolute_error",
              return_train_score=True,
              n_jobs=-1,
              error_score="raise",
          )

        pencarian.fit(latih[fitur], y_latih)
        percobaan[(nama_model, nama_skenario)] = pencarian
        print("Parameter terbaik:", pencarian.best_params_)

        print("Jumlah kombinasi yang selesai dilatih:", len(percobaan))
        for nama_model, nama_skenario in percobaan:
            print(nama_model, "|", nama_skenario)

9 Evaluasi validasi silang dan indikasi overfitting
MAE (Mean Absolute Error) menyatakan rata-rata jarak antara prediksi dan nilai asli dalam poin ujian. Bagian ini membandingkan MAE latih dan MAE validasi untuk melihat apakah peningkatan pada data latih juga terlihat pada siswa yang disisihkan saat validasi. Pada Decision Tree skenario B, MAE latih sebesar 1,186, sedangkan MAE validasi sebesar 1,678. Selisih sekitar 0,49 poin menjadi alasan untuk menguji pengaturan pohon yang lebih sederhana.

baris_validasi = []

for (nama_model, nama_skenario), pencarian in percobaan.items():
    indeks = pencarian.best_index_
    cv = pencarian.cv_results_

    # Scikit-learn menyimpan MAE dengan tanda negatif untuk proses seleksi.
    mae_latih = -cv["mean_train_score"][indeks]
    mae_validasi = -cv["mean_test_score"][indeks]

    baris_validasi.append({
        "Model": nama_model,
        "Skenario": nama_skenario,
        "MAE latih": mae_latih,
        "MAE validasi": mae_validasi,
        "Selisih validasi − latih": mae_validasi - mae_latih,
        "SD MAE validasi": cv["std_test_score"][indeks],
        "Parameter terbaik": pencarian.best_params_,
    })

validasi = pd.DataFrame(baris_validasi)
display(validasi.round(3))

grafik_validasi = validasi.set_index(["Model", "Skenario"])[
    ["MAE latih", "MAE validasi"]
]
ax = grafik_validasi.plot.barh(
    figsize=(10, 5), color=["#76B7B2", "#4E79A7"]
)
ax.set(
    title="Kesalahan pelatihan dan validasi silang",
    xlabel="MAE rata-rata (poin ujian)",
    ylabel=""
)
plt.tight_layout()
plt.show()

10 Evaluasi akhir pada data uji
Keempat model dievaluasi pada 1.322 siswa uji menggunakan MAE, RMSE, dan R². MAE menunjukkan rata-rata kesalahan dalam poin, RMSE memberi bobot lebih besar pada kesalahan besar, dan R² menunjukkan seberapa banyak variasi nilai uji yang dapat dijelaskan model. Random Forest skenario B memperoleh MAE 1,278, RMSE 2,250, dan R² 0,642. Artinya, prediksinya rata-rata meleset sekitar 1,28 poin

hasil = []
detail_prediksi = []

for (nama_model, nama_skenario), pencarian in percobaan.items():
    fitur = skenario[nama_skenario]
    prediksi = pencarian.predict(uji[fitur])

    hasil.append({
        "Model": nama_model,
        "Skenario": nama_skenario,
        "MAE validasi": -pencarian.best_score_,
        "MAE uji": mean_absolute_error(y_uji, prediksi),
        "RMSE uji": np.sqrt(mean_squared_error(y_uji, prediksi)),
        "R² uji": r2_score(y_uji, prediksi),
    })

    detail = pd.DataFrame({
        "Baris CSV (indeks)": uji.index,
        "Model": nama_model,
        "Skenario": nama_skenario,
        "Aktual": y_uji.to_numpy(),
        "Prediksi": prediksi,
    })
    detail["Galat"] = detail["Prediksi"] - detail["Aktual"]
    detail["Galat absolut"] = detail["Galat"].abs()
    detail_prediksi.append(detail)

ringkasan = pd.DataFrame(hasil)
semua_prediksi = pd.concat(detail_prediksi, ignore_index=True)

display(ringkasan.sort_values("MAE uji").round(3))
- Bagian 11-20: Model Evaluation & Optimization.
