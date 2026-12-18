# %% [markdown]
# # Prediksi Nilai Ujian Akhir Siswa (Exam_Score)
# Cara pakai di VS Code:
# - Install ekstensi Python + Jupyter, lalu klik "Run Cell" di atas setiap `# %%`
# - Install pustaka: pip install pandas numpy matplotlib scikit-learn gdown ipython

# =====================================================================
# BAGIAN 1-5  -> dikerjakan teman lain (di sini hanya kerangka dasar
# supaya bagian 6-10 bisa dijalankan. Ganti/timpa dengan versi teman.)
# =====================================================================

# %% 1. Import pustaka
import numpy as np
import pandas as pd
import gdown
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

SEED = 42

# %% 2. Membaca dataset
# (versi Colab memakai google.colab drive/files; di VS Code tidak perlu)
lokasi_csv = gdown.download(
    id="1UgwQ04FR2tgxDhKo8SaowkL_tJKvJQ01",
    output="StudentPerformanceFactors.csv",
    quiet=False,
)
data = pd.read_csv(lokasi_csv, encoding="utf-8-sig")
print(f"Jumlah baris: {len(data)} | Jumlah kolom: {data.shape[1]}")
display(data.head())

# %% 3. Penentuan target dan skenario
target = "Exam_Score"
akademik = ["Previous_Scores", "Attendance", "Hours_Studied"]
sosial = ["Parental_Involvement", "Parental_Education_Level",
          "Family_Income", "Peer_Influence"]

skenario = {"A - Akademik": akademik,
            "B - Akademik dan sosial": akademik + sosial}
kolom_dipakai = akademik + sosial + [target]

# %% 4. Eksplorasi data (bagian inti saja; grafik dikerjakan teman)
tabel = data[kolom_dipakai].copy()
for kolom in akademik + [target]:
    tabel[kolom] = pd.to_numeric(tabel[kolom], errors="raise")
tabel = tabel.dropna(subset=[target])

# %% 5. Pembagian data dan validasi
latih, uji = train_test_split(tabel, test_size=0.20, random_state=SEED)
y_latih = latih[target]
y_uji = uji[target]
lipatan = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"Data latih: {len(latih)} siswa | Data uji: {len(uji)} siswa")


# =====================================================================
# BAGIAN 6-10  -> JOBDESK SAYA
# =====================================================================

# %% 6. Prapemrosesan fitur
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


# %% 7. Pemilihan model dan parameter
model_dasar = {
    "Decision Tree": DecisionTreeRegressor(random_state=SEED),
    "Random Forest": RandomForestRegressor(random_state=SEED, n_estimators=100),
}
parameter = {
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [2, 5],
}

# %% 8. Pelatihan empat kombinasi model dan fitur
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

# %% 9. Evaluasi validasi silang dan indikasi overfitting
baris_validasi = []

for (nama_model, nama_skenario), pencarian in percobaan.items():
    indeks = pencarian.best_index_
    cv = pencarian.cv_results_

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
    ylabel="",
)
plt.tight_layout()
plt.show()

# %% 10. Evaluasi akhir pada data uji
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

# =====================================================================
# BAGIAN 11 dst -> dikerjakan teman berikutnya
# (butuh variabel: ringkasan, semua_prediksi, model_dasar, skenario)
# =====================================================================