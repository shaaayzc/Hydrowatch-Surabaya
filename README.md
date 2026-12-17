# HydroWatch Surabaya: LSTM hujan t+1 + indikator risiko banjir

Pengembangan dari aplikasi awal kelompok (*Weather & Flood AI Indonesia*, tampilan cuaca Open-Meteo).
Tampilan lama dipertahankan sebagai tab **Cuaca wilayah lain**; tiga tab baru ditambahkan:

| Tab | Isi | Pakai AI? |
|---|---|---|
| Prediksi hujan (LSTM) | Ambil 24 jam terakhir dari Open-Meteo, prediksi presipitasi jam t+1 | Ya (LSTM Notebook 3) |
| Indikator risiko banjir | Hujan (24 jam + prediksi t+1) x elevasi DEM, aturan transparan | Tidak (rule-based) |
| Evaluasi model | Split data, arsitektur, 8 trial, kurva loss, metrik test asli | - |
| Cuaca wilayah lain | Fitur aplikasi awal (semua kota di Indonesia) | Tidak |

Mode **Uji ulang pada data historis** menjalankan model pada data 2022-2025 yang disertakan, sehingga aplikasi tetap
bisa didemonstrasikan tanpa internet dan hasilnya bisa dibandingkan dengan nilai aktual.

## Struktur
```
app.py                 aplikasi Streamlit
.streamlit/config.toml tema terang tetap (agar teks terbaca walau Windows/browser memakai mode gelap)
lstm_numpy.py          inferensi LSTM dengan NumPy (tanpa PyTorch)
model/                 hydrowatch_rain_lstm.pt (asli dari Colab), rain_lstm_weights.npz, rain_lstm_meta.json
evaluasi/              CSV dan PNG hasil run Notebook 3 + prediksi_test_lstm.csv
data/                  data Open-Meteo Surabaya 2022-2025 (untuk mode historis)
tools/konversi_pt_ke_npz.py   konversi ulang bila model dilatih ulang (butuh torch)
```

## Mengapa tanpa PyTorch?
Bobot LSTM dari file .pt diekspor ke .npz dan forward pass LSTM ditulis ulang dengan NumPy (persamaan gerbang i, f, g, o
standar PyTorch). Hasilnya sudah diverifikasi: selisih maksimum terhadap PyTorch 2,4e-7 mm pada 300 window acak,
10 puncak hujan test identik dengan tabel notebook, dan metrik test (MAE 0,2055; RMSE 0,7760; R2 0,1938) identik.
Keuntungannya: instalasi ringan, tidak bergantung pada versi Python yang didukung torch, dan mudah di-deploy ke Streamlit Cloud.

## Menjalankan di laptop (Windows)
Disarankan **Python 3.12** (atau 3.11). Python 3.14 masih baru; sebagian paket bisa belum punya wheel siap pakai.
```
cd folder\hydrowatch_app
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501. Jalankan perintah dari dalam folder `hydrowatch_app` supaya `.streamlit/config.toml` terbaca. Jika `py -3.12` tidak ditemukan, instal Python 3.12 dari python.org lalu ulangi.

## Deploy ke Streamlit Community Cloud
1. Unggah isi folder ini ke repositori GitHub (boleh publik), dengan app.py di root.
2. Di share.streamlit.io: Create app -> pilih repo, branch, file `app.py`.
3. Advanced settings -> Python version **3.12** -> Deploy.

## Batasan yang harus disebut di laporan
- Model dilatih pada data Historical Weather API (reanalisis), sedangkan input real-time dari Forecast API. Sumbernya tidak identik.
- Satu titik grid (-7,276; 112,786): prediksi hujan sama untuk seluruh Surabaya.
- Model tidak pernah memprediksi >= 5 mm/jam di data test (POD 0); keluaran ditampilkan sebagai "kecenderungan".
- Indikator risiko banjir memakai ambang elevasi asumsi dan belum divalidasi dengan data kejadian genangan.
