"""HydroWatch Surabaya: prediksi kecenderungan hujan t+1 (LSTM) + indikator risiko banjir rule-based.

Fondasi: aplikasi "Weather & Flood AI Indonesia" (tampilan cuaca Open-Meteo) milik kelompok.
Tambahan: model LSTM dari Notebook 3 (inferensi NumPy), indikator risiko berbasis aturan,
dan tab evaluasi model yang membaca hasil run asli (folder evaluasi/).
"""
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from lstm_numpy import RainLSTMNumpy

BASE = Path(__file__).parent
EVAL = BASE / "evaluasi"
TZ = "Asia/Jakarta"

st.set_page_config(page_title="HydroWatch Surabaya", page_icon="🌦️", layout="centered")

# ---------------------------------------------------------------- gaya (dari aplikasi awal)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: linear-gradient(180deg,#e8eef7 0%,#f4f6fa 48%,#e8edf5 100%); color:#1d2a3f; color-scheme: light;}
/* Cadangan jika tema gelap tetap aktif (mis. dipilih di menu Settings): paksa teks gelap dan input terang */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp summary,
[data-testid="stWidgetLabel"] *, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stMarkdownContainer"], .stTabs [data-baseweb="tab"] p, .stRadio label *, [data-testid="stExpander"] summary * {color:#1d2a3f;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color:#52607a;}
.stTabs [aria-selected="true"] p {color:#244c86; font-weight:700;}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="input"] input,
.stNumberInput button, [data-testid="stExpander"] details, [data-testid="stDateInput"] input {background:#ffffff !important; color:#1d2a3f !important; border-color:#cfd8e6 !important;}
.stNumberInput button svg {fill:#1d2a3f;}
[data-baseweb="select"] *, [data-baseweb="popover"] li {color:#1d2a3f;}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {background:#ffffff;}
div[data-testid="stMetric"] * {color:#1d2a3f;}
.block-container {max-width: 820px; padding-top: 1.2rem; padding-bottom: 2rem;}
#MainMenu, footer {visibility:hidden;}
.hero {background: linear-gradient(145deg,#173c76 0%,#345f9f 52%,#6b8dbb 100%);
 border-radius: 28px; padding: 24px 24px 20px; color: white;
 box-shadow: 0 18px 45px rgba(26,55,99,.20); margin-bottom: 14px;}
.brand {font-size:12px; letter-spacing:2px; font-weight:800; opacity:.82;}
.hero h1 {color:white; font-size:26px; line-height:1.15; margin:9px 0 4px; font-weight:800;}
.hero p {color:#e8f0ff; margin:0; font-size:13px;}
.weather-card {background: linear-gradient(155deg,#101a3c 0%,#202b63 58%,#394c88 100%);
 color:white; border-radius:26px; padding:24px; margin:12px 0 16px; box-shadow:0 16px 36px rgba(23,34,78,.22);}
.loc {font-size:14px; color:#d9e4ff; font-weight:600;}
.current {display:flex; align-items:center; justify-content:space-between; gap:10px; margin:18px 0;}
.condition {font-size:14px;color:#cbd8ff;margin-bottom:3px;}
.temp {font-size:52px; font-weight:700; line-height:1;}
.temp small {font-size:21px;vertical-align:top;}
.weather-icon {font-size:62px; filter:drop-shadow(0 8px 10px #080f2e);}
.substats {display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:16px;}
.stat {background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.10);padding:11px;border-radius:14px;}
.stat b {display:block;font-size:16px;color:white;}
.stat span {font-size:10px;color:#cbd8ff;}
.section {font-size:17px;font-weight:800;color:#1d3154;margin:18px 2px 10px;}
.badge {display:inline-block;font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;
 background:rgba(255,255,255,.16);color:#fff;margin-right:6px;}
.risk {border-radius:22px;padding:20px 22px;color:white;margin:10px 0 14px;}
.risk h2 {color:white;margin:4px 0 2px;font-size:28px;}
.risk p {margin:0;font-size:13px;opacity:.92;color:#ffffff;}
.stButton>button {border-radius:14px;background:#244c86;color:white;border:0;font-weight:700;height:46px;}
.stButton>button:hover {background:#173c76;color:white;border:0;}
.note {font-size:11px;color:#64748b;line-height:1.5;margin-top:12px;}
div[data-testid="stMetric"] {background:#fff;border-radius:15px;padding:12px;border:1px solid #e6ebf2;}
@media (max-width:600px) {.hero h1{font-size:22px}.temp{font-size:44px}.weather-card{padding:20px}}
</style>
""", unsafe_allow_html=True)

GEO = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION = "https://api.open-meteo.com/v1/elevation"


# ---------------------------------------------------------------- sumber daya
@st.cache_resource
def load_model():
    return RainLSTMNumpy(BASE / "model")


@st.cache_data
def load_history():
    return pd.read_csv(BASE / "data" / "openmeteo_surabaya_2022_2025.csv", parse_dates=["time"])


@st.cache_data
def read_csv(name, **kw):
    return pd.read_csv(EVAL / name, **kw)


def _get(url, params, timeout=60):
    r = requests.get(url, params=params, timeout=timeout)
    if not r.ok:
        try:
            msg = r.json().get("reason", r.text)
        except Exception:
            msg = r.text
        raise RuntimeError(msg)
    return r.json()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_recent(lat, lon, hourly_vars):
    """Data per jam 2 hari terakhir + hari ini dari Open-Meteo Forecast API."""
    js = _get(FORECAST, {"latitude": lat, "longitude": lon, "hourly": ",".join(hourly_vars),
                         "past_days": 2, "forecast_days": 2, "timezone": TZ})
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    info = {k: js.get(k) for k in ("latitude", "longitude", "elevation")}
    return df, info


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_elevation(lat, lon):
    js = _get(ELEVATION, {"latitude": lat, "longitude": lon}, timeout=30)
    return float(js["elevation"][0])


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(name):
    js = _get(GEO, {"name": name, "count": 10, "language": "id", "format": "json", "countryCode": "ID"}, timeout=30)
    return js.get("results", [])


# ---------------------------------------------------------------- aturan dan label
def label_kecenderungan(mm):
    """Label kualitatif untuk keluaran LSTM. Sengaja tidak memakai kelas 'lebat'
    karena model tidak pernah memprediksi >=5 mm/jam pada data uji."""
    if mm < 0.1:
        return "Cenderung tidak hujan", "🌤️"
    if mm < 0.5:
        return "Kecenderungan hujan sangat ringan", "🌦️"
    if mm < 1.0:
        return "Kecenderungan hujan ringan", "🌧️"
    return "Kecenderungan hujan meningkat", "🌧️"


# Kelas intensitas hujan per jam (sesuai ambang yang dipakai di Notebook 3)
KELAS_JAM = [(0.1, 0, "Tidak hujan"), (5, 1, "Ringan"), (10, 2, "Sedang"), (20, 3, "Lebat"), (np.inf, 4, "Sangat lebat")]
# Kelas akumulasi hujan harian BMKG (mm/hari)
KELAS_HARI = [(0.5, 0, "Tidak hujan"), (20, 1, "Ringan"), (50, 2, "Sedang"), (100, 3, "Lebat"), (np.inf, 4, "Sangat lebat/ekstrem")]
# Asumsi prototipe untuk kelas elevasi (BUKAN ambang baku)
ELEV_RULES = [(5, 1, "Rendah (< 5 m)"), (10, 0, "Sedang (5–10 m)"), (np.inf, -1, "Relatif tinggi (≥ 10 m)")]
RISK_LABEL = {0: ("Rendah", "#2f855a"), 1: ("Rendah", "#2f855a"), 2: ("Sedang", "#b7791f"),
              3: ("Tinggi", "#c05621"), 4: ("Sangat tinggi", "#c53030"), 5: ("Sangat tinggi", "#c53030")}


def kelas(v, rules):
    for batas, skor, nama in rules:
        if v < batas:
            return skor, nama
    return rules[-1][1], rules[-1][2]


def indikator_risiko(akum24, maks_jam, prediksi_t1, elev):
    s24, n24 = kelas(akum24 + prediksi_t1, KELAS_HARI)
    sj, nj = kelas(max(maks_jam, prediksi_t1), KELAS_JAM)
    s_hujan = max(s24, sj)
    s_elev, n_elev = kelas(elev, ELEV_RULES)
    skor = 0 if s_hujan == 0 else int(np.clip(s_hujan + s_elev, 0, 5))
    return {"skor": skor, "s24": (s24, n24), "sj": (sj, nj), "s_hujan": s_hujan, "elev": (s_elev, n_elev)}


def plot_hujan(x_obs, y_obs, t_pred=None, y_pred=None, y_aktual=None, y_nwp=None, height=260):
    fig = go.Figure(go.Bar(x=x_obs, y=y_obs, marker_color="#6aa6d8", name="Input 24 jam (Open-Meteo)"))
    if t_pred is not None:
        fig.add_trace(go.Bar(x=[t_pred], y=[y_pred], marker_color="#e07a1f", name="LSTM t+1"))
    if y_aktual is not None:
        fig.add_trace(go.Scatter(x=[t_pred], y=[y_aktual], mode="markers", marker=dict(size=13, color="#1d3154", symbol="x"),
                                 name="Aktual (data historis)"))
    if y_nwp is not None:
        fig.add_trace(go.Scatter(x=[t_pred], y=[y_nwp], mode="markers", marker=dict(size=12, color="#6b46c1", symbol="diamond"),
                                 name="Prakiraan numerik Open-Meteo"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=5), paper_bgcolor="white", plot_bgcolor="white",
                      barmode="overlay", legend=dict(orientation="h", y=-0.25),
                      xaxis=dict(tickformat="%d/%m %H:%M", showgrid=False), yaxis=dict(title="mm/jam", gridcolor="#edf1f6"))
    return fig


# ---------------------------------------------------------------- header
model = load_model()
meta = model.meta
st.markdown(f"""
<div class="hero">
 <div class="brand">HYDROWATCH SURABAYA · PROTOTIPE AKADEMIK</div>
 <h1>Kecenderungan Hujan 1 Jam ke Depan<br>& Indikator Risiko Banjir</h1>
 <p>Model LSTM dilatih dari data Open-Meteo 2022–2025 untuk satu titik grid Surabaya
 ({meta['grid_cell'][0]:.3f}; {meta['grid_cell'][1]:.3f}). Indikator banjir berbasis aturan, bukan keluaran model.</p>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_risk, tab_eval, tab_cuaca = st.tabs(
    ["🌧️ Prediksi hujan (LSTM)", "🌊 Indikator risiko banjir", "📊 Evaluasi model", "🌦️ Cuaca wilayah lain"])

# ================================================================ TAB 1: prediksi LSTM
with tab_pred:
    sumber = st.radio("Sumber data input", ["Real-time (Open-Meteo, 24 jam terakhir)", "Uji ulang pada data historis 2022–2025"],
                      horizontal=True)
    W = model.window
    hv = meta["hourly_vars"]

    if sumber.startswith("Real-time"):
        if st.button("Ambil data terbaru dan prediksi", width="stretch"):
            try:
                with st.spinner("Mengambil data Open-Meteo..."):
                    raw, info = fetch_recent(meta["latitude"], meta["longitude"], tuple(hv))
                now = pd.Timestamp.now(tz=TZ).floor("h").tz_localize(None)
                past = raw[raw.time <= now].dropna(subset=hv)
                inp = past.tail(W)
                y, t_target = model.prediksi_jam_berikutnya(inp)
                nwp = raw.loc[raw.time == t_target, "precipitation"]
                st.session_state.pred = {
                    "mode": "realtime", "inp": inp, "y": y, "t": t_target, "info": info,
                    "nwp": float(nwp.iloc[0]) if len(nwp) and pd.notna(nwp.iloc[0]) else None,
                    "akum24": float(inp.precipitation.sum()), "maks3": float(inp.precipitation.tail(3).max()),
                }
            except Exception as e:
                st.error(f"Data real-time belum dapat diambil atau diproses: {e}. "
                         "Gunakan mode 'Uji ulang pada data historis' untuk mencoba model tanpa internet.")
    else:
        hist = load_history()
        c1, c2 = st.columns([1.4, 1])
        d_min, d_max = hist.time.iloc[W].date(), (hist.time.iloc[-1] - pd.Timedelta(hours=1)).date()
        with c1:
            d = st.date_input("Tanggal target", value=date(2025, 11, 5), min_value=d_min, max_value=d_max)
        with c2:
            h = st.selectbox("Jam target (WIB)", list(range(24)), index=14, format_func=lambda x: f"{x:02d}:00")
        st.caption("Periode test (tidak dipakai saat training/tuning): 27 Mei – 31 Des 2025. "
                   "Tanggal sebelum itu termasuk data train/validasi sehingga hasilnya terlalu optimistis.")
        if st.button("Jalankan prediksi pada data historis", width="stretch"):
            t_target = pd.Timestamp(datetime.combine(d, datetime.min.time())) + pd.Timedelta(hours=h)
            inp = hist[hist.time < t_target].tail(W)
            try:
                y, t_chk = model.prediksi_jam_berikutnya(inp)
                act = hist.loc[hist.time == t_target, "precipitation"]
                st.session_state.pred = {
                    "mode": "historis", "inp": inp, "y": y, "t": t_chk,
                    "aktual": float(act.iloc[0]) if len(act) else None, "info": {"latitude": meta["grid_cell"][0],
                    "longitude": meta["grid_cell"][1], "elevation": 6.0},
                    "akum24": float(inp.precipitation.sum()), "maks3": float(inp.precipitation.tail(3).max()),
                    "subset": "test" if t_target >= pd.Timestamp("2025-05-27") else "train/validasi",
                }
            except Exception as e:
                st.error(f"Prediksi gagal: {e}")

    p = st.session_state.get("pred")
    if p:
        label, icon = label_kecenderungan(p["y"])
        last = p["inp"].iloc[-1]
        mode_txt = "Real-time" if p["mode"] == "realtime" else f"Data historis ({p.get('subset')})"
        st.markdown(f"""
        <div class="weather-card">
          <div class="loc">📍 Surabaya · titik grid {p['info']['latitude']:.3f}; {p['info']['longitude']:.3f}
          · elevasi grid {p['info']['elevation']:.0f} m</div>
          <div class="current">
            <div><div class="condition"><span class="badge">LSTM</span><span class="badge">{mode_txt}</span></div>
            <div class="condition">Perkiraan untuk {p['t']:%d %b %Y, %H:00} WIB (1 jam ke depan)</div>
            <div class="temp">{p['y']:.2f}<small> mm</small></div>
            <div class="condition">{label}</div></div>
            <div class="weather-icon">{icon}</div>
          </div>
          <div class="substats">
            <div class="stat"><b>{p['akum24']:.1f} mm</b><span>Hujan 24 jam terakhir</span></div>
            <div class="stat"><b>{last['temperature_2m']:.1f} °C</b><span>Suhu jam terakhir</span></div>
            <div class="stat"><b>{last['relative_humidity_2m']:.0f}%</b><span>Kelembapan jam terakhir</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.warning("**Batas kemampuan model (dari data uji 2025):** model tidak pernah memprediksi hujan ≥ 5 mm/jam "
                   "(POD = 0 untuk kejadian sedang dan lebat); pada 10 puncak hujan uji, prediksi hanya 5–22% dari nilai aktual "
                   "dan respons cenderung tertinggal satu jam. Gunakan angka ini sebagai **kecenderungan**, bukan peringatan hujan lebat.")

        st.plotly_chart(plot_hujan(p["inp"].time, p["inp"].precipitation, p["t"], p["y"],
                                   p.get("aktual"), p.get("nwp")), width="stretch", config={"displayModeBar": False})
        if p["mode"] == "historis" and p.get("aktual") is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediksi LSTM", f"{p['y']:.2f} mm")
            c2.metric("Aktual (Open-Meteo)", f"{p['aktual']:.1f} mm")
            c3.metric("Persistence (jam terakhir)", f"{p['inp'].precipitation.iloc[-1]:.1f} mm")
        if p["mode"] == "realtime":
            with st.expander("Catatan data real-time dan pembanding"):
                if p.get("nwp") is not None:
                    st.write(f"Prakiraan numerik Open-Meteo (model cuaca, bukan AI kelompok) untuk jam yang sama: "
                             f"**{p['nwp']:.1f} mm**.")
                st.write("Model dilatih dengan data **Historical Weather API** (reanalisis), sedangkan input real-time diambil dari "
                         "**Forecast API** (analisis/prakiraan jangka pendek model cuaca). Sumber dan resolusi grid keduanya dapat "
                         "berbeda, sehingga kinerja real-time belum tentu sama dengan hasil uji.")
        with st.expander("Lihat 24 jam data input"):
            st.dataframe(p["inp"].reset_index(drop=True), hide_index=True)
    else:
        st.info("Tekan tombol di atas untuk menjalankan model.")

# ================================================================ TAB 2: indikator risiko
with tab_risk:
    st.markdown('<div class="section">Indikator risiko genangan/banjir (berbasis aturan)</div>', unsafe_allow_html=True)
    st.caption("Indikator ini **bukan keluaran model AI** dan **belum divalidasi** terhadap catatan kejadian banjir. "
               "Ia menggabungkan hujan (observasi 24 jam + prediksi LSTM) dengan elevasi titik dari DEM.")

    lok = st.radio("Titik yang dinilai", ["Titik grid model", "Cari nama tempat di Surabaya", "Masukkan koordinat"],
                   horizontal=True)
    lat, lon = meta["grid_cell"]
    if lok == "Cari nama tempat di Surabaya":
        q = st.text_input("Nama tempat (mis. Rungkut, Gubeng)", "Gubeng")
        try:
            hasil = [r for r in geocode(q.strip()) if -7.40 <= r["latitude"] <= -7.15 and 112.55 <= r["longitude"] <= 112.90]
        except Exception as e:
            hasil = []
            st.error(f"Pencarian gagal: {e}")
        if hasil:
            i = st.selectbox("Pilih hasil", range(len(hasil)),
                             format_func=lambda k: f"{hasil[k]['name']} — {hasil[k].get('admin2', '')} ({hasil[k]['latitude']:.3f}; {hasil[k]['longitude']:.3f})")
            lat, lon = hasil[i]["latitude"], hasil[i]["longitude"]
        else:
            st.info("Tidak ada hasil di dalam kotak wilayah Surabaya; memakai titik grid model.")
    elif lok == "Masukkan koordinat":
        c1, c2 = st.columns(2)
        lat = c1.number_input("Lintang", value=float(lat), min_value=-7.40, max_value=-7.15, format="%.4f")
        lon = c2.number_input("Bujur", value=float(lon), min_value=112.55, max_value=112.90, format="%.4f")

    try:
        elev_api = fetch_elevation(round(lat, 4), round(lon, 4))
        st.caption(f"Elevasi dari Open-Meteo Elevation API (Copernicus DEM GLO-90): **{elev_api:.0f} m**")
    except Exception as e:
        elev_api = 6.0
        st.caption(f"Elevasi API tidak dapat diakses ({type(e).__name__}); nilai awal memakai elevasi grid model 6 m.")
    elev = st.number_input("Elevasi dipakai (m, bisa dikoreksi manual)", value=float(elev_api), step=0.5)

    p = st.session_state.get("pred")
    if p:
        st.caption(f"Hujan diambil dari tab Prediksi ({'real-time' if p['mode'] == 'realtime' else 'data historis'}, "
                   f"target {p['t']:%d %b %Y %H:00}). Hujan model berlaku untuk satu titik grid, sehingga sama untuk seluruh kota.")
        akum, maks, yp = p["akum24"], p["maks3"], p["y"]
    else:
        st.caption("Belum ada prediksi; isi skenario hujan secara manual.")
        akum, maks, yp = 0.0, 0.0, 0.0
    c1, c2, c3 = st.columns(3)
    akum = c1.number_input("Hujan 24 jam terakhir (mm)", value=float(round(akum, 1)), min_value=0.0, step=1.0)
    maks = c2.number_input("Maks hujan per jam, 3 jam terakhir (mm)", value=float(round(maks, 1)), min_value=0.0, step=0.5)
    yp = c3.number_input("Prediksi LSTM t+1 (mm)", value=float(round(yp, 2)), min_value=0.0, step=0.1)

    r = indikator_risiko(akum, maks, yp, elev)
    nama, warna = RISK_LABEL[r["skor"]]
    st.markdown(f"""
    <div class="risk" style="background:{warna}">
      <p>INDIKATOR RISIKO (RULE-BASED)</p><h2>{nama}</h2>
      <p>Skor {r['skor']} dari 5 · Hujan: {r['s24'][1]} (24 jam + t+1), intensitas {r['sj'][1].lower()} ·
      Elevasi: {r['elev'][1]}</p>
    </div>""", unsafe_allow_html=True)

    with st.expander("Aturan yang dipakai (transparan)", expanded=False):
        st.markdown("""
1. **Skor hujan** = nilai terbesar dari:
   - kelas akumulasi (hujan 24 jam terakhir + prediksi LSTM t+1), kategori hujan harian BMKG:
     < 0,5 mm = 0; 0,5–20 = 1 (ringan); 20–50 = 2 (sedang); 50–100 = 3 (lebat); ≥ 100 = 4 (sangat lebat/ekstrem);
   - kelas intensitas per jam (maks 3 jam terakhir atau prediksi t+1): < 0,1 = 0; 0,1–5 = 1; 5–10 = 2; 10–20 = 3; ≥ 20 = 4.
2. **Koreksi elevasi** (asumsi prototipe, bukan ambang baku): < 5 m = +1; 5–10 m = 0; ≥ 10 m = −1.
3. **Skor akhir** = skor hujan + koreksi elevasi, dibatasi 0–5; jika skor hujan 0, skor akhir 0.
   0–1 Rendah, 2 Sedang, 3 Tinggi, 4–5 Sangat tinggi.

**Yang belum diperhitungkan:** kapasitas drainase dan saluran, pasang surut (penting di Surabaya utara/timur),
tutupan lahan/kedap air, kemiringan, dan hujan di hulu. Ambang elevasi dan pembobotan dipilih untuk prototipe
dan perlu dikalibrasi dengan data kejadian genangan (mis. catatan BPBD) sebelum dipakai.
        """)

# ================================================================ TAB 3: evaluasi
with tab_eval:
    st.markdown('<div class="section">1. Data dan pembagian (split kronologis 70/15/15)</div>', unsafe_allow_html=True)
    st.write("Sumber: Open-Meteo Historical Weather API, per jam, 1 Jan 2022 – 31 Des 2025 (35.064 jam), satu titik grid "
             "Surabaya (−7,276; 112,786; elevasi 6 m). Data reanalisis/model, **bukan** observasi stasiun. "
             "Target: presipitasi jam t+1. Scaler di-fit hanya pada data training.")
    st.dataframe(read_csv("pembagian_dataset.csv"), hide_index=True)
    st.image(str(EVAL / "pembagian_data.png"))

    st.markdown('<div class="section">2. Arsitektur model</div>', unsafe_allow_html=True)
    st.image(str(EVAL / "arsitektur_lstm.png"))
    c = meta["config"]
    st.write(f"Model terpilih: LSTM {c['layers']} lapis, {c['hidden']} unit tersembunyi, window {c['window']} jam, dropout "
             f"{c['dropout']}, learning rate {c['lr']}; 10 fitur per langkah waktu ({', '.join(meta['seq_features'])}). "
             "Kepala: Linear(64→16) → ReLU → Linear(16→1). Loss MSE, optimizer Adam, early stopping (patience 8).")

    st.markdown('<div class="section">3. Parameter tuning: 8 trial</div>', unsafe_allow_html=True)
    st.write("**LSTM** (dipilih berdasarkan RMSE validasi; peringkat 1 = terbaik)")
    st.dataframe(read_csv("lstm_8_trial.csv").round(4), hide_index=True)
    st.write("**Random Forest** (pembanding)")
    st.dataframe(read_csv("rf_8_trial.csv").round(4), hide_index=True)
    st.caption("Selisih RMSE_val antar-trial LSTM hanya ~1,3% dan tiap trial memakai satu seed, sehingga perbedaan kecil "
               "belum tentu nyata. Pada RF, kedalaman pohon yang lebih besar menurunkan MAE_train tetapi menaikkan MAE_val (overfitting).")

    st.markdown('<div class="section">4. Kurva loss training dan validasi</div>', unsafe_allow_html=True)
    st.image(str(EVAL / "loss_curve_8_trial.png"), caption="Kurva loss 8 trial LSTM")
    st.image(str(EVAL / "loss_curve_best.png"), caption="Kurva loss model terpilih")
    st.caption("Val loss turun hanya di epoch awal lalu mendatar (minimum epoch 16), sementara train loss terus turun. "
               "Celah train–val sebagian besar karena varians target validasi (musim hujan) lebih besar daripada training.")

    st.markdown('<div class="section">5. Hasil pada data test (27 Mei – 31 Des 2025)</div>', unsafe_allow_html=True)
    km = read_csv("metrik_test_kontinu.csv", index_col=0)
    st.dataframe(km.round(3))
    st.dataframe(read_csv("metrik_test_kejadian.csv").round(3), hide_index=True)
    st.dataframe(read_csv("galat_per_kelas_bmkg.csv").round(3), hide_index=True)

    pt = read_csv("prediksi_test_lstm.csv", parse_dates=["waktu_target"])
    bulan = sorted(pt.waktu_target.dt.to_period("M").astype(str).unique())
    b = st.select_slider("Deret waktu test per bulan", options=bulan, value="2025-11")
    sub = pt[pt.waktu_target.dt.to_period("M").astype(str) == b]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=sub.waktu_target, y=sub.aktual_mm, name="Aktual", marker_color="#6aa6d8"))
    fig.add_trace(go.Scatter(x=sub.waktu_target, y=sub.lstm_mm, name="LSTM", line=dict(color="#e07a1f", width=2)))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=5), paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.2), yaxis=dict(title="mm/jam", gridcolor="#edf1f6"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Deret prediksi test dihitung ulang dari file model dengan inferensi NumPy; MAE/RMSE/bias/R² hasilnya identik "
               "dengan tabel di atas (selisih < 10⁻⁶).")
    st.write("**10 puncak hujan pada data test**")
    st.dataframe(read_csv("10_puncak_hujan_test.csv").round(2), hide_index=True)

    st.markdown('<div class="section">6. Kesimpulan: berhasil dan gagal</div>', unsafe_allow_html=True)
    st.success("**Berhasil:** pipeline lengkap tanpa kebocoran data; LSTM terbaik pada MAE (0,206), RMSE (0,776) dan R² (0,19) "
               "dibanding Random Forest (RMSE 0,787) dan persistence (RMSE 1,006).")
    st.error("**Gagal:** tujuan peringatan hujan lebat tidak tercapai. POD = 0 untuk ≥ 5 dan ≥ 10 mm/jam, puncak hanya ~5–22% "
             "dari aktual, dan respons tertinggal. R² 0,19 berarti sebagian besar variasi hujan jam berikutnya belum terjelaskan.")

# ================================================================ TAB 4: aplikasi awal (cuaca)
with tab_cuaca:
    st.caption("Fitur aplikasi awal kelompok: tampilan cuaca Open-Meteo untuk wilayah mana pun di Indonesia. "
               "Bagian ini **tidak memakai model AI**.")

    @st.cache_data(ttl=1800, show_spinner=False)
    def weather(lat, lon, day, tz):
        d = datetime.strptime(day, "%Y-%m-%d").date()
        # Archive API tertinggal beberapa hari; tanggal dekat hari ini diambil dari Forecast API.
        url = ARCHIVE if d < date.today() - timedelta(days=7) else FORECAST
        js = _get(url, {"latitude": lat, "longitude": lon,
                        "hourly": "precipitation,rain,temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover",
                        "start_date": day, "end_date": day, "timezone": tz})
        h = js.get("hourly", {})
        if not h or "time" not in h:
            raise RuntimeError("Data per jam tidak tersedia.")
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"])
        return df, ("Riwayat cuaca" if d <= date.today() else "Prakiraan cuaca")

    a, b2 = st.columns([1.5, 1])
    place = a.text_input("Lokasi", "Surabaya", placeholder="Kota atau kabupaten")
    day = b2.date_input("Tanggal", value=date.today(), max_value=date.today() + timedelta(days=15), key="day_cuaca")
    hour = st.select_slider("Pilih jam", options=list(range(24)), value=datetime.now().hour, format_func=lambda x: f"{x:02d}:00")
    if st.button("Cari lokasi", width="stretch"):
        try:
            st.session_state.locs = geocode(place.strip())
            st.session_state.wres = None
            if not st.session_state.locs:
                st.error("Lokasi tidak ditemukan. Coba nama kota/kabupaten lain.")
        except Exception as e:
            st.error(f"Gagal mencari lokasi: {e}")
    if st.session_state.get("locs"):
        opts = st.session_state.locs
        chosen = st.selectbox("Pastikan lokasi yang dimaksud", range(len(opts)),
                              format_func=lambda i: f"{opts[i].get('name', '')} — {opts[i].get('admin1', '')}")
        if st.button("Tampilkan cuaca", width="stretch"):
            loc = opts[chosen]
            try:
                df, kind = weather(loc["latitude"], loc["longitude"], day.strftime("%Y-%m-%d"), loc.get("timezone", TZ))
                st.session_state.wres = {"df": df, "loc": loc, "kind": kind, "day": day, "hour": hour}
            except Exception as e:
                st.error(f"Data belum dapat diambil: {e}")
    res = st.session_state.get("wres")
    if res:
        df, loc = res["df"], res["loc"]
        sel = df[df.time.dt.hour == res["hour"]]
        row = sel.iloc[0] if not sel.empty else None
        g = lambda k: row[k] if row is not None else np.nan
        temp, rain, hum, wind = g("temperature_2m"), g("precipitation"), g("relative_humidity_2m"), g("wind_speed_10m")
        icon = "⛈️" if pd.notna(rain) and rain >= 5 else ("🌧️" if pd.notna(rain) and rain > 0 else "🌤️")
        fmt = lambda v, f: f.format(v) if pd.notna(v) else "--"
        st.markdown(f"""
        <div class="weather-card">
          <div class="loc">📍 {loc.get('name', '')} · {loc.get('admin1', 'Indonesia')}</div>
          <div class="current">
            <div><div class="condition">{res['kind']} · {res['day']:%d %B %Y} · {res['hour']:02d}:00</div>
            <div class="temp">{fmt(temp, '{:.0f}')}<small>°C</small></div>
            <div class="condition">{'Hujan' if pd.notna(rain) and rain > 0 else 'Cerah / berawan'}</div></div>
            <div class="weather-icon">{icon}</div>
          </div>
          <div class="substats">
            <div class="stat"><b>{fmt(rain, '{:.1f} mm')}</b><span>Presipitasi/jam</span></div>
            <div class="stat"><b>{fmt(hum, '{:.0f}%')}</b><span>Kelembapan</span></div>
            <div class="stat"><b>{fmt(wind, '{:.1f} km/j')}</b><span>Kecepatan angin</span></div>
          </div>
        </div>""", unsafe_allow_html=True)
        rainfig = go.Figure(go.Bar(x=df.time, y=df.precipitation, marker_color="#6aa6d8"))
        rainfig.update_layout(height=200, margin=dict(l=10, r=10, t=5, b=5), paper_bgcolor="white", plot_bgcolor="white",
                              xaxis=dict(tickformat="%H:%M", dtick=3 * 3600, showgrid=False), yaxis=dict(title="mm", gridcolor="#edf1f6"))
        st.plotly_chart(rainfig, width="stretch", config={"displayModeBar": False})
        st.download_button("Unduh data cuaca (CSV)", df.to_csv(index=False).encode("utf-8"), "data_cuaca.csv", "text/csv")

st.markdown("""
<div class="note">Prototipe akademik (Kapita Selekta, Teknik Geofisika). Data: Open-Meteo (model dan reanalisis), bukan layanan resmi BMKG.
Prediksi hujan berlaku untuk satu titik grid Surabaya; indikator banjir berbasis aturan dan belum divalidasi.
Untuk peringatan dini resmi, rujuk BMKG dan BPBD.</div>
""", unsafe_allow_html=True)
