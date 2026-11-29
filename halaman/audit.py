from pathlib import Path

import pandas as pd
import streamlit as st

from src.preprocessing import preprocess
from src.vsm import audit_vsm, bangun_vsm

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "dataset.csv"


@st.cache_resource(show_spinner=False)
def _muat_model_audit(dataset_path_str):
    df = pd.read_csv(dataset_path_str, dtype=str, keep_default_na=False)
    for col in ("doc_id", "title", "content"):
        if col not in df.columns:
            raise ValueError(f"Kolom wajib '{col}' tidak ditemukan pada dataset.")
    dok_map = {}
    dok_token = {}
    for row in df.to_dict("records"):
        doc_id = row["doc_id"]
        dok_map[doc_id] = row
        dok_token[doc_id] = preprocess(row["content"])
    return dok_map, bangun_vsm(dok_token)


st.title("Audit Perhitungan VSM")
st.caption("Telusuri nilai TF, DF, IDF, bobot query dan dokumen, dot product, norma vektor, serta skor Cosine Similarity untuk satu pasangan query dan dokumen.")

if not DATASET_PATH.exists():
    st.error("Berkas data/dataset.csv belum tersedia di repositori.")
    st.stop()

try:
    with st.spinner("Memuat model VSM koleksi..."):
        dok_map, model_vsm = _muat_model_audit(str(DATASET_PATH))
except Exception as exc:
    st.error(f"Gagal memuat koleksi: {exc}")
    st.stop()

query_teks = st.text_input(
    "Query untuk diaudit",
    value="pemrograman python basis data",
    placeholder="Masukkan query teks bebas",
)

opsi_dok = list(dok_map.keys())
doc_terpilih = st.selectbox(
    "Pilih dokumen",
    opsi_dok,
    format_func=lambda d: f"{d}: {dok_map[d]['title']}",
)

if not query_teks.strip():
    st.info("Masukkan query terlebih dahulu untuk melihat rincian perhitungan.")
    st.stop()

query_tokens = preprocess(query_teks)
if not query_tokens:
    st.warning("Semua istilah query terhapus saat preprocessing, sehingga vektor query bernilai nol.")
    st.stop()

hasil = audit_vsm(query_tokens, doc_terpilih, model_vsm)

if hasil["tidak_dikenal"]:
    st.warning("Istilah tidak ditemukan di kosakata koleksi (DF=0): " + ", ".join(hasil["tidak_dikenal"]))

st.caption(f"Total dokumen koleksi (N): {hasil['N']} | Token query terproses: {' '.join(query_tokens)}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Dot Product", f"{hasil['dot_product']:.6f}")
m2.metric("Norma Query ||q||", f"{hasil['norma_query']:.6f}")
m3.metric("Norma Dokumen ||d||", f"{hasil['norma_dok']:.6f}")
m4.metric("Skor Cosine", f"{hasil['cosine']:.6f}")

if hasil["rincian"]:
    df_rincian = pd.DataFrame([
        {
            "Istilah": r["term"],
            "TF(t,q)": r["tf_q"],
            "TF(t,d)": r["tf_d"],
            "DF(t)": r["df"],
            "IDF(t)": round(r["idf"], 6),
            "W(t,q)": round(r["w_q"], 6),
            "W(t,d)": round(r["w_d"], 6),
            "W(t,q) * W(t,d)": round(r["produk"], 6),
        }
        for r in hasil["rincian"]
    ])
    st.dataframe(df_rincian, hide_index=True, width="stretch")
else:
    st.info("Tidak ada istilah query yang berada di kosakata koleksi.")
