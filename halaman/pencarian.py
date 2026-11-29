import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.boolean import bangun_indeks, boolean_search
from src.preprocessing import preprocess, preprocess_steps
from src.ranking import rank
from src.vsm import audit_vsm, bangun_vsm, vsm_skor

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "dataset.csv"
QRELS_PATH = ROOT / "evaluation" / "qrels.json"
MAKS_BOOLEAN_TAMPIL = 50


@st.cache_resource(show_spinner=False)
def _muat_mesin(dataset_path_str):
    df = pd.read_csv(dataset_path_str, dtype=str, keep_default_na=False)
    for col in ("doc_id", "title", "category", "content"):
        if col not in df.columns:
            raise ValueError(f"Kolom wajib '{col}' tidak ditemukan pada dataset.")
    for opt in ("author", "year", "source_url"):
        if opt not in df.columns:
            df[opt] = ""

    dok_map = {}
    dok_token = {}
    judul_token = {}
    for row in df.to_dict("records"):
        doc_id = row["doc_id"]
        dok_map[doc_id] = row
        dok_token[doc_id] = preprocess(row["content"])
        judul_token[doc_id] = preprocess(row["title"])

    indeks_boolean = bangun_indeks(dok_token)
    model_vsm = bangun_vsm(dok_token)
    semua_ids = list(dok_map.keys())
    return dok_map, dok_token, judul_token, indeks_boolean, model_vsm, semua_ids


@st.cache_data(show_spinner=False)
def _muat_qrels(qrels_path_str):
    path_obj = Path(qrels_path_str)
    if not path_obj.exists():
        return []
    data = json.loads(path_obj.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data.get("queries", [])
    if isinstance(data, list):
        return data
    return []


def _ekstrak_sinopsis(title, content):
    awalan = f"{title}."
    if content.startswith(awalan):
        return content[len(awalan):].strip()
    return content


def _cuplikan_sorot(teks, kata_kunci, maks_karakter=280):
    sinopsis = teks.strip()
    if not sinopsis:
        return ""

    kata_bersih = [re.escape(k) for k in dict.fromkeys(kata_kunci) if len(k) >= 2]
    posisi_awal = 0
    if kata_bersih:
        pola = re.compile(r"\b(" + "|".join(kata_bersih) + r")\w*", re.IGNORECASE)
        cocok = pola.search(sinopsis)
        if cocok and cocok.start() > 100:
            posisi_awal = max(0, cocok.start() - 60)

    potongan = sinopsis[posisi_awal:posisi_awal + maks_karakter]
    if posisi_awal > 0:
        potongan = "..." + potongan
    if posisi_awal + maks_karakter < len(sinopsis):
        potongan = potongan.rstrip() + "..."

    if not kata_bersih:
        return html.escape(potongan)

    pola_sorot = re.compile(r"\b(" + "|".join(kata_bersih) + r"\w*)\b", re.IGNORECASE)
    bagian = []
    terakhir = 0
    for m in pola_sorot.finditer(potongan):
        bagian.append(html.escape(potongan[terakhir:m.start()]))
        bagian.append(
            "<mark style='background-color:#FEF3C7;color:#92400E;padding:0 3px;border-radius:3px;'>"
            + html.escape(m.group(0))
            + "</mark>"
        )
        terakhir = m.end()
    bagian.append(html.escape(potongan[terakhir:]))
    return "".join(bagian)


def _istilah_sorot_dari_query(query, metode):
    if metode == "Boolean":
        bagian = [
            b for b in query.split()
            if b not in ("AND", "OR", "NOT") and b.lower() not in ("and", "or", "not")
        ]
        istilah = []
        for b in bagian:
            istilah.extend(preprocess(b, {"stemming": False}))
            istilah.extend(preprocess(b))
        return list(dict.fromkeys(istilah))
    mentah = preprocess(query, {"stemming": False})
    stem = preprocess(query)
    return list(dict.fromkeys(mentah + stem))


def _jalankan_pencarian(query, metode, top_k, dok_token, judul_token, indeks_boolean, model_vsm, semua_ids):
    mulai = time.perf_counter()
    if metode == "Boolean":
        hasil_bool = boolean_search(query, indeks_boolean, semua_ids)
        durasi_ms = (time.perf_counter() - mulai) * 1000.0
        return {
            "metode": "Boolean",
            "query": query,
            "top_k": top_k,
            "durasi_ms": durasi_ms,
            "doc_ids": hasil_bool["doc_ids"],
            "peringatan": hasil_bool["peringatan"],
            "galat": hasil_bool["galat"],
            "ranking": [],
            "query_tokens": [],
        }

    if not query or not query.strip():
        return {
            "metode": "VSM",
            "query": query,
            "top_k": top_k,
            "durasi_ms": (time.perf_counter() - mulai) * 1000.0,
            "doc_ids": [],
            "peringatan": [],
            "galat": "Query kosong. Masukkan kata kunci pencarian.",
            "ranking": [],
            "query_tokens": [],
        }

    steps = preprocess_steps(query)
    query_tokens = steps["stem"]
    peringatan = []

    if not query_tokens:
        return {
            "metode": "VSM",
            "query": query,
            "top_k": top_k,
            "durasi_ms": (time.perf_counter() - mulai) * 1000.0,
            "doc_ids": [],
            "peringatan": [],
            "galat": (
                "Semua istilah query terhapus saat preprocessing (misalnya hanya berisi stopword "
                "atau karakter tunggal), sehingga vektor query bernilai nol."
            ),
            "ranking": [],
            "query_tokens": [],
        }

    hasil_vsm = vsm_skor(query_tokens, model_vsm)
    if hasil_vsm["tidak_dikenal"]:
        peringatan.append(
            "Istilah berikut tidak ditemukan di kosakata koleksi dan diabaikan: "
            + ", ".join(hasil_vsm["tidak_dikenal"])
        )

    ranking = rank(
        hasil_vsm["skor"],
        k=top_k,
        judul_token=judul_token,
        query_token=query_tokens,
    )
    durasi_ms = (time.perf_counter() - mulai) * 1000.0

    return {
        "metode": "VSM",
        "query": query,
        "top_k": top_k,
        "durasi_ms": durasi_ms,
        "doc_ids": [d for d, _ in ranking],
        "peringatan": peringatan,
        "galat": None,
        "ranking": ranking,
        "query_tokens": query_tokens,
    }


st.markdown(
    """
    <style>
    .digilib-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E4DE;
        border-radius: 6px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .digilib-title {
        font-family: Georgia, serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: #1A202C;
        margin: 4px 0 6px 0;
    }
    .digilib-meta {
        font-size: 0.86rem;
        color: #5E6A75;
        margin-bottom: 8px;
    }
    .digilib-mono {
        font-family: Consolas, monospace;
        font-size: 0.85rem;
    }
    .digilib-score {
        font-family: Consolas, monospace;
        font-size: 0.84rem;
        font-weight: 600;
        color: #B45309;
    }
    .digilib-badge-rel {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        background-color: #DCFCE7;
        color: #166534;
        margin-left: 8px;
    }
    .digilib-badge-nonrel {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        background-color: #F3F4F6;
        color: #5E6A75;
        margin-left: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Pencarian Buku Digital")
st.caption("Telusuri koleksi buku ilmu komputer dan rekayasa perangkat lunak menggunakan VSM (TF-IDF) atau Boolean Retrieval.")

if not DATASET_PATH.exists():
    st.error("Berkas data/dataset.csv belum tersedia di repositori.")
    st.stop()

try:
    with st.spinner("Memuat indeks pencarian..."):
        dok_map, dok_token, judul_token, indeks_boolean, model_vsm, semua_ids = _muat_mesin(str(DATASET_PATH))
except Exception as exc:
    st.error(f"Gagal menyiapkan indeks pencarian: {exc}")
    st.stop()

qrels_daftar = _muat_qrels(str(QRELS_PATH))

sumber_query = "Query bebas"
if qrels_daftar:
    sumber_query = st.radio(
        "Sumber query",
        ["Query bebas", "Pilih dari 10 query uji"],
        horizontal=True,
    )

metode = st.radio(
    "Metode pencarian",
    ["VSM", "Boolean"],
    horizontal=True,
)

query_terpilih_obj = None
if sumber_query == "Pilih dari 10 query uji" and qrels_daftar:
    query_terpilih_obj = st.selectbox(
        "Pilih query uji",
        qrels_daftar,
        format_func=lambda q: f"{q['query_id']}: {q['query_text']} (Boolean: {q['boolean_query']})",
    )
    query_default = (
        query_terpilih_obj["boolean_query"]
        if metode == "Boolean"
        else query_terpilih_obj["query_text"]
    )
    st.text_input("Query aktif", value=query_default, disabled=True)
    query_input = query_default
else:
    placeholder_q = (
        "Contoh: python AND data NOT web"
        if metode == "Boolean"
        else "Contoh: normalisasi basis data relasional"
    )
    query_input = st.text_input("Masukkan query", placeholder=placeholder_q)

if metode == "VSM":
    top_k = st.radio("Jumlah hasil (Top-K)", [5, 10], horizontal=True, format_func=lambda k: f"Top-{k}")
else:
    top_k = 50
    st.caption("Boolean: tanpa skor dan tanpa peringkat. Operator yang dikenali hanya huruf kapital: AND, OR, NOT.")

cari_diklik = st.button("Cari", type="primary")

if cari_diklik or query_terpilih_obj is not None:
    if cari_diklik or st.session_state.get("pencarian_terakhir") is None or (
        query_terpilih_obj is not None
        and (
            st.session_state["pencarian_terakhir"].get("query") != query_input
            or st.session_state["pencarian_terakhir"].get("metode") != metode
        )
    ):
        hasil_cari = _jalankan_pencarian(
            query_input,
            metode,
            top_k,
            dok_token,
            judul_token,
            indeks_boolean,
            model_vsm,
            semua_ids,
        )
        hasil_cari["qrel_id"] = query_terpilih_obj["query_id"] if query_terpilih_obj else None
        hasil_cari["relevan_set"] = (
            set(query_terpilih_obj.get("relevant_doc_ids", []))
            if query_terpilih_obj
            else None
        )
        st.session_state["pencarian_terakhir"] = hasil_cari

hasil = st.session_state.get("pencarian_terakhir")

if hasil is None:
    st.info("Masukkan query dan tekan tombol Cari untuk menampilkan hasil.")
    st.stop()

for warn in hasil["peringatan"]:
    st.warning(warn)

if hasil["galat"]:
    st.error(hasil["galat"])
    st.stop()

istilah_sorot = _istilah_sorot_dari_query(hasil["query"], hasil["metode"])

if hasil["metode"] == "Boolean":
    total_cocok = len(hasil["doc_ids"])
    st.subheader(f"Hasil Boolean ({total_cocok} dokumen cocok)")
    st.caption(
        f"Waktu pencarian: {hasil['durasi_ms']:.2f} ms | "
        f"Boolean: tanpa skor, diurutkan menurut doc_id (ditampilkan maksimal {MAKS_BOOLEAN_TAMPIL} dokumen pertama)."
    )
    if total_cocok == 0:
        st.info("Tidak ada dokumen yang memenuhi ekspresi Boolean tersebut.")
    else:
        tampil_ids = hasil["doc_ids"][:MAKS_BOOLEAN_TAMPIL]
        relevan_set = hasil.get("relevan_set")
        for doc_id in tampil_ids:
            dok = dok_map[doc_id]
            sinopsis = _ekstrak_sinopsis(dok["title"], dok["content"])
            cuplikan = _cuplikan_sorot(sinopsis, istilah_sorot)
            badge_rel = ""
            if relevan_set is not None:
                if doc_id in relevan_set:
                    badge_rel = "<span class='digilib-badge-rel'>Relevan (qrels)</span>"
                else:
                    badge_rel = "<span class='digilib-badge-nonrel'>Tidak relevan</span>"
            penulis = dok["author"] or "-"
            tahun = dok["year"] or "-"
            st.markdown(
                f"""
                <div class="digilib-card">
                    <div>
                        <span class="digilib-mono">{html.escape(doc_id)}</span>
                        &nbsp;|&nbsp;
                        <span class="digilib-score">Boolean: tanpa skor</span>
                        {badge_rel}
                    </div>
                    <div class="digilib-title">{html.escape(dok["title"])}</div>
                    <div class="digilib-meta">
                        Penulis: {html.escape(penulis)} | Tahun: {html.escape(tahun)} | Subkategori: {html.escape(dok["category"])}
                    </div>
                    <div style="font-size:0.93rem;line-height:1.55;color:#1A202C;">{cuplikan}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    ranking = hasil["ranking"]
    st.subheader(f"Hasil VSM (Top-{hasil['top_k']}, {len(ranking)} dokumen ditampilkan)")
    st.caption(
        f"Waktu pencarian: {hasil['durasi_ms']:.2f} ms | "
        f"Token query terindeks: {' '.join(hasil['query_tokens'])}"
    )

    if not ranking:
        st.info("Tidak ada dokumen dengan skor kemiripan lebih dari 0.")
        st.stop()

    relevan_set = hasil.get("relevan_set")
    if relevan_set is not None:
        top5_ids = [d for d, _ in ranking[:5]]
        p_at_5 = sum(1 for d in top5_ids if d in relevan_set) / 5.0
        st.info(
            f"Query uji {hasil['qrel_id']}: P@5 pada hasil ini = {p_at_5:.4f} "
            f"({sum(1 for d in top5_ids if d in relevan_set)} dari 5 teratas relevan menurut qrels)."
        )

    for idx, (doc_id, skor) in enumerate(ranking, start=1):
        dok = dok_map[doc_id]
        sinopsis = _ekstrak_sinopsis(dok["title"], dok["content"])
        cuplikan = _cuplikan_sorot(sinopsis, istilah_sorot)
        badge_rel = ""
        if relevan_set is not None:
            if doc_id in relevan_set:
                badge_rel = "<span class='digilib-badge-rel'>Relevan (qrels)</span>"
            else:
                badge_rel = "<span class='digilib-badge-nonrel'>Tidak relevan</span>"
        penulis = dok["author"] or "-"
        tahun = dok["year"] or "-"
        st.markdown(
            f"""
            <div class="digilib-card">
                <div>
                    <span class="digilib-score">#{idx} &nbsp;|&nbsp; Cosine: {skor:.4f}</span>
                    &nbsp;|&nbsp;
                    <span class="digilib-mono">{html.escape(doc_id)}</span>
                    {badge_rel}
                </div>
                <div class="digilib-title">{html.escape(dok["title"])}</div>
                <div class="digilib-meta">
                    Penulis: {html.escape(penulis)} | Tahun: {html.escape(tahun)} | Subkategori: {html.escape(dok["category"])}
                </div>
                <div style="font-size:0.93rem;line-height:1.55;color:#1A202C;">{cuplikan}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if relevan_set is None:
        with st.expander("Mode Evaluasi Langsung (Hitung Precision@5)", expanded=False):
            st.caption("Tandai dokumen relevan pada Top-5 di bawah ini untuk menghitung P@5 secara langsung.")
            top5 = ranking[:5]
            jumlah_centang = 0
            for idx, (doc_id, skor) in enumerate(top5, start=1):
                dok = dok_map[doc_id]
                kunci_cek = f"live_eval_{hasil['query']}_{doc_id}"
                if st.checkbox(f"#{idx} {doc_id}: {dok['title']} (Cosine: {skor:.4f})", key=kunci_cek):
                    jumlah_centang += 1
            st.metric("Precision@5 Langsung", f"{jumlah_centang / 5.0:.4f}")

    with st.expander("Audit Perhitungan Dokumen Hasil (TF, DF, IDF, Bobot, Cosine)", expanded=False):
        opsi_hasil = [d for d, _ in ranking]
        doc_audit = st.selectbox(
            "Pilih dokumen hasil untuk diaudit",
            opsi_hasil,
            format_func=lambda d: f"{d}: {dok_map[d]['title']}",
        )
        rincian_audit = audit_vsm(hasil["query_tokens"], doc_audit, model_vsm)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Dot Product", f"{rincian_audit['dot_product']:.6f}")
        m2.metric("Norma Query ||q||", f"{rincian_audit['norma_query']:.6f}")
        m3.metric("Norma Dokumen ||d||", f"{rincian_audit['norma_dok']:.6f}")
        m4.metric("Skor Cosine", f"{rincian_audit['cosine']:.6f}")

        df_audit = pd.DataFrame([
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
            for r in rincian_audit["rincian"]
        ])
        st.dataframe(df_audit, hide_index=True, width="stretch")
