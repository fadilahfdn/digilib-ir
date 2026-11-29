import random

from src.boolean import bangun_indeks, boolean_search
from src.preprocessing import preprocess
from src.ranking import rank
from src.vsm import bangun_vsm, vsm_skor

VARIASI_PREPROCESSING = [
    (
        "V0",
        "Pipeline penuh (normalisasi istilah + stopword + stemming)",
        {"normalisasi_istilah": True, "stopword": True, "stemming": True},
    ),
    (
        "V1",
        "Tanpa stemming",
        {"normalisasi_istilah": True, "stopword": True, "stemming": False},
    ),
    (
        "V2",
        "Tanpa stopword removal",
        {"normalisasi_istilah": True, "stopword": False, "stemming": True},
    ),
    (
        "V3",
        "Tanpa normalisasi istilah teknis",
        {"normalisasi_istilah": False, "stopword": True, "stemming": True},
    ),
]


def _rata(nilai_daftar):
    return sum(nilai_daftar) / len(nilai_daftar) if nilai_daftar else 0.0


def bangun_indeks_koleksi(dokumen_mentah, config=None):
    """Proses seluruh dokumen dan bangun indeks Boolean serta model VSM."""
    dok_token = {
        doc_id: preprocess(data["content"], config=config)
        for doc_id, data in dokumen_mentah.items()
    }
    judul_token = {
        doc_id: preprocess(data["title"], config=config)
        for doc_id, data in dokumen_mentah.items()
    }
    return {
        "dok_token": dok_token,
        "judul_token": judul_token,
        "indeks_boolean": bangun_indeks(dok_token),
        "model_vsm": bangun_vsm(dok_token),
        "semua_ids": list(dokumen_mentah.keys()),
    }


def jalankan_vsm_query(query_text, indeks_bundle, config=None, k=None):
    """Jalankan satu query VSM dan kembalikan daftar (doc_id, skor) terurut."""
    q_tokens = preprocess(query_text, config=config)
    if not q_tokens:
        return []
    hasil = vsm_skor(q_tokens, indeks_bundle["model_vsm"])
    return rank(
        hasil["skor"],
        k=k,
        judul_token=indeks_bundle["judul_token"],
        query_token=q_tokens,
    )


def buat_pool_query(query_text, boolean_query, dokumen_mentah, bundle_v0, bundle_v1, seed=42):
    """Buat pool penilaian per PRD 4.5-C: Top-15 V0, Top-15 V1, maks 20 Boolean, dan 5 acak."""
    top15_v0 = [
        d for d, _ in jalankan_vsm_query(
            query_text, bundle_v0, config=VARIASI_PREPROCESSING[0][2], k=15
        )
    ]
    top15_v1 = [
        d for d, _ in jalankan_vsm_query(
            query_text, bundle_v1, config=VARIASI_PREPROCESSING[1][2], k=15
        )
    ]
    hasil_bool = boolean_search(
        boolean_query,
        bundle_v0["indeks_boolean"],
        bundle_v0["semua_ids"],
        config=VARIASI_PREPROCESSING[0][2],
    )["doc_ids"][:20]

    rng = random.Random(seed)
    semua_terurut = sorted(dokumen_mentah.keys())
    acak_5 = rng.sample(semua_terurut, min(5, len(semua_terurut)))

    pool = sorted(set(top15_v0) | set(top15_v1) | set(hasil_bool) | set(acak_5))
    return pool


def hitung_metrik_vsm(ranked_ids, relevant_set):
    """Hitung P@5, P@10, R@10, dan Average Precision berbasis pool."""
    total_relevan = len(relevant_set)
    top5 = ranked_ids[:5]
    top10 = ranked_ids[:10]

    p_at_5 = sum(1 for d in top5 if d in relevant_set) / 5.0
    p_at_10 = sum(1 for d in top10 if d in relevant_set) / 10.0
    r_at_10 = (
        sum(1 for d in top10 if d in relevant_set) / total_relevan
        if total_relevan > 0
        else 0.0
    )

    if total_relevan == 0:
        ap = 0.0
    else:
        jumlah_presisi = 0.0
        relevan_ketemu = 0
        for pos, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in relevant_set:
                relevan_ketemu += 1
                jumlah_presisi += relevan_ketemu / pos
        ap = jumlah_presisi / total_relevan

    return {
        "p_at_5": round(p_at_5, 4),
        "p_at_10": round(p_at_10, 4),
        "r_at_10": round(r_at_10, 4),
        "ap": round(ap, 4),
    }


def hitung_metrik_boolean(retrieved_ids, relevant_set):
    """Hitung ukuran himpunan, precision, dan recall berbasis himpunan untuk Boolean."""
    set_size = len(retrieved_ids)
    total_relevan = len(relevant_set)
    cocok = sum(1 for d in retrieved_ids if d in relevant_set)
    precision = cocok / set_size if set_size > 0 else 0.0
    recall = cocok / total_relevan if total_relevan > 0 else 0.0
    return {
        "set_size": set_size,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def evaluasi_semua(dokumen_mentah, qrels, notes_map=None, qualitative_summary=""):
    """Jalankan evaluasi penuh V0-V3, Boolean vs VSM, dan analisis kesalahan."""
    notes_map = notes_map or {}
    bundles = {
        nama: bangun_indeks_koleksi(dokumen_mentah, config=cfg)
        for nama, _, cfg in VARIASI_PREPROCESSING
    }

    bundle_v0 = bundles["V0"]
    cfg_v0 = VARIASI_PREPROCESSING[0][2]

    hasil_queries = []
    for item in qrels:
        qid = item["query_id"]
        qtext = item["query_text"]
        qbool = item["boolean_query"]
        pool_set = set(item["pool_doc_ids"])
        rel_set = set(item["relevant_doc_ids"])

        vsm_ranked = [
            d for d, _ in jalankan_vsm_query(qtext, bundle_v0, config=cfg_v0, k=None)
        ]
        vsm_metrik = hitung_metrik_vsm(vsm_ranked, rel_set)

        bool_res = boolean_search(
            qbool,
            bundle_v0["indeks_boolean"],
            bundle_v0["semua_ids"],
            config=cfg_v0,
        )
        bool_ids = bool_res["doc_ids"]
        bool_metrik = hitung_metrik_boolean(bool_ids, rel_set)

        vsm_top10 = vsm_ranked[:10]
        vsm_fp_top10 = [d for d in vsm_top10 if d not in rel_set]
        vsm_fn = sorted(rel_set - set(vsm_top10))
        vsm_unjudged_count = sum(1 for d in vsm_top10 if d not in pool_set)

        bool_fp = [d for d in bool_ids if d not in rel_set]
        bool_fn = sorted(rel_set - set(bool_ids))
        bool_unjudged_count = sum(1 for d in bool_ids if d not in pool_set)

        hasil_queries.append({
            "query_id": qid,
            "query_text": qtext,
            "query_type": item["query_type"],
            "boolean_query": qbool,
            "relevant_count": len(rel_set),
            "vsm": vsm_metrik,
            "boolean": bool_metrik,
            "errors": {
                "vsm_fp_top10": vsm_fp_top10,
                "vsm_fn": vsm_fn,
                "vsm_unjudged_count": vsm_unjudged_count,
                "boolean_fp": bool_fp,
                "boolean_fn": bool_fn,
                "boolean_unjudged_count": bool_unjudged_count,
                "note": notes_map.get(qid, ""),
            },
        })

    variasi_hasil = []
    for nama, deskripsi, cfg in VARIASI_PREPROCESSING:
        bundle = bundles[nama]
        daftar_ap = []
        daftar_p5 = []
        daftar_p10 = []
        for item in qrels:
            rel_set = set(item["relevant_doc_ids"])
            ranked = [
                d for d, _ in jalankan_vsm_query(item["query_text"], bundle, config=cfg, k=None)
            ]
            m = hitung_metrik_vsm(ranked, rel_set)
            daftar_ap.append(m["ap"])
            daftar_p5.append(m["p_at_5"])
            daftar_p10.append(m["p_at_10"])
        variasi_hasil.append({
            "name": nama,
            "description": deskripsi,
            "map": round(_rata(daftar_ap), 4),
            "mean_p5": round(_rata(daftar_p5), 4),
            "mean_p10": round(_rata(daftar_p10), 4),
        })

    summary = {
        "map": round(_rata([q["vsm"]["ap"] for q in hasil_queries]), 4),
        "mean_p5": round(_rata([q["vsm"]["p_at_5"] for q in hasil_queries]), 4),
        "mean_p10": round(_rata([q["vsm"]["p_at_10"] for q in hasil_queries]), 4),
        "mean_r10": round(_rata([q["vsm"]["r_at_10"] for q in hasil_queries]), 4),
        "qualitative_summary": qualitative_summary,
    }

    return {
        "queries": hasil_queries,
        "summary": summary,
        "qualitative_summary": qualitative_summary,
        "variations": variasi_hasil,
    }
