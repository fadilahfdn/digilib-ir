import math
from collections import Counter


def bangun_vsm(dokumen_token):
    """Bangun model VSM berbobot TF-IDF dan cache vektor serta norma dokumen."""
    n_dok = len(dokumen_token)
    doc_ids = list(dokumen_token.keys())

    tf_dok = {}
    df = {}
    posting = {}

    for doc_id, tokens in dokumen_token.items():
        hitung = Counter(tokens)
        tf_dok[doc_id] = dict(hitung)
        for term in hitung:
            df[term] = df.get(term, 0) + 1
            posting.setdefault(term, []).append(doc_id)

    idf = {
        term: math.log10(n_dok / freq) + 1.0
        for term, freq in df.items()
    } if n_dok > 0 else {}

    vektor_dok = {}
    norma_dok = {}
    for doc_id in doc_ids:
        vektor = {}
        kuadrat = 0.0
        for term, tf_val in tf_dok[doc_id].items():
            bobot = tf_val * idf[term]
            vektor[term] = bobot
            kuadrat += bobot * bobot
        vektor_dok[doc_id] = vektor
        norma_dok[doc_id] = math.sqrt(kuadrat)

    return {
        "N": n_dok,
        "doc_ids": doc_ids,
        "tf_dok": tf_dok,
        "df": df,
        "idf": idf,
        "posting": posting,
        "vektor_dok": vektor_dok,
        "norma_dok": norma_dok,
    }


def _hitung_vektor_query(query_token, idf):
    """Hitung bobot TF-IDF query dan daftar istilah tidak dikenal."""
    tf_q = Counter()
    tidak_dikenal = []
    terlihat_asing = set()

    for term in query_token:
        if term in idf:
            tf_q[term] += 1
        elif term not in terlihat_asing:
            terlihat_asing.add(term)
            tidak_dikenal.append(term)

    vektor_q = {
        term: freq * idf[term]
        for term, freq in tf_q.items()
    }
    norma_q = math.sqrt(sum(b * b for b in vektor_q.values()))
    return tf_q, vektor_q, norma_q, tidak_dikenal


def vsm_skor(query_token, model):
    """Hitung Cosine Similarity antara vektor query dan seluruh dokumen koleksi."""
    idf = model["idf"]
    _, vektor_q, norma_q, tidak_dikenal = _hitung_vektor_query(query_token, idf)

    if norma_q == 0.0:
        return {"skor": {}, "tidak_dikenal": tidak_dikenal}

    posting = model["posting"]
    vektor_dok = model["vektor_dok"]
    norma_dok = model["norma_dok"]

    dot_products = {}
    for term, w_q in vektor_q.items():
        for doc_id in posting.get(term, ()):
            w_d = vektor_dok[doc_id][term]
            dot_products[doc_id] = dot_products.get(doc_id, 0.0) + (w_q * w_d)

    skor = {}
    for doc_id, dot in dot_products.items():
        norma_d = norma_dok[doc_id]
        if norma_d > 0.0 and dot > 0.0:
            skor[doc_id] = dot / (norma_q * norma_d)

    return {"skor": skor, "tidak_dikenal": tidak_dikenal}


def audit_vsm(query_token, doc_id, model):
    """Susun rincian perhitungan TF, DF, IDF, bobot, dot product, dan cosine untuk satu dokumen."""
    idf = model["idf"]
    df = model["df"]
    tf_q, vektor_q, norma_q, tidak_dikenal = _hitung_vektor_query(query_token, idf)

    tf_d_map = model["tf_dok"].get(doc_id, {})
    vektor_d_map = model["vektor_dok"].get(doc_id, {})
    norma_d = model["norma_dok"].get(doc_id, 0.0)

    rincian = []
    dot_product = 0.0
    for term, freq_q in tf_q.items():
        freq_d = tf_d_map.get(term, 0)
        nilai_df = df[term]
        nilai_idf = idf[term]
        w_q = vektor_q[term]
        w_d = vektor_d_map.get(term, 0.0)
        produk = w_q * w_d
        dot_product += produk
        rincian.append({
            "term": term,
            "tf_q": freq_q,
            "tf_d": freq_d,
            "df": nilai_df,
            "idf": nilai_idf,
            "w_q": w_q,
            "w_d": w_d,
            "produk": produk,
        })

    cosine = (
        dot_product / (norma_q * norma_d)
        if norma_q > 0.0 and norma_d > 0.0 and dot_product > 0.0
        else 0.0
    )

    return {
        "doc_id": doc_id,
        "N": model["N"],
        "norma_query": norma_q,
        "norma_dok": norma_d,
        "dot_product": dot_product,
        "cosine": cosine,
        "tidak_dikenal": tidak_dikenal,
        "rincian": rincian,
    }
