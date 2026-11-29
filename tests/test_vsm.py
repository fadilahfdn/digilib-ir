import math

import numpy as np

from src.ranking import rank
from src.vsm import audit_vsm, bangun_vsm, vsm_skor

KORPUS_MINI = {
    "D1": ["python", "data", "python"],
    "D2": ["python", "web"],
    "D3": ["basis", "data", "sql"],
    "D4": ["jaringan", "komputer"],
}

TOLERANSI = 1e-9


def test_korpus_mini_perhitungan_manual():
    model = bangun_vsm(KORPUS_MINI)

    a = math.log10(4 / 2) + 1.0
    b = math.log10(4 / 1) + 1.0

    assert abs(model["idf"]["python"] - a) < TOLERANSI
    assert abs(model["idf"]["web"] - b) < TOLERANSI

    # Query 1: ["python", "data"]
    hasil_q1 = vsm_skor(["python", "data"], model)
    assert hasil_q1["tidak_dikenal"] == []
    skor_q1 = hasil_q1["skor"]

    expected_d1 = 3.0 / math.sqrt(10.0)
    expected_d2 = a / math.sqrt(2.0 * (a * a + b * b))
    expected_d3 = a / math.sqrt(2.0 * (a * a + 2.0 * b * b))

    assert abs(skor_q1["D1"] - expected_d1) < TOLERANSI
    assert abs(skor_q1["D2"] - expected_d2) < TOLERANSI
    assert abs(skor_q1["D3"] - expected_d3) < TOLERANSI
    assert "D4" not in skor_q1

    # Query 2: ["python", "web", "quantum"] (istilah asing diabaikan)
    hasil_q2 = vsm_skor(["python", "web", "quantum"], model)
    assert hasil_q2["tidak_dikenal"] == ["quantum"]
    skor_q2 = hasil_q2["skor"]
    expected_q2_d1 = (2.0 * a) / math.sqrt(5.0 * (a * a + b * b))
    assert abs(skor_q2["D2"] - 1.0) < TOLERANSI
    assert abs(skor_q2["D1"] - expected_q2_d1) < TOLERANSI
    assert "D3" not in skor_q2 and "D4" not in skor_q2


def test_audit_vsm_sesuai_perhitungan_manual():
    model = bangun_vsm(KORPUS_MINI)
    audit = audit_vsm(["python", "data", "quantum"], "D1", model)

    a = math.log10(4 / 2) + 1.0
    assert audit["doc_id"] == "D1"
    assert audit["N"] == 4
    assert audit["tidak_dikenal"] == ["quantum"]
    assert abs(audit["norma_query"] - a * math.sqrt(2.0)) < TOLERANSI
    assert abs(audit["norma_dok"] - a * math.sqrt(5.0)) < TOLERANSI
    assert abs(audit["dot_product"] - 3.0 * a * a) < TOLERANSI
    assert abs(audit["cosine"] - (3.0 / math.sqrt(10.0))) < TOLERANSI
    assert len(audit["rincian"]) == 2


def test_idf_istilah_di_semua_dokumen_bernilai_satu():
    korpus = {
        "D1": ["umum", "python"],
        "D2": ["umum", "java"],
    }
    model = bangun_vsm(korpus)
    assert abs(model["idf"]["umum"] - 1.0) < TOLERANSI
    hasil = vsm_skor(["umum"], model)
    assert hasil["skor"]["D1"] > 0 and hasil["skor"]["D2"] > 0


def test_kasus_tepi_query_kosong_dan_dokumen_kosong():
    korpus = {
        "D1": ["python", "data"],
        "D2": [],
    }
    model = bangun_vsm(korpus)

    kosong = vsm_skor([], model)
    assert kosong == {"skor": {}, "tidak_dikenal": []}

    asing = vsm_skor(["tidakada", "tidakada", "asing"], model)
    assert asing["skor"] == {}
    assert asing["tidak_dikenal"] == ["tidakada", "asing"]

    ada = vsm_skor(["python"], model)
    assert "D2" not in ada["skor"]
    assert rank(ada["skor"], 5) == [("D1", ada["skor"]["D1"])]


def test_pembanding_independen_numpy():
    model = bangun_vsm(KORPUS_MINI)
    vocab = sorted(model["idf"])
    idx = {t: i for i, t in enumerate(vocab)}
    doc_ids = list(KORPUS_MINI)

    tf_mat = np.zeros((len(doc_ids), len(vocab)), dtype=float)
    for row_i, d in enumerate(doc_ids):
        for t in KORPUS_MINI[d]:
            tf_mat[row_i, idx[t]] += 1.0

    df_vec = np.count_nonzero(tf_mat > 0, axis=0)
    idf_vec = np.log10(len(doc_ids) / df_vec) + 1.0
    w_mat = tf_mat * idf_vec

    query = ["python", "data", "data"]
    q_tf = np.zeros(len(vocab), dtype=float)
    for t in query:
        if t in idx:
            q_tf[idx[t]] += 1.0
    q_w = q_tf * idf_vec

    denom = np.linalg.norm(w_mat, axis=1) * np.linalg.norm(q_w)
    cos_np = np.divide(w_mat @ q_w, denom, out=np.zeros(len(doc_ids)), where=denom > 0)

    hasil_vsm = vsm_skor(query, model)["skor"]
    for row_i, d in enumerate(doc_ids):
        assert abs(hasil_vsm.get(d, 0.0) - float(cos_np[row_i])) < TOLERANSI
