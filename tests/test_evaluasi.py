import csv
import json
import time
from pathlib import Path

from src.boolean import boolean_search
from src.evaluasi import (
    VARIASI_PREPROCESSING,
    bangun_indeks_koleksi,
    evaluasi_semua,
    hitung_metrik_boolean,
    hitung_metrik_vsm,
    jalankan_vsm_query,
)
from src.preprocessing import preprocess
from src.ranking import rank
from src.vsm import vsm_skor

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "dataset.csv"
QRELS_PATH = ROOT / "evaluation" / "qrels.json"
RESULTS_PATH = ROOT / "evaluation" / "results.json"


def _muat_dokumen():
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def test_metrik_vsm_dan_boolean():
    ranked = ["D1", "D2", "D3", "D4", "D5", "D6"]
    relevan = {"D1", "D3", "D6", "D9"}
    m = hitung_metrik_vsm(ranked, relevan)
    assert abs(m["p_at_5"] - 0.4) < 1e-9
    assert abs(m["p_at_10"] - 0.3) < 1e-9
    assert abs(m["r_at_10"] - 0.75) < 1e-9
    # AP = (1/1 + 2/3 + 3/6) / 4 = 2.166666... / 4 = 0.541666...
    assert abs(m["ap"] - 0.5417) < 1e-4

    mb = hitung_metrik_boolean(["D1", "D2", "D3"], relevan)
    assert mb["set_size"] == 3
    assert abs(mb["precision"] - round(2 / 3, 4)) < 1e-9
    assert abs(mb["recall"] - 0.5) < 1e-9


def test_qrels_sesuai_skema_dan_minimal_lima_relevan():
    assert QRELS_PATH.exists(), "evaluation/qrels.json belum tersedia"
    qrels = json.loads(QRELS_PATH.read_text(encoding="utf-8"))
    assert len(qrels) == 10

    hitung_tipe = {}
    for item in qrels:
        for field in (
            "query_id", "query_text", "query_type", "boolean_query",
            "pool_doc_ids", "relevant_doc_ids", "criteria_version", "disagreement_count",
        ):
            assert field in item
        assert set(item["relevant_doc_ids"]).issubset(set(item["pool_doc_ids"]))
        assert len(item["relevant_doc_ids"]) >= 5
        hitung_tipe[item["query_type"]] = hitung_tipe.get(item["query_type"], 0) + 1

    assert hitung_tipe == {"satu_kata": 3, "frasa_dua_kata": 3, "topik_spesifik": 4}


def test_evaluasi_reproducible_dan_cocok_dengan_results_json():
    assert RESULTS_PATH.exists(), "evaluation/results.json belum tersedia"
    dokumen = _muat_dokumen()
    qrels = json.loads(QRELS_PATH.read_text(encoding="utf-8"))
    tersimpan = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    notes_map = {q["query_id"]: q["errors"]["note"] for q in tersimpan["queries"]}
    ulang = evaluasi_semua(
        dokumen,
        qrels,
        notes_map=notes_map,
        qualitative_summary=tersimpan["qualitative_summary"],
    )
    assert ulang == tersimpan
    assert len(ulang["variations"]) == 4


def test_latensi_pencarian_di_bawah_150ms():
    dokumen = _muat_dokumen()
    qrels = json.loads(QRELS_PATH.read_text(encoding="utf-8"))
    bundle = bangun_indeks_koleksi(dokumen, config=VARIASI_PREPROCESSING[0][2])

    # Pemanasan cache stemmer sebelum pengukuran
    jalankan_vsm_query("python", bundle, k=10)

    durasi_vsm = []
    durasi_bool = []
    for item in qrels:
        t0 = time.perf_counter()
        q_tok = preprocess(item["query_text"])
        skor = vsm_skor(q_tok, bundle["model_vsm"])
        rank(skor["skor"], k=10, judul_token=bundle["judul_token"], query_token=q_tok)
        durasi_vsm.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        boolean_search(item["boolean_query"], bundle["indeks_boolean"], bundle["semua_ids"])
        durasi_bool.append((time.perf_counter() - t1) * 1000.0)

    rata_vsm = sum(durasi_vsm) / len(durasi_vsm)
    rata_bool = sum(durasi_bool) / len(durasi_bool)
    assert rata_vsm <= 150.0, f"Rata-rata latensi VSM {rata_vsm:.2f} ms melebihi 150 ms"
    assert rata_bool <= 150.0, f"Rata-rata latensi Boolean {rata_bool:.2f} ms melebihi 150 ms"
