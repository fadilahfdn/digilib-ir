import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluasi import (
    VARIASI_PREPROCESSING,
    bangun_indeks_koleksi,
    buat_pool_query,
    evaluasi_semua,
)

DATASET_PATH = ROOT / "data" / "dataset.csv"
QRELS_PATH = ROOT / "evaluation" / "qrels.json"
RESULTS_PATH = ROOT / "evaluation" / "results.json"

CATATAN_KESALAHAN = {
    "Q01": "Buku non-relevan di pool berasal dari sampel acak atau hanya menyebut Python sekilas pada studi kasus.",
    "Q02": "DOC109 menjadi false positive karena menyebut istilah SQL Injection pada bab ancaman keamanan, bukan pembahasan bahasa SQL.",
    "Q03": "Kelemahan sinonim lintas bahasa: query 'database' melewatkan buku berbahasa Indonesia yang hanya memakai istilah 'basis data' tanpa kata 'database'.",
    "Q04": "Stemming Sastrawi mengubah 'jaringan' menjadi 'jaring', tetapi karena dokumen dan query memakai stemmer yang sama maka pencocokan tetap konsisten.",
    "Q05": "Dokumen tentang deep learning atau CNN (DOC065, DOC076, DOC079) serta AI umum muncul pada peringkat atas karena berbagi istilah 'learning' atau menyebut machine learning sebagai pengantar.",
    "Q06": "Kelemahan istilah campuran: buku seperti DOC107 memakai istilah bahasa Inggris 'cybersecurity' tanpa frasa 'keamanan siber' sehingga luput dari Boolean maupun skor VSM.",
    "Q07": "Pada VSM, istilah umum 'sistem' dan 'data' memberi skor pada buku non-desain (seperti DOC021 atau DOC026), sedangkan Boolean melewatkan buku perancangan yang memakai kata 'desain' tanpa kata 'perancangan'.",
    "Q08": "Kelemahan sinonim: DOC092 (Blackbox Testing) memakai istilah 'testing' tanpa kata 'pengujian' sehingga luput dari Boolean AND, sedangkan buku RPL umum masuk Top-10 VSM karena kecocokan istilah 'perangkat lunak'.",
    "Q09": "VSM memberi peringkat tinggi pada dokumen yang memuat 'keamanan' dan 'jaringan' secara terpisah, sedangkan Boolean mengambil DOC110 yang menyebut jaringan secara umum.",
    "Q10": "Istilah 'data' pada query sangat umum di koleksi sehingga buku Basis Data ikut memperoleh skor VSM, namun tie-breaking dan bobot istilah 'algoritma' serta 'pemrograman' tetap menaikkan buku pemrograman di posisi teratas.",
}

RINGKASAN_KUALITATIF = (
    "VSM unggul pada penelusuran eksploratif dan topik majemuk karena mengurutkan dokumen berdasarkan "
    "bobot TF-IDF serta kecocokan parsial, sehingga buku yang paling padat membahas topik berada di Top-5/Top-10. "
    "Sebaliknya, Boolean Retrieval memberikan himpunan pasti yang lebih tepat saat pengguna ingin memfilter "
    "syarat wajib secara ketat (misalnya 'jaringan AND komputer'), namun sangat rentan terhadap perbedaan sinonim "
    "(seperti 'database' vs 'basis data' dan 'pengujian' vs 'testing') serta tidak membedakan relevansi antar dokumen."
)


def muat_dokumen():
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["doc_id"]: r for r in rows}


def main():
    dokumen_mentah = muat_dokumen()
    qrels = json.loads(QRELS_PATH.read_text(encoding="utf-8"))

    bundle_v0 = bangun_indeks_koleksi(dokumen_mentah, config=VARIASI_PREPROCESSING[0][2])
    bundle_v1 = bangun_indeks_koleksi(dokumen_mentah, config=VARIASI_PREPROCESSING[1][2])

    for i, item in enumerate(qrels):
        pool_aktual = buat_pool_query(
            item["query_text"],
            item["boolean_query"],
            dokumen_mentah,
            bundle_v0,
            bundle_v1,
            seed=42 + i,
        )
        assert item["pool_doc_ids"] == pool_aktual, f"Pool {item['query_id']} tidak sinkron"
        assert len(item["relevant_doc_ids"]) >= 5, f"Relevan {item['query_id']} kurang dari 5"

    hasil = evaluasi_semua(
        dokumen_mentah,
        qrels,
        notes_map=CATATAN_KESALAHAN,
        qualitative_summary=RINGKASAN_KUALITATIF,
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(hasil, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Evaluasi selesai. Hasil disimpan ke {RESULTS_PATH}")
    print("Ringkasan VSM:", json.dumps(hasil["summary"], ensure_ascii=False))
    print("Variasi preprocessing:")
    for v in hasil["variations"]:
        print(f"  {v['name']}: MAP={v['map']:.4f}, P@5={v['mean_p5']:.4f}, P@10={v['mean_p10']:.4f}")


if __name__ == "__main__":
    main()
