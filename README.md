# DigiLib-IR

Aplikasi temu kembali informasi lokal berbasis web untuk mencari buku digital bidang ilmu komputer dan rekayasa perangkat lunak (judul dan sinopsis) menggunakan dua model:

1. **Boolean Retrieval**: pencarian dengan operator `AND`, `OR`, dan `NOT` berbasis inverted index.
2. **Vector Space Model (VSM)**: pembobotan TF-IDF (`IDF(t) = log10(N / DF(t)) + 1`) dan perankingan Cosine Similarity buatan sendiri (tanpa `TfidfVectorizer`).

## Struktur Proyek

```text
digilib-ir/
├── .streamlit/config.toml   # Tema antarmuka terang dan kontras tinggi
├── app.py                   # Titik masuk navigasi multi-halaman Streamlit
├── data/
│   ├── dataset.csv          # Koleksi final 120 dokumen buku (20 per subkategori)
│   └── raw_openalex.json    # Respons mentah dari OpenAlex API
├── evaluation/
│   ├── qrels.json           # Ground truth relevansi 10 query uji (berbasis pool)
│   └── results.json         # Hasil evaluasi VSM, Boolean, analisis kesalahan, dan V0-V3
├── halaman/
│   ├── pencarian.py         # Pencarian VSM & Boolean, highlight, evaluasi langsung
│   ├── inspeksi.py          # Inspeksi 6 tahap preprocessing teks
│   ├── dataset.py           # Statistik koleksi, sebaran subkategori, contoh dokumen
│   ├── evaluasi.py          # Tabel P@5, P@10, R@10, MAP, Boolean vs VSM, variasi
│   └── audit.py             # Audit perhitungan TF, DF, IDF, bobot, dot product, cosine
├── resources/
│   ├── stopwords_id.txt     # Daftar stopword bahasa Indonesia
│   ├── stopwords_en.txt     # Daftar stopword bahasa Inggris
│   └── technical_terms.json # Pemetaan normalisasi dan istilah teknis terlindungi
├── scripts/
│   ├── fetch_dataset.py     # Pengambilan dan pembersihan dataset dari OpenAlex API
│   └── run_evaluation.py    # Skrip reproduksi evaluasi dan variasi preprocessing
├── src/
│   ├── preprocessing.py     # Pipeline 6 tahap preprocessing teks
│   ├── boolean.py           # Parser dan mesin pencarian Boolean
│   ├── vsm.py               # Implementasi TF-IDF, Cosine Similarity, dan audit
│   ├── ranking.py           # Top-K ranking dan tie-breaking (toleransi 1e-9)
│   └── evaluasi.py          # Pooling dan perhitungan metrik evaluasi
├── tests/                   # Suite pengujian otomatis pytest
└── requirements.txt         # Dependensi Python dengan versi terkunci
```

## Sumber dan Aturan Dataset

- **Sumber data**: OpenAlex API (`https://api.openalex.org/works`), respons mentah disimpan di `data/raw_openalex.json`.
- **Ukuran koleksi**: 120 dokumen buku (`DOC001` sampai `DOC120`), masing-masing 20 dokumen pada 6 subkategori: Pemrograman, Basis Data, Jaringan, Kecerdasan Buatan, Rekayasa Perangkat Lunak, dan Keamanan Siber.
- **Bahasa**: 56 dokumen berbahasa Indonesia (`id`) dan 64 dokumen campuran Indonesia dan istilah teknis Inggris (`mixed`). Dokumen berbahasa Inggris penuh dikeluarkan.
- **Pembersihan**: setiap sinopsis minimal 30 kata, judul ternormalisasi unik (bebas duplikat), teks promosi dibersihkan, dan relevansi domain diverifikasi.

## Instalasi dan Menjalankan dari Nol

1. Pastikan Python 3.10 atau lebih baru sudah terpasang.
2. Buat virtual environment dan pasang dependensi:

```bash
python -m venv .venv
```

Pada Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Pada Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

3. Jalankan pengujian otomatis (`pytest`):

```bash
pytest -v
```

4. Jalankan ulang skrip evaluasi untuk memverifikasi `evaluation/results.json`:

```bash
python scripts/run_evaluation.py
```

5. Jalankan aplikasi web Streamlit secara lokal (berjalan sepenuhnya offline setelah dependensi terpasang):

```bash
streamlit run app.py
```

## Contoh Query

- **Query VSM (teks bebas)**:
  - `python`
  - `perancangan sistem basis data`
  - `pengujian perangkat lunak`
  - `keamanan jaringan komputer`
- **Query Boolean (operator kapital `AND`, `OR`, `NOT`)**:
  - `jaringan AND komputer`
  - `python AND data NOT web`
  - `basis AND data AND mysql`
  - `keamanan AND jaringan`
