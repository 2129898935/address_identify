"""
Phase 1 - Script 02: Build Local Hangzhou Geographic Gazetteer (DuckDB + AOI Search Index).

Reads:
  - data/interim/hz_stage1_tagged_388k.parquet

Outputs:
  - data/gazetteer/hz_road_aoi_seed.duckdb
      * road_aoi_seed       (district, township, road_name, road_no, aoi_name, freq, sample_address)
      * road_township_map   (district, road_name, road_no, township, freq)
      * aoi_road_variants   (district, road_no, canonical_aoi, variant_aoi, variant_freq, canonical_freq)
  - data/gazetteer/hz_aoi_catalog.jsonl  (standardized AOI list for Colab BGE/Qwen3 FAISS build)
  - data/gazetteer/hz_aoi_index.faiss    (built if faiss-cpu + sentence-transformers are installed)
  - data/gazetteer/hz_aoi_char_tfidf.joblib (fast local CPU char-ngram vector index for Stage 2 & Agent tools)
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

import duckdb
import joblib
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DUCKDB_PATH, FAISS_INDEX_PATH, GAZETTEER_DIR, INTERIM_DIR


def main() -> None:
    t0 = time.time()
    parquet_path = (INTERIM_DIR / "hz_stage1_tagged_388k.parquet").as_posix()

    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()

    con = duckdb.connect(str(DUCKDB_PATH))
    print(f"[1/4] Building DuckDB tables from {parquet_path} ...")

    # Table 1: High-confidence (district, township, road_name, road_no, aoi_name) with freq >= 3
    con.execute(
        f"""
        CREATE TABLE road_aoi_seed AS
        SELECT
            norm_district AS district,
            norm_township AS township,
            road_name,
            road_no,
            aoi_candidate AS aoi_name,
            COUNT(*) AS freq,
            ANY_VALUE(norm_address) AS sample_address
        FROM read_parquet('{parquet_path}')
        WHERE group_cross_town_anomaly = FALSE
          AND group_fake_aoi_cluster = FALSE
          AND physical_bound_violation = FALSE
          AND admin_valid_2026 = TRUE
          AND aoi_candidate != ''
          AND LENGTH(aoi_candidate) >= 3
        GROUP BY 1, 2, 3, 4, 5
        HAVING COUNT(*) >= 3
        ORDER BY freq DESC
        """
    )

    # Table 2: High-confidence (district, road_name, road_no) -> township lookup (resolves 不详乡镇)
    con.execute(
        f"""
        CREATE TABLE road_township_map AS
        SELECT
            norm_district AS district,
            road_name,
            road_no,
            norm_township AS township,
            COUNT(*) AS freq
        FROM read_parquet('{parquet_path}')
        WHERE group_cross_town_anomaly = FALSE
          AND group_fake_aoi_cluster = FALSE
          AND physical_bound_violation = FALSE
          AND admin_valid_2026 = TRUE
          AND road_name != ''
        GROUP BY 1, 2, 3, 4
        HAVING COUNT(*) >= 2
        ORDER BY freq DESC
        """
    )

    # Table 3: Same-(district, road_no) AOI variants (canonical = highest freq AOI at that road_no)
    rows = con.execute(
        """
        SELECT district, road_no, aoi_name, SUM(freq) AS total_freq
        FROM road_aoi_seed
        WHERE road_no != '' AND CONTAINS(road_no, '号')
        GROUP BY 1, 2, 3
        ORDER BY district, road_no, total_freq DESC
        """
    ).fetchall()

    by_road: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for dist, rno, aoi, freq in rows:
        by_road[(dist, rno)].append((aoi, int(freq)))

    variant_records: list[tuple[str, str, str, str, int, int, float]] = []
    for (dist, rno), aoi_list in by_road.items():
        if len(aoi_list) < 2:
            continue
        canonical_aoi, canonical_freq = aoi_list[0]
        for var_aoi, var_freq in aoi_list[1:]:
            sim = fuzz.partial_ratio(var_aoi, canonical_aoi)
            if sim >= 60.0:
                variant_records.append(
                    (dist, rno, canonical_aoi, var_aoi, var_freq, canonical_freq, round(sim, 2))
                )

    con.execute(
        """
        CREATE TABLE aoi_road_variants (
            district VARCHAR,
            road_no VARCHAR,
            canonical_aoi VARCHAR,
            variant_aoi VARCHAR,
            variant_freq BIGINT,
            canonical_freq BIGINT,
            similarity DOUBLE
        )
        """
    )
    if variant_records:
        con.executemany(
            "INSERT INTO aoi_road_variants VALUES (?, ?, ?, ?, ?, ?, ?)",
            variant_records,
        )

    # Create indexes for sub-millisecond lookups
    con.execute("CREATE INDEX idx_seed_road ON road_aoi_seed(district, road_no)")
    con.execute("CREATE INDEX idx_seed_aoi ON road_aoi_seed(aoi_name)")
    con.execute("CREATE INDEX idx_rt_road ON road_township_map(district, road_no)")

    seed_cnt = con.execute("SELECT COUNT(*) FROM road_aoi_seed").fetchone()[0]
    rt_cnt = con.execute("SELECT COUNT(*) FROM road_township_map").fetchone()[0]
    var_cnt = con.execute("SELECT COUNT(*) FROM aoi_road_variants").fetchone()[0]
    print(
        f"[2/4] DuckDB ready: road_aoi_seed={seed_cnt:,}, road_township_map={rt_cnt:,}, aoi_road_variants={var_cnt:,}"
    )

    # Export unique AOI catalog for vector indexing (local TF-IDF + optional FAISS)
    aoi_rows = con.execute(
        """
        SELECT district, township, road_no, aoi_name, SUM(freq) AS freq
        FROM road_aoi_seed
        GROUP BY 1, 2, 3, 4
        ORDER BY freq DESC
        """
    ).fetchall()

    catalog_path = GAZETTEER_DIR / "hz_aoi_catalog.jsonl"
    texts: list[str] = []
    meta: list[dict] = []
    with open(catalog_path, "w", encoding="utf-8") as f:
        for idx, (dist, town, rno, aoi, freq) in enumerate(aoi_rows):
            rec = {
                "aoi_id": idx,
                "district": dist,
                "township": town,
                "road_no": rno,
                "aoi_name": aoi,
                "freq": int(freq),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            texts.append(f"{dist} {town} {rno} {aoi}")
            meta.append(rec)

    print(f"[3/4] Building local CPU char-ngram TF-IDF index over {len(texts):,} AOI entries ...")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=120000)
    matrix = vectorizer.fit_transform(texts)
    tfidf_path = GAZETTEER_DIR / "hz_aoi_char_tfidf.joblib"
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "meta": meta}, tfidf_path, compress=3)

    # Optional dense FAISS index if faiss-cpu & sentence-transformers are installed
    try:
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        print("[3.5/4] faiss + sentence-transformers detected! Building dense FAISS index...")
        model = SentenceTransformer("BAAI/bge-base-zh-v1.5")
        emb = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb.astype("float32"))
        faiss.write_index(index, str(FAISS_INDEX_PATH))
        print(f"  -> Dense FAISS index saved to {FAISS_INDEX_PATH}")
    except ImportError:
        print(
            "[3.5/4] faiss-cpu/sentence-transformers not installed in local CPU venv; "
            "saved local char-ngram TF-IDF index + hz_aoi_catalog.jsonl (ready for Colab BGE FAISS build)."
        )

    con.close()
    print(f"[4/4] Gazetteer build complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
