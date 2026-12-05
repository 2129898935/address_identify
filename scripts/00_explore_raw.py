"""Quick exploratory profiling of data/330100_clean.csv using DuckDB."""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "330100_clean.csv"


def main() -> None:
    con = duckdb.connect()
    csv = str(CSV_PATH).replace("\\", "/")
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_csv('{csv}', all_varchar=true, header=true)")

    total = con.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    print(f"Total rows: {total:,}")

    cols = con.execute("DESCRIBE raw").fetchall()
    print(f"Columns ({len(cols)}): {[c[0] for c in cols]}")

    for col in ["admin_status", "pure_changed", "district", "src_county", "flags", "admin_variants"]:
        print(f"\n=== {col} (top 25) ===")
        rows = con.execute(
            f"SELECT COALESCE({col}, '<NULL>') AS v, COUNT(*) AS cnt FROM raw GROUP BY 1 ORDER BY cnt DESC LIMIT 25"
        ).fetchall()
        for v, cnt in rows:
            print(f"  {v!r:45s} : {cnt:,}")

    print("\n=== Distinct (src_county, src_town) where admin_status='match' ===")
    pairs = con.execute(
        """
        SELECT src_county, src_town, COUNT(*) AS cnt
        FROM raw
        WHERE admin_status = 'match'
        GROUP BY 1, 2
        ORDER BY src_county, cnt DESC
        """
    ).fetchall()
    print(f"Total matched (src_county, src_town) pairs: {len(pairs)}")
    by_county = {}
    for c, t, cnt in pairs:
        by_county.setdefault(c, []).append((t, cnt))
    for c, ts in by_county.items():
        print(f"  {c} ({len(ts)} towns): {[t for t, _ in ts[:10]]}{'...' if len(ts) > 10 else ''}")

    print("\n=== Non-match (district, township, admin_status) top 40 ===")
    nm = con.execute(
        """
        SELECT district, township, admin_status, COUNT(*) AS cnt
        FROM raw
        WHERE admin_status != 'match'
        GROUP BY 1, 2, 3
        ORDER BY cnt DESC
        LIMIT 40
        """
    ).fetchall()
    for d, t, st, cnt in nm:
        print(f"  {d} | {t} | {st} : {cnt:,}")

    print("\n=== Sample pure_changed='1' (first 20) ===")
    ch = con.execute(
        """
        SELECT address, pure_address, canonical_address, flags, confidence
        FROM raw
        WHERE pure_changed = '1'
        LIMIT 20
        """
    ).fetchall()
    for addr, pure, canon, flags, conf in ch:
        print(f"  FLAGS={flags} CONF={conf}")
        print(f"    RAW  : {addr}")
        print(f"    PURE : {pure}")
        if canon != pure:
            print(f"    CANON: {canon}")


if __name__ == "__main__":
    main()
