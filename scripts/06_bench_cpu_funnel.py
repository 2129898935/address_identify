"""
Phase 5 - Script 06: Local CPU Throughput & Latency Benchmark for Stage 1/2 Funnel
on 100,000 and Full 388,290 Real Hangzhou Waybills.

Measures pure-Python single-process throughput, P50/P95/P99 per-record latency (us),
and hard-case routing offload ratio for the deterministic Stage 1 + Stage 2 pipeline:
  - Lossless NFKC + prefix deduplication
  - Hangzhou 2026 admin upgrade & tree validation (HangzhouAdminEngine)
  - Road + house-number extraction & unsupervised group anti-brushing hotspot lookup
  - Physical bound violation + non-address note + cross-city conflict detection

Outputs:
  - outputs/reports/perf/cpu_funnel_388k_bench.json
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import (
    INTERIM_DIR,
    OUTPUTS_DIR,
    HangzhouAdminEngine,
    extract_road_no,
    normalize_text_lossless,
)

NON_ADDRESS_NOTE_RE = re.compile(
    r"(补面单|补发面单|收不了货|勿发|空包|刷单|测试地址|无需发货|不用发货|已退货|仅退款|不要发货)"
)
UNIT_RE = re.compile(r"(\d{1,4})\s*单元")
FLOOR_RE = re.compile(r"(\d{1,4})\s*(?:层|楼|F\b)")
BLDG_RE = re.compile(r"(\d{1,4})\s*(?:栋|幢|号楼)")
OTHER_CITY_RE = re.compile(
    r"(宁波市|温州市|嘉兴市|湖州市|绍兴市|金华市|衢州市|舟山市|台州市|丽水市|"
    r"上海市|北京市|天津市|重庆市|苏州市|南京市|无锡市|常州市|合肥市|广州市|深圳市)"
)
PHONE_CAND_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|转\d{3,6}|(?:电话|联系|手机)[:：]?\s*\d{7,11}")
INSTRUCTION_CAND_RE = re.compile(
    r"(送货上门|请送|不要放|别放|拒收|放门口|放驿站|放前台|放保安|放快递柜|扫码收货|退回|退货|勿发|不要发|补面单|收不了货|别敲门|提前联系|打电话|谢谢|麻烦|务必|切记)"
)
STATION_TAIL_RE = re.compile(
    r"(菜鸟驿站|兔喜生活|兔喜快递|丰巢|妈妈驿站|快递驿站|驿站|快递柜|代收点|蜂巢|中邮驿站|蓝店|小兵驿站)"
)


def check_phys(text: str) -> bool:
    for m in UNIT_RE.finditer(text):
        if int(m.group(1)) > 40:
            return True
    for m in FLOOR_RE.finditer(text):
        if int(m.group(1)) > 65:
            return True
    for m in BLDG_RE.finditer(text):
        if int(m.group(1)) > 150:
            return True
    return False


def run_stage1_stage2_once(
    raw_addr: str,
    raw_dist: str,
    raw_town: str,
    engine: HangzhouAdminEngine,
    brushing_keys: set[tuple[str, str]],
) -> str:
    norm_addr = normalize_text_lossless(raw_addr)
    norm_dist, norm_town, up_tag = engine.upgrade_admin(raw_dist, raw_town, norm_addr)
    _, road_no = extract_road_no(norm_addr)

    if (road_no and "号" in road_no and (norm_dist, road_no) in brushing_keys) or check_phys(norm_addr):
        return "STAGE1_BRUSHING_INTERCEPT"
    if NON_ADDRESS_NOTE_RE.search(norm_addr):
        return "STAGE1_NON_ADDR_NOTE"
    if OTHER_CITY_RE.search(norm_addr[:24]) and "杭州市" in norm_addr[:28]:
        return "STAGE2_CROSS_CITY_CONFLICT"

    admin_ok = (norm_dist in engine.valid_townships) and (
        norm_town == "" or engine.is_valid_pair(norm_dist, norm_town)
    )
    needs_llm = (
        (not admin_ok)
        or (up_tag in ("SPLIT_AMBIGUOUS_KEPT", "NON_HZ_DISTRICT"))
        or bool(PHONE_CAND_RE.search(norm_addr))
        or bool(INSTRUCTION_CAND_RE.search(norm_addr))
        or bool(STATION_TAIL_RE.search(norm_addr))
        or ("不详" in raw_town)
    )
    return "ROUTE_TO_STAGE3_LLM" if needs_llm else "FAST_PATH_PASS"


def benchmark_slice(
    addrs: list[str],
    dists: list[str],
    towns: list[str],
    n: int,
    engine: HangzhouAdminEngine,
    brushing_keys: set[tuple[str, str]],
) -> dict:
    # Detailed latency sampling on first 20,000 records for exact P50/P95/P99 in microseconds
    sample_n = min(20_000, n)
    lat_us = np.empty(sample_n, dtype=np.float64)
    routes = Counter()

    t0 = time.perf_counter()
    for i in range(n):
        if i < sample_n:
            ts = time.perf_counter()
            r = run_stage1_stage2_once(addrs[i], dists[i], towns[i], engine, brushing_keys)
            lat_us[i] = (time.perf_counter() - ts) * 1e6
        else:
            r = run_stage1_stage2_once(addrs[i], dists[i], towns[i], engine, brushing_keys)
        routes[r] += 1
    total_sec = time.perf_counter() - t0

    qps = round(n / total_sec, 1)
    llm_ratio = round(routes["ROUTE_TO_STAGE3_LLM"] / n, 4)
    fast_offload_ratio = round(1.0 - llm_ratio, 4)
    return {
        "num_waybills": n,
        "total_sec": round(total_sec, 3),
        "throughput_qps_single_core": qps,
        "avg_latency_us": round((total_sec * 1e6) / n, 2),
        "p50_latency_us": round(float(np.percentile(lat_us, 50)), 2),
        "p95_latency_us": round(float(np.percentile(lat_us, 95)), 2),
        "p99_latency_us": round(float(np.percentile(lat_us, 99)), 2),
        "route_breakdown": dict(routes),
        "stage1_2_offload_ratio": fast_offload_ratio,
        "stage3_llm_routing_ratio": llm_ratio,
        "est_1m_waybills_single_core_sec": round(1_000_000 / qps, 1),
    }


def main() -> None:
    parquet_path = INTERIM_DIR / "hz_stage1_tagged_388k.parquet"
    print(f"[1/3] Loading 388k waybills & unsupervised brushing hotspots from {parquet_path.name}...")
    tbl = pq.read_table(
        parquet_path,
        columns=[
            "address",
            "raw_district",
            "raw_township",
            "norm_district",
            "road_no",
            "group_cross_town_anomaly",
            "group_fake_aoi_cluster",
        ],
    )
    d = tbl.to_pydict()
    n_total = tbl.num_rows
    brushing_keys = {
        (d["norm_district"][i] or "", d["road_no"][i] or "")
        for i in range(n_total)
        if (d["group_cross_town_anomaly"][i] or d["group_fake_aoi_cluster"][i])
        and d["road_no"][i]
        and "号" in d["road_no"][i]
    }
    addrs = d["address"]
    dists = d["raw_district"]
    towns = d["raw_township"]
    engine = HangzhouAdminEngine()

    print(f"[2/3] Running CPU Funnel Benchmarks (100,000 & full {n_total:,} waybills)...")
    res_100k = benchmark_slice(addrs, dists, towns, 100_000, engine, brushing_keys)
    res_full = benchmark_slice(addrs, dists, towns, n_total, engine, brushing_keys)

    report = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "source_parquet": parquet_path.name,
        "indexed_brushing_hotspots": len(brushing_keys),
        "benchmarks": {
            "100k_waybills": res_100k,
            "full_388k_waybills": res_full,
        },
    }

    out_path = OUTPUTS_DIR / "reports" / "perf" / "cpu_funnel_388k_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[3/3] Done! Saved report -> {out_path}")
    for name, r in report["benchmarks"].items():
        print(
            f"  [{name:18s}] {r['num_waybills']:>7,} rows in {r['total_sec']:5.2f}s | "
            f"QPS={r['throughput_qps_single_core']:>8,.1f} req/s | "
            f"P50/P95/P99={r['p50_latency_us']:5.1f}/{r['p95_latency_us']:5.1f}/{r['p99_latency_us']:6.1f} us | "
            f"CPU分流={r['stage1_2_offload_ratio']:.1%} | 进LLM={r['stage3_llm_routing_ratio']:.1%}"
        )


if __name__ == "__main__":
    main()
