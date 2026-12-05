"""
Phase 1 - Script 01: V1 Audit, Batch Anti-Brushing, Hangzhou Admin Upgrade, and Non-Destructive Tagging.

Reads:
  - data/330100_clean.csv (read-only)
  - data/gazetteer/hz_admin_tree_2026.json
  - data/gazetteer/admin_alias_rules_v1.json

Outputs:
  - data/interim/hz_v1_audit_report.json
  - data/interim/hz_stage1_tagged_388k.parquet
  - data/interim/hz_hard_cases_pool.parquet
  - data/gazetteer/unknown_admin_signals.jsonl
"""
from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from common import (
    INTERIM_DIR,
    RAW_CSV,
    UNKNOWN_SIGNALS_PATH,
    HangzhouAdminEngine,
    compute_split_key,
    extract_road_no,
    mask_pii_structure_preserving,
    normalize_text_lossless,
)

# ---------------------------------------------------------------------------
# Non-destructive regex detectors (NEVER delete text in Stage 1!)
# ---------------------------------------------------------------------------
PHONE_CAND_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|转\d{3,6}|(?:电话|联系|手机)[:：]?\s*\d{7,11}")
INSTRUCTION_CAND_RE = re.compile(
    r"(送货上门|请送|不要放|别放|拒收|放门口|放驿站|放前台|放保安|放快递柜|扫码收货|退回|退货|勿发|不要发|补面单|收不了货|别敲门|提前联系|打电话|谢谢|麻烦|务必|切记)"
)
STATION_TAIL_RE = re.compile(
    r"(菜鸟驿站|兔喜生活|兔喜快递|丰巢|妈妈驿站|快递驿站|驿站|快递柜|代收点|蜂巢|中邮驿站|蓝店|小兵驿站)"
)
NON_ADDRESS_NOTE_RE = re.compile(
    r"(补面单|补发面单|收不了货|勿发|空包|刷单|测试地址|无需发货|不用发货|已退货|仅退款|不要发货)"
)
UNIT_RE = re.compile(r"(\d{1,4})\s*单元")
FLOOR_RE = re.compile(r"(\d{1,4})\s*(?:层|楼|F\b)")
BLDG_RE = re.compile(r"(\d{1,4})\s*(?:栋|幢|号楼)")

# Extract candidate AOI (community/building/park/shop) right after road_no (excluding road/street tokens)
AOI_EXTRACT_RE = re.compile(
    r"(?:号|弄|巷|路|街|村)\s*([\u4e00-\u9fa5A-Za-z0-9]{2,16}?(?:小区|花园|公寓|大厦|广场|园区|产业园|中心|城|府|苑|雅苑|新村|嘉园|家园|华庭|名苑|公馆|国际|科技园|工业园|创业园|超市|酒店|宾馆|学校|医院|写字楼|商城|市场))"
)
SHOP_OR_NUMERIC_ENTITY_RE = re.compile(
    r"(\d+[\u4e00-\u9fa5]{1,6}(?:店|超市|台球|棋牌|餐馆|饭店|理发|美容|药房|便利店|网吧|宾馆|酒店)|"
    r"[A-Za-z]\d{2,4}|"
    r"\d+信箱|\d+-\d+号|"
    r"黑8台球|包子店)"
)
ADMIN_PREFIX_STRIP_RE = re.compile(
    r"^(?:浙江省?)?(?:杭州市?)?(?:[\u4e00-\u9fa5]{2,4}(?:区|县|市))?(?:[\u4e00-\u9fa5]{2,6}(?:街道|镇|乡))?"
)


def check_physical_bound_violation(text: str) -> bool:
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


def extract_aoi_candidate(text: str) -> str:
    body = ADMIN_PREFIX_STRIP_RE.sub("", text).strip()
    m = AOI_EXTRACT_RE.search(body)
    if not m:
        return ""
    cand = m.group(1)
    # Strip any residual leading road/house-number prefix if regex started early
    cand = re.sub(r"^.*?[路街巷弄]\d*(?:-\d+)?号?", "", cand)
    cand = re.sub(r"^\d+(?:-\d+)?号", "", cand)
    return cand if len(cand) >= 3 else ""


def check_v1_damage(raw_addr: str, pure_addr: str, flags: str) -> bool:
    """Detect likely V1 destructive regex deletion (e.g., has_goods or core digits/shop names deleted)."""
    if not raw_addr or not pure_addr or raw_addr == pure_addr:
        return False
    if "has_goods" in flags:
        return True
    # Check if V1 deleted a shop keyword or digits that are not phone numbers
    if "超市" in raw_addr and "超市" not in pure_addr:
        return True
    if "台球" in raw_addr and "台球" not in pure_addr:
        return True
    if "包子" in raw_addr and "包子" not in pure_addr:
        return True
    # Check semantic reversal: "拒收" / "不要放" deleted while "丰巢"/"驿站" kept
    if any(k in raw_addr for k in ("拒收", "不要放", "别放")) and not any(
        k in pure_addr for k in ("拒收", "不要放", "别放")
    ):
        if any(s in pure_addr for s in ("丰巢", "驿站", "快递柜")):
            return True
    # Check if V1 left broken tail fragments like "包装好产品", "店里", "送至店内"
    if len(pure_addr) < len(raw_addr) - 4 and any(
        k in pure_addr[-8:] for k in ("包装好", "送至店内", "请送", "谢谢")
    ):
        return True
    return False


def main() -> None:
    t0 = time.time()
    engine = HangzhouAdminEngine()

    print(f"[1/4] Reading {RAW_CSV} ...")
    rows: list[dict] = []
    with open(RAW_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            raw_addr = r.get("address") or ""
            pure_v1 = r.get("pure_address") or ""
            canon_v1 = r.get("canonical_address") or ""
            flags_v1 = r.get("flags") or ""
            conf_v1 = float(r.get("confidence") or 0.0)
            pure_changed_v1 = int(r.get("pure_changed") or 0)
            admin_status_v1 = r.get("admin_status") or ""

            norm_addr = normalize_text_lossless(raw_addr)
            norm_district, norm_township, upgrade_tag = engine.upgrade_admin(
                r.get("district") or r.get("src_county"),
                r.get("township") or r.get("src_town"),
                norm_addr,
            )
            road_name, road_no = extract_road_no(norm_addr)
            aoi_cand = extract_aoi_candidate(norm_addr)
            body_after_admin = ADMIN_PREFIX_STRIP_RE.sub("", norm_addr).strip()
            split_key = compute_split_key(norm_district, road_no, body_after_admin)

            has_phone = bool(PHONE_CAND_RE.search(norm_addr))
            has_instr = bool(INSTRUCTION_CAND_RE.search(norm_addr))
            has_station = bool(STATION_TAIL_RE.search(norm_addr))
            is_non_addr_note = bool(NON_ADDRESS_NOTE_RE.search(norm_addr))
            is_town_only = len(body_after_admin) <= 2
            has_buxiang = ("不详" in (r.get("township") or "")) or ("不详乡镇" in norm_addr)
            phys_viol = check_physical_bound_violation(norm_addr)
            v1_dmg = check_v1_damage(raw_addr, pure_v1, flags_v1)
            has_shop_num = bool(SHOP_OR_NUMERIC_ENTITY_RE.search(norm_addr))

            rows.append(
                {
                    "row_id": idx,
                    "source": r.get("source") or "330100",
                    "address": raw_addr,
                    "norm_address": norm_addr,
                    "pure_address_v1": pure_v1,
                    "canonical_address_v1": canon_v1,
                    "raw_district": r.get("district") or "",
                    "raw_township": r.get("township") or "",
                    "norm_province": "浙江省",
                    "norm_city": "杭州市",
                    "norm_district": norm_district,
                    "norm_township": norm_township,
                    "admin_upgrade_tag": upgrade_tag,
                    "admin_valid_2026": (
                        (norm_district in engine.valid_townships)
                        and (norm_township == "" or engine.is_valid_pair(norm_district, norm_township))
                    ),
                    "township_present": bool(norm_township),
                    "admin_status_v1": admin_status_v1,
                    "flags_v1": flags_v1,
                    "confidence_v1": conf_v1,
                    "pure_changed_v1": pure_changed_v1,
                    "road_name": road_name,
                    "road_no": road_no,
                    "aoi_candidate": aoi_cand,
                    "body_len": len(body_after_admin),
                    "split_key": split_key,
                    "has_phone_candidate": has_phone,
                    "has_instruction_candidate": has_instr,
                    "has_station_tail": has_station,
                    "is_non_address_note": is_non_addr_note,
                    "is_town_only_short": is_town_only,
                    "has_buxiang_town": has_buxiang,
                    "physical_bound_violation": phys_viol,
                    "v1_possible_damage": v1_dmg,
                    "has_shop_or_numeric_entity": has_shop_num,
                }
            )

    n_total = len(rows)
    print(f"[2/4] Loaded {n_total:,} rows in {time.time() - t0:.1f}s. Computing group anti-brushing stats...")

    # Group statistics by (norm_district, road_no) where road_no has a house number
    road_townships: dict[tuple[str, str], set[str]] = defaultdict(set)
    road_aoi_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    road_total_counts: Counter = Counter()

    for row in rows:
        rn = row["road_no"]
        if not rn or "号" not in rn:
            continue
        key = (row["norm_district"], rn)
        road_total_counts[key] += 1
        if row["norm_township"]:
            road_townships[key].add(row["norm_township"])
        if row["aoi_candidate"]:
            road_aoi_counts[key][row["aoi_candidate"]] += 1

    # Compute anomaly sets
    cross_town_keys: set[tuple[str, str]] = set()
    fake_aoi_keys: set[tuple[str, str]] = set()
    singleton_ratio_map: dict[tuple[str, str], float] = {}

    for key, cnt in road_total_counts.items():
        if len(road_townships[key]) >= 4:
            cross_town_keys.add(key)
        aoi_counter = road_aoi_counts[key]
        if aoi_counter:
            singletons = sum(1 for v in aoi_counter.values() if v == 1)
            total_distinct = len(aoi_counter)
            ratio = singletons / total_distinct if total_distinct > 0 else 0.0
            singleton_ratio_map[key] = round(ratio, 4)
            if singletons > 30 and ratio >= 0.65:
                fake_aoi_keys.add(key)
        else:
            singleton_ratio_map[key] = 0.0

    # Attach group features & determine hard_case flag
    hard_rows: list[dict] = []
    unknown_town_counter: Counter = Counter()
    unknown_town_samples: dict[tuple[str, str], list[str]] = defaultdict(list)

    stats = Counter()
    upgrade_counts = Counter()

    for row in rows:
        rn = row["road_no"]
        key = (row["norm_district"], rn) if (rn and "号" in rn) else None
        dist_town_cnt = len(road_townships[key]) if key else 0
        s_ratio = singleton_ratio_map.get(key, 0.0) if key else 0.0
        is_cross_town = key in cross_town_keys if key else False
        is_fake_aoi = key in fake_aoi_keys if key else False

        row["distinct_township_cnt"] = dist_town_cnt
        row["singleton_aoi_ratio"] = s_ratio
        row["group_cross_town_anomaly"] = is_cross_town
        row["group_fake_aoi_cluster"] = is_fake_aoi

        is_brushing_suspect = is_cross_town or is_fake_aoi or row["physical_bound_violation"]
        row["is_brushing_suspect"] = is_brushing_suspect

        # Hard case pool routing criteria (Stage 3 candidates)
        is_hard = (
            is_brushing_suspect
            or row["v1_possible_damage"]
            or row["is_non_address_note"]
            or row["is_town_only_short"]
            or row["has_buxiang_town"]
            or row["has_instruction_candidate"]
            or row["has_phone_candidate"]
            or (not row["admin_valid_2026"])
            or (row["admin_upgrade_tag"] in ("SPLIT_AMBIGUOUS_KEPT", "NON_HZ_DISTRICT"))
            or ("admin_conflict" in row["flags_v1"])
        )
        row["is_hard_case"] = is_hard
        if is_hard:
            hard_rows.append(row)

        # Audit counters
        if row["admin_upgrade_tag"]:
            upgrade_counts[row["admin_upgrade_tag"]] += 1
        if row["v1_possible_damage"]:
            stats["v1_possible_damage"] += 1
        if "has_goods" in row["flags_v1"]:
            stats["v1_flag_has_goods"] += 1
        if row["has_instruction_candidate"]:
            stats["has_instruction_candidate"] += 1
        if row["has_phone_candidate"]:
            stats["has_phone_candidate"] += 1
        if row["has_station_tail"]:
            stats["has_station_tail"] += 1
        if row["is_non_address_note"]:
            stats["is_non_address_note"] += 1
        if row["is_town_only_short"]:
            stats["is_town_only_short"] += 1
        if row["has_buxiang_town"]:
            stats["has_buxiang_town"] += 1
        if row["physical_bound_violation"]:
            stats["physical_bound_violation"] += 1
        if is_cross_town:
            stats["group_cross_town_anomaly"] += 1
        if is_fake_aoi:
            stats["group_fake_aoi_cluster"] += 1
        if is_brushing_suspect:
            stats["total_brushing_suspect"] += 1
        if row["raw_district"] == "浙江省杭州市":
            stats["raw_district_shift_hz"] += 1
        if not row["admin_valid_2026"]:
            stats["admin_invalid_after_stage1"] += 1
            # Collect reverse feedback signals for Project 1 (unknown townships under valid HZ districts)
            d, t = row["norm_district"], row["norm_township"]
            if d in engine.valid_townships and t and "不详" not in t and len(t) >= 2:
                ukey = (d, t)
                unknown_town_counter[ukey] += 1
                if len(unknown_town_samples[ukey]) < 3:
                    unknown_town_samples[ukey].append(mask_pii_structure_preserving(row["norm_address"]))

    print(f"[3/4] Writing Parquet files ({n_total:,} full, {len(hard_rows):,} hard cases)...")
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    full_table = pa.Table.from_pylist(rows)
    pq.write_table(full_table, INTERIM_DIR / "hz_stage1_tagged_388k.parquet", compression="snappy")

    hard_table = pa.Table.from_pylist(hard_rows)
    pq.write_table(hard_table, INTERIM_DIR / "hz_hard_cases_pool.parquet", compression="snappy")

    # Top cross-town and fake-aoi brushing hotspots for the audit report
    top_cross_town = sorted(
        [(f"{k[0]} {k[1]}", len(road_townships[k]), road_total_counts[k]) for k in cross_town_keys],
        key=lambda x: (-x[1], -x[2]),
    )[:20]
    top_fake_aoi = sorted(
        [
            (
                f"{k[0]} {k[1]}",
                sum(1 for v in road_aoi_counts[k].values() if v == 1),
                singleton_ratio_map[k],
                road_total_counts[k],
            )
            for k in fake_aoi_keys
        ],
        key=lambda x: (-x[1], -x[3]),
    )[:20]

    audit_report = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "source_file": str(RAW_CSV.name),
        "total_rows": n_total,
        "hard_cases_pool_rows": len(hard_rows),
        "hard_cases_ratio": round(len(hard_rows) / n_total, 4),
        "five_v1_defects_summary": {
            "1_destructive_regex_and_shop_damage": {
                "v1_flag_has_goods_rows": stats["v1_flag_has_goods"],
                "v1_possible_damage_rows": stats["v1_possible_damage"],
            },
            "2_instruction_and_pii_noise": {
                "has_instruction_candidate_rows": stats["has_instruction_candidate"],
                "has_phone_candidate_rows": stats["has_phone_candidate"],
                "has_station_tail_rows": stats["has_station_tail"],
                "is_non_address_note_rows": stats["is_non_address_note"],
            },
            "3_brushing_and_fake_address_clusters": {
                "group_cross_town_anomaly_rows": stats["group_cross_town_anomaly"],
                "group_cross_town_distinct_roads": len(cross_town_keys),
                "group_fake_aoi_cluster_rows": stats["group_fake_aoi_cluster"],
                "group_fake_aoi_distinct_roads": len(fake_aoi_keys),
                "physical_bound_violation_rows": stats["physical_bound_violation"],
                "total_brushing_suspect_rows": stats["total_brushing_suspect"],
                "top_cross_town_hotspots": [
                    {"road": r, "distinct_townships": dt, "row_count": c} for r, dt, c in top_cross_town
                ],
                "top_fake_aoi_hotspots": [
                    {"road": r, "singleton_aois": sa, "singleton_ratio": sr, "row_count": c}
                    for r, sa, sr, c in top_fake_aoi
                ],
            },
            "4_fuzzy_and_incomplete_addresses": {
                "is_town_only_short_rows": stats["is_town_only_short"],
                "has_buxiang_town_rows": stats["has_buxiang_town"],
            },
            "5_legacy_admin_and_shift_anomalies": {
                "raw_district_shift_hz_rows": stats["raw_district_shift_hz"],
                "stage1_upgrade_counts": dict(upgrade_counts),
                "remaining_invalid_admin_rows": stats["admin_invalid_after_stage1"],
            },
        },
    }

    report_path = INTERIM_DIR / "hz_v1_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, ensure_ascii=False, indent=2)

    # Emit reverse feedback signals to Project 1 (unknown_admin_signals.jsonl)
    now_iso = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    sig_count = 0
    with open(UNKNOWN_SIGNALS_PATH, "w", encoding="utf-8") as f:
        for idx, ((dist, town), cnt) in enumerate(unknown_town_counter.most_common(50), start=1):
            if cnt < 10:
                break
            adcode = engine.district_to_adcode.get(dist, "330100")
            sig = {
                "signal_id": f"SIG-20261202-{adcode}-{idx:02d}",
                "province": "浙江省",
                "city": "杭州市",
                "district": dist,
                "unknown_township": town,
                "hit_count": cnt,
                "first_seen_at": now_iso,
                "masked_samples": unknown_town_samples[(dist, town)],
                "status": "OPEN",
            }
            f.write(json.dumps(sig, ensure_ascii=False) + "\n")
            sig_count += 1

    print(f"[4/4] Done in {time.time() - t0:.1f}s!")
    print(f"  -> Audit report : {report_path}")
    print(f"  -> Tagged table : {INTERIM_DIR / 'hz_stage1_tagged_388k.parquet'}")
    print(f"  -> Hard pool    : {INTERIM_DIR / 'hz_hard_cases_pool.parquet'} ({len(hard_rows):,} rows)")
    print(f"  -> Reverse sigs : {UNKNOWN_SIGNALS_PATH} ({sig_count} high-freq unknown townships)")


if __name__ == "__main__":
    main()
