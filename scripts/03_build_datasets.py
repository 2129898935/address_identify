"""
Phase 2 - Script 03: Leakage-Free, Structure-Preserving Masked Dataset & Golden Eval Builder.

Reads:
  - data/interim/hz_stage1_tagged_388k.parquet
  - data/gazetteer/hz_road_aoi_seed.duckdb
  - data/gazetteer/hz_admin_tree_2026.json

Outputs:
  1. data/eval/hz_golden_eval_1200.jsonl       (1,200 stratified golden eval benchmark)
  2. data/eval/hz_eval_split_keys.txt          (blacklisted split_keys for anti-leakage)
  3. data/datasets/hz_sft_train_12k.jsonl      (12,000 SFT training samples, ChatML)
  4. data/datasets/hz_sft_val_1k.jsonl         (1,000 SFT validation samples, disjoint keys)
  5. data/datasets/hz_dpo_pairs_5k.jsonl       (5,000 DPO preference pairs)
  6. data/datasets/hz_grpo_prompts_2k.jsonl    (2,000 GRPO RLVR prompts + verifiable_meta)
  7. data/datasets/hz_agent_traj_3k.jsonl      (3,000 Tool-Agent multi-turn trajectories)
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter, defaultdict

import duckdb
import pyarrow.parquet as pq

from common import (
    DATASETS_DIR,
    DUCKDB_PATH,
    EVAL_DIR,
    INTERIM_DIR,
    AddressNormOutput,
    AdminNorm,
    HangzhouAdminEngine,
    mask_pii_structure_preserving,
    normalize_text_lossless,
)

SEED = 20261202

SYSTEM_PROMPT = (
    "你是杭州市运单地址规范化专家。请将输入地址解析为严格合法的8字段JSON："
    "admin_norm(province/city/district/township)、pure_address、canonical_aoi、detail_room、"
    "extracted_station、extracted_instruction、extracted_pii、validity_label。"
    "规则：1.严禁删除商铺名或篡改门牌数字；2.无损剥离配送备注、驿站尾缀与脱敏手机号/收件人；"
    "3.升级杭州旧行政区划；4.validity_label仅限VALID_DELIVERABLE/FUZZY_MISSING_DETAIL/"
    "FAKE_BRUSHING_SUSPECT/NON_ADDRESS_NOTE/ADMIN_CONFLICT五选一。仅输出JSON。"
)

AGENT_SYSTEM_PROMPT = (
    "你是杭州市疑难运单地址消歧Agent。可使用只读地理工具(resolve_township_by_road, verify_road_aoi, lookup_aoi_hierarchy)"
    "在1~2步内核验道路、补全不详乡镇或归一同门牌小区缩写，最后输出严格8字段JSON。严禁篡改核心门牌数字。"
)

# Regexes for structured non-destructive slot extraction
PII_EXTRACT_RE = re.compile(
    r"((?:电话|联系|手机)[:：]?\s*1[3-9]\d{9}(?:转\d{3,6})?|"
    r"(?<!\d)1[3-9]\d{9}(?:转\d{3,6})?(?!\d)|"
    r"[\u4e00-\u9fa5]{2,3}(?:收|先生|女士)(?=$|[\s,，。;；)）]))"
)
INSTR_EXTRACT_RE = re.compile(
    r"((?:麻烦|请|务必|切记)?(?:不要放|别放|拒收|送货上门|送至店内|送到店里|放门口|放驿站|放前台|放保安|放快递柜|"
    r"扫码收货|别敲门|提前联系|打电话|包装好退回|退回请保持|退件放退货框|丰巢拒收请送上门)[^,，。;；]{0,40})"
)
STATION_EXTRACT_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9]{0,8}(?:菜鸟驿站|兔喜生活|兔喜快递|丰巢快递柜|丰巢|妈妈驿站|快递驿站|快递柜|代收点)[A-Za-z0-9\-]{0,6})"
)
DETAIL_ROOM_RE = re.compile(
    r"(\d{1,3}(?:栋|幢|号楼|座)(?:[A-Za-z0-9\-一二三四五六七八九十]{0,6}(?:单元|梯))?(?:\d{1,3}[楼层F])?(?:\d{1,5}[室号户]?)?|"
    r"\d{1,3}单元\d{1,5}[室号]?|\d{1,3}[楼层F]\d{0,4}[室号]?|\d{3,4}室)"
)
DIGITS_RE = re.compile(r"\d+")

SYNTHETIC_NOISE_TEMPLATES = [
    "{addr} 请送货上门不要放驿站谢谢",
    "{addr} 丰巢拒收请送上门 13900001234",
    "{addr} 放门口别敲门 陈明收",
    "{addr} 13988886666转1234 提前联系",
    "{addr} 菜鸟驿站代收 谢谢",
    "{addr} 扫码收货 勿放快递柜",
]

SYNTHETIC_NON_ADDRESS_NOTES = [
    "补面单无需发货",
    "补发面单收不了货勿发",
    "已申请仅退款不要发货",
    "测试地址请勿发出谢谢",
    "补差价专用无需寄出包裹",
    "空包补单不要实际派送",
    "联系客服改地址暂勿发货",
    "退货补拍运费无需发货",
    "客户拒收不要发快递谢谢",
    "门店自提不需要发物流",
    "电子券核销无需寄送实物",
    "刷单补发单号请勿联系收件人",
]


def load_gazetteer_maps() -> tuple[dict[tuple[str, str], str], dict[tuple[str, str, str], str], dict[tuple[str, str], list[dict]]]:
    """Load fast lookup maps from DuckDB gazetteer."""
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)

    # 1. (district, road_no) -> most frequent township
    rt_rows = con.execute(
        """
        SELECT district, road_no, township, SUM(freq) AS f
        FROM road_township_map
        WHERE road_no != ''
        GROUP BY 1, 2, 3
        ORDER BY district, road_no, f DESC
        """
    ).fetchall()
    road_to_town: dict[tuple[str, str], str] = {}
    for d, rno, t, _ in rt_rows:
        if (d, rno) not in road_to_town:
            road_to_town[(d, rno)] = t

    # 2. (district, road_no, variant_aoi) -> canonical_aoi
    var_rows = con.execute(
        "SELECT district, road_no, variant_aoi, canonical_aoi FROM aoi_road_variants"
    ).fetchall()
    aoi_variant_map: dict[tuple[str, str, str], str] = {
        (d, rno, var): canon for d, rno, var, canon in var_rows
    }

    # 3. (district, road_no) -> top AOIs for tool responses
    seed_rows = con.execute(
        """
        SELECT district, road_no, township, aoi_name, freq
        FROM road_aoi_seed
        WHERE road_no != ''
        ORDER BY district, road_no, freq DESC
        """
    ).fetchall()
    road_aois: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for d, rno, t, aoi, freq in seed_rows:
        if len(road_aois[(d, rno)]) < 5:
            road_aois[(d, rno)].append({"township": t, "aoi_name": aoi, "freq": int(freq)})

    con.close()
    return road_to_town, aoi_variant_map, road_aois


def build_silver_target(
    row: dict,
    road_to_town: dict[tuple[str, str], str],
    aoi_variant_map: dict[tuple[str, str, str], str],
    masked_input: str,
) -> AddressNormOutput:
    """Build a clean, Pydantic-validated 8-field target JSON from Stage 1 signals + DuckDB gazetteer."""
    dist = row["norm_district"]
    town = row["norm_township"]
    rno = row["road_no"]

    # Resolve missing/buxiang township via DuckDB road_township_map
    if (not town or "不详" in town) and dist and rno:
        resolved = road_to_town.get((dist, rno), "")
        if resolved:
            town = resolved

    # Extract slots non-destructively from masked_input
    pii_matches = [m.group(0).strip() for m in PII_EXTRACT_RE.finditer(masked_input)]
    extracted_pii = " ".join(dict.fromkeys(pii_matches))

    instr_matches = [m.group(0).strip() for m in INSTR_EXTRACT_RE.finditer(masked_input)]
    extracted_instruction = " ".join(dict.fromkeys(instr_matches))

    station_matches = [m.group(0).strip() for m in STATION_EXTRACT_RE.finditer(masked_input)]
    extracted_station = station_matches[-1] if station_matches else ""

    room_match = DETAIL_ROOM_RE.search(masked_input)
    detail_room = room_match.group(0) if room_match else ""

    # Construct pure_address by stripping ONLY verified PII and instruction tails (never shops/digits)
    pure = masked_input
    for pii in pii_matches:
        pure = pure.replace(pii, "")
    for ins in instr_matches:
        pure = pure.replace(ins, "")
    # Upgrade legacy district/township inside pure_address when deterministic
    raw_d = row["raw_district"]
    raw_t = row["raw_township"]
    if raw_d and dist and raw_d != dist and raw_d in pure and row["admin_upgrade_tag"] in (
        "DIRECT_RENAME",
        "CONDITIONAL_BY_CHILD",
    ):
        pure = pure.replace(raw_d, dist, 1)
    if raw_t and town and raw_t != town and raw_t in pure and "不详" not in raw_t:
        pure = pure.replace(raw_t, town, 1)
    if "不详乡镇" in pure and town:
        pure = pure.replace("不详乡镇", town, 1)

    # Canonical AOI normalization via DuckDB variants
    aoi_cand = row["aoi_candidate"] or ""
    canonical_aoi = aoi_variant_map.get((dist, rno, aoi_cand), aoi_cand)
    if aoi_cand and canonical_aoi != aoi_cand and aoi_cand in pure:
        pure = pure.replace(aoi_cand, canonical_aoi, 1)

    pure = normalize_text_lossless(pure).strip(" ,，。;；()（）")

    # Determine 5-class validity_label
    if row["is_non_address_note"]:
        label = "NON_ADDRESS_NOTE"
    elif row["is_brushing_suspect"]:
        label = "FAKE_BRUSHING_SUSPECT"
    elif row["admin_upgrade_tag"] in ("NON_HZ_DISTRICT", "SPLIT_AMBIGUOUS_KEPT") or (
        not row["admin_valid_2026"] and "admin_conflict" in row["flags_v1"]
    ):
        label = "ADMIN_CONFLICT"
    elif row["is_town_only_short"] or (row["body_len"] <= 4 and not rno):
        label = "FUZZY_MISSING_DETAIL"
    else:
        label = "VALID_DELIVERABLE"

    return AddressNormOutput(
        admin_norm=AdminNorm(
            province="浙江省",
            city="杭州市",
            district=dist,
            township=town,
        ),
        pure_address=pure,
        canonical_aoi=canonical_aoi,
        detail_room=detail_room,
        extracted_station=extracted_station,
        extracted_instruction=extracted_instruction,
        extracted_pii=extracted_pii,
        validity_label=label,
    )


def format_sft_record(user_input: str, target: AddressNormOutput, meta: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请规范化以下运单地址：\n{user_input}"},
            {"role": "assistant", "content": target.model_dump_json(ensure_ascii=False)},
        ],
        "meta": meta,
    }


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)

    print("[1/6] Loading Stage 1 tagged parquet & DuckDB gazetteer maps...")
    table = pq.read_table(INTERIM_DIR / "hz_stage1_tagged_388k.parquet")
    rows = table.to_pylist()
    road_to_town, aoi_variant_map, road_aois = load_gazetteer_maps()
    print(f"  Loaded {len(rows):,} rows, {len(road_to_town):,} road->township entries, {len(aoi_variant_map):,} AOI variants.")

    # Index rows into stratified candidate pools
    pools: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["v1_possible_damage"] or row["has_shop_or_numeric_entity"] or ("has_goods" in row["flags_v1"]):
            pools["shop_numeric"].append(row)
        if row["has_instruction_candidate"] and not row["is_brushing_suspect"]:
            pools["instruction"].append(row)
        if row["is_non_address_note"]:
            pools["non_addr_note"].append(row)
        elif row["is_brushing_suspect"]:
            pools["brushing"].append(row)
        if row["is_town_only_short"] or (row["body_len"] <= 4 and not row["road_no"]):
            pools["fuzzy"].append(row)
        if row["admin_upgrade_tag"] in ("NON_HZ_DISTRICT", "SPLIT_AMBIGUOUS_KEPT") or (
            not row["admin_valid_2026"] and "admin_conflict" in row["flags_v1"]
        ):
            pools["admin_conflict"].append(row)
        elif row["admin_upgrade_tag"] in ("DIRECT_RENAME", "CONDITIONAL_BY_CHILD", "FIXED_SHIFT") or row["has_buxiang_town"]:
            pools["legacy_admin"].append(row)
        if (row["norm_district"], row["road_no"], row["aoi_candidate"]) in aoi_variant_map or (
            row["aoi_candidate"] and len(road_aois.get((row["norm_district"], row["road_no"]), [])) >= 2
        ):
            pools["aoi_synonym"].append(row)
        if (
            not row["is_hard_case"]
            and row["admin_valid_2026"]
            and row["pure_changed_v1"] == 0
            and row["confidence_v1"] >= 0.99
            and row["road_no"]
            and row["body_len"] >= 6
        ):
            pools["clean_standard"].append(row)

    for k, v in pools.items():
        rng.shuffle(v)
        print(f"  Pool {k:16s}: {len(v):,} candidates")

    # =========================================================================
    # 1. Build hz_golden_eval_1200.jsonl FIRST + freeze split_keys blacklist!
    # =========================================================================
    print("[2/6] Building 1,200-sample stratified Golden Eval Set (anti-leakage locked)...")
    eval_quotas = [
        ("bucket_1_shop_numeric_entity", "shop_numeric", 200),
        ("bucket_2_complex_instruction", "instruction", 200),
        ("bucket_3_brushing_fake", "brushing", 170),
        ("bucket_3_brushing_fake", "non_addr_note", 30),
        ("bucket_4_fuzzy_incomplete", "fuzzy", 150),
        ("bucket_5_legacy_admin_buxiang", "legacy_admin", 105),
        ("bucket_5_legacy_admin_buxiang", "admin_conflict", 45),
        ("bucket_6_aoi_synonym", "aoi_synonym", 200),
        ("bucket_7_clean_standard", "clean_standard", 100),
    ]

    golden_records: list[dict] = []
    eval_split_keys: set[str] = set()
    used_row_ids: set[int] = set()

    for bucket_name, pool_key, quota in eval_quotas:
        taken = 0
        key_usage: Counter = Counter()
        # First pass: prefer diverse split_keys (max 2 per key so eval covers wide road diversity)
        for row in pools[pool_key]:
            if taken >= quota:
                break
            rid = row["row_id"]
            sk = row["split_key"]
            if rid in used_row_ids or key_usage[sk] >= 2:
                continue
            masked_addr = mask_pii_structure_preserving(row["norm_address"])
            target = build_silver_target(row, road_to_town, aoi_variant_map, masked_addr)
            golden_records.append(
                {
                    "eval_id": f"HZ-EVAL-{len(golden_records) + 1:04d}",
                    "row_id": rid,
                    "split_key": sk,
                    "bucket": bucket_name,
                    "input_address": masked_addr,
                    "v1_pure_address": mask_pii_structure_preserving(row["pure_address_v1"]),
                    "v1_flags": row["flags_v1"],
                    "v1_confidence": row["confidence_v1"],
                    "target": target.model_dump(),
                    "human_verified": False,
                }
            )
            used_row_ids.add(rid)
            eval_split_keys.add(sk)
            key_usage[sk] += 1
            taken += 1
        # Second pass if pool had fewer unique split_keys than quota/2
        if taken < quota:
            for row in pools[pool_key]:
                if taken >= quota:
                    break
                rid = row["row_id"]
                if rid in used_row_ids:
                    continue
                masked_addr = mask_pii_structure_preserving(row["norm_address"])
                target = build_silver_target(row, road_to_town, aoi_variant_map, masked_addr)
                golden_records.append(
                    {
                        "eval_id": f"HZ-EVAL-{len(golden_records) + 1:04d}",
                        "row_id": rid,
                        "split_key": row["split_key"],
                        "bucket": bucket_name,
                        "input_address": masked_addr,
                        "v1_pure_address": mask_pii_structure_preserving(row["pure_address_v1"]),
                        "v1_flags": row["flags_v1"],
                        "v1_confidence": row["confidence_v1"],
                        "target": target.model_dump(),
                        "human_verified": False,
                    }
                )
                used_row_ids.add(rid)
                eval_split_keys.add(row["split_key"])
                taken += 1
        print(f"  Eval {bucket_name:32s}: {taken}/{quota}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_DIR / "hz_golden_eval_1200.jsonl", "w", encoding="utf-8") as f:
        for rec in golden_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(EVAL_DIR / "hz_eval_split_keys.txt", "w", encoding="utf-8") as f:
        for sk in sorted(eval_split_keys):
            f.write(sk + "\n")

    # Filter ALL pools to strictly exclude eval_split_keys!
    train_pools: dict[str, list[dict]] = {
        k: [r for r in v if r["split_key"] not in eval_split_keys] for k, v in pools.items()
    }
    # Reserve ~8% of non-eval split_keys strictly for sft_val (zero overlap with sft_train!)
    all_non_eval_keys = sorted({r["split_key"] for r in rows if r["split_key"] not in eval_split_keys})
    rng.shuffle(all_non_eval_keys)
    val_split_keys = set(all_non_eval_keys[: max(1500, int(len(all_non_eval_keys) * 0.08))])

    # =========================================================================
    # 2. Build hz_sft_train_12k.jsonl & hz_sft_val_1k.jsonl
    #    SOP Ratio: 30% synthetic noise | 25% V1 hard relabel | 20% AOI align | 15% brushing/fuzzy | 10% clean identity
    # =========================================================================
    print("[3/6] Building SFT train (12,000) & val (1,000) sets...")

    def sample_sft_split(total_n: int, allowed_val: bool) -> list[dict]:
        q_synth = int(total_n * 0.30)
        q_hard = int(total_n * 0.25)
        q_aoi = int(total_n * 0.20)
        q_risk = int(total_n * 0.15)
        q_clean = total_n - (q_synth + q_hard + q_aoi + q_risk)

        def _ok(r: dict) -> bool:
            in_val = r["split_key"] in val_split_keys
            return in_val if allowed_val else (not in_val)

        out: list[dict] = []
        seen_ids: set[int] = set()

        # 30% Synthetic noise reverse-recovery (inject realistic noise onto clean addresses)
        clean_src = [r for r in train_pools["clean_standard"] if _ok(r)]
        for idx, r in enumerate(clean_src[:q_synth]):
            base_clean = mask_pii_structure_preserving(r["norm_address"])
            tmpl = SYNTHETIC_NOISE_TEMPLATES[idx % len(SYNTHETIC_NOISE_TEMPLATES)]
            noisy_input = tmpl.format(addr=base_clean)
            target = build_silver_target(r, road_to_town, aoi_variant_map, noisy_input)
            # Ensure pure_address recovers exact clean address
            target.pure_address = base_clean
            out.append(format_sft_record(noisy_input, target, {"source_type": "synthetic_recovery", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        # 25% V1 hard cases (shop_numeric + instruction + legacy_admin)
        hard_src = [
            r
            for r in (train_pools["shop_numeric"] + train_pools["instruction"] + train_pools["legacy_admin"])
            if _ok(r) and r["row_id"] not in seen_ids
        ]
        rng.shuffle(hard_src)
        for r in hard_src:
            if len(out) >= q_synth + q_hard:
                break
            if r["row_id"] in seen_ids:
                continue
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            out.append(format_sft_record(masked_in, target, {"source_type": "v1_hard_relabel", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        # 20% Same-place AOI alignment
        aoi_src = [r for r in train_pools["aoi_synonym"] if _ok(r) and r["row_id"] not in seen_ids]
        for r in aoi_src:
            if len(out) >= q_synth + q_hard + q_aoi:
                break
            if r["row_id"] in seen_ids:
                continue
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            out.append(format_sft_record(masked_in, target, {"source_type": "aoi_alignment", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        # 15% Brushing, fuzzy, admin_conflict & non_address_note rejection
        risk_src = [
            r
            for r in (
                train_pools["brushing"]
                + train_pools["fuzzy"]
                + train_pools["admin_conflict"]
                + train_pools["non_addr_note"]
            )
            if _ok(r) and r["row_id"] not in seen_ids
        ]
        # Ensure balanced representation of admin_conflict and synthetic non_address_note
        ac_src = [r for r in train_pools["admin_conflict"] if _ok(r) and r["row_id"] not in seen_ids]
        ac_quota = max(25, int(q_risk * 0.22))
        for r in ac_src[:ac_quota]:
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            out.append(format_sft_record(masked_in, target, {"source_type": "brushing_fuzzy_reject", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        # Add synthetic NON_ADDRESS_NOTE samples (anchored to clean non-eval split_keys so zero leakage)
        note_quota = max(20, int(q_risk * 0.12))
        note_anchors = [r for r in train_pools["clean_standard"] if _ok(r) and r["row_id"] not in seen_ids]
        for idx, r in enumerate(note_anchors[:note_quota]):
            note = SYNTHETIC_NON_ADDRESS_NOTES[idx % len(SYNTHETIC_NON_ADDRESS_NOTES)]
            prefix = f"浙江省杭州市{r['norm_district']}{r['norm_township']}" if (idx % 2 == 0) else ""
            noisy_note = f"{prefix}{note}"
            target = AddressNormOutput(
                admin_norm=AdminNorm(
                    province="浙江省" if prefix else "",
                    city="杭州市" if prefix else "",
                    district=r["norm_district"] if prefix else "",
                    township=r["norm_township"] if prefix else "",
                ),
                pure_address="",
                canonical_aoi="",
                detail_room="",
                extracted_station="",
                extracted_instruction=note,
                extracted_pii="",
                validity_label="NON_ADDRESS_NOTE",
            )
            out.append(format_sft_record(noisy_note, target, {"source_type": "brushing_fuzzy_reject", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        rng.shuffle(risk_src)
        for r in risk_src:
            if len(out) >= q_synth + q_hard + q_aoi + q_risk:
                break
            if r["row_id"] in seen_ids:
                continue
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            out.append(format_sft_record(masked_in, target, {"source_type": "brushing_fuzzy_reject", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        # 10% Clean identity preservation (anti-catastrophic-forgetting!)
        clean_id_src = [r for r in clean_src[q_synth:] if r["row_id"] not in seen_ids]
        for r in clean_id_src:
            if len(out) >= total_n:
                break
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            target.pure_address = masked_in
            out.append(format_sft_record(masked_in, target, {"source_type": "clean_identity", "split_key": r["split_key"]}))
            seen_ids.add(r["row_id"])

        rng.shuffle(out)
        return out

    sft_train = sample_sft_split(12000, allowed_val=False)
    sft_val = sample_sft_split(1000, allowed_val=True)

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASETS_DIR / "hz_sft_train_12k.jsonl", "w", encoding="utf-8") as f:
        for rec in sft_train:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(DATASETS_DIR / "hz_sft_val_1k.jsonl", "w", encoding="utf-8") as f:
        for rec in sft_val:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  SFT train={len(sft_train):,}, SFT val={len(sft_val):,}")

    # =========================================================================
    # 3. Build hz_dpo_pairs_5k.jsonl (5,000 preference pairs)
    # =========================================================================
    print("[4/6] Building 5,000 DPO preference pairs (Chosen vs V1 destructive / hallucinated Rejected)...")
    dpo_records: list[dict] = []
    dpo_candidates = [
        r
        for r in (
            train_pools["shop_numeric"]
            + train_pools["instruction"]
            + train_pools["brushing"]
            + train_pools["legacy_admin"]
        )
        if r["split_key"] not in val_split_keys
    ]
    rng.shuffle(dpo_candidates)
    seen_dpo: set[int] = set()

    for r in dpo_candidates:
        if len(dpo_records) >= 5000:
            break
        if r["row_id"] in seen_dpo:
            continue
        seen_dpo.add(r["row_id"])
        masked_in = mask_pii_structure_preserving(r["norm_address"])
        chosen_obj = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
        rejected_obj = chosen_obj.model_copy(deep=True)
        neg_type = ""

        v1_masked = mask_pii_structure_preserving(r["pure_address_v1"])
        if r["v1_possible_damage"] and v1_masked != chosen_obj.pure_address:
            rejected_obj.pure_address = v1_masked
            neg_type = "v1_real_destructive_delete"
        elif r["is_brushing_suspect"]:
            # V1 gave 1.0 confidence VALID_DELIVERABLE to brushing orders
            rejected_obj.validity_label = "VALID_DELIVERABLE"
            neg_type = "v1_missed_brushing"
        elif r["admin_upgrade_tag"] in ("DIRECT_RENAME", "CONDITIONAL_BY_CHILD"):
            # Rejected keeps outdated district/township
            rejected_obj.admin_norm.district = r["raw_district"]
            rejected_obj.admin_norm.township = r["raw_township"]
            neg_type = "legacy_admin_not_upgraded"
        elif r["has_instruction_candidate"]:
            # Rejected fails to strip instruction or reverses semantics
            rejected_obj.pure_address = masked_in
            rejected_obj.extracted_instruction = ""
            neg_type = "unstripped_instruction"
        else:
            # Synthesize shop/digit truncation error
            if len(chosen_obj.pure_address) > 10:
                rejected_obj.pure_address = chosen_obj.pure_address[:-3]
                neg_type = "truncated_entity_tail"
            else:
                continue

        if rejected_obj.model_dump() == chosen_obj.model_dump():
            continue

        dpo_records.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"请规范化以下运单地址：\n{masked_in}"},
                ],
                "chosen": [{"role": "assistant", "content": chosen_obj.model_dump_json(ensure_ascii=False)}],
                "rejected": [{"role": "assistant", "content": rejected_obj.model_dump_json(ensure_ascii=False)}],
                "meta": {"neg_type": neg_type, "split_key": r["split_key"]},
            }
        )

    with open(DATASETS_DIR / "hz_dpo_pairs_5k.jsonl", "w", encoding="utf-8") as f:
        for rec in dpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  DPO pairs={len(dpo_records):,}")

    # =========================================================================
    # 4. Build hz_grpo_prompts_2k.jsonl (2,000 RLVR prompts + verifiable_meta)
    # =========================================================================
    print("[5/6] Building 2,000 GRPO RLVR prompts with verifiable_meta...")
    grpo_records: list[dict] = []
    grpo_sources = [
        ("shop_numeric", 450),
        ("instruction", 400),
        ("brushing", 350),
        ("fuzzy", 220),
        ("legacy_admin", 200),
        ("admin_conflict", 180),
        ("aoi_synonym", 200),
    ]
    seen_grpo: set[int] = set()
    for pkey, quota in grpo_sources:
        taken = 0
        for r in train_pools[pkey]:
            if taken >= quota:
                break
            if r["split_key"] in val_split_keys or r["row_id"] in seen_grpo:
                continue
            seen_grpo.add(r["row_id"])
            masked_in = mask_pii_structure_preserving(r["norm_address"])
            target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
            core_digits = DIGITS_RE.findall(target.pure_address)
            grpo_records.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"请规范化以下运单地址：\n{masked_in}"},
                    ],
                    "verifiable_meta": {
                        "bucket": pkey,
                        "split_key": r["split_key"],
                        "expected_pure_address": target.pure_address,
                        "expected_admin": target.admin_norm.model_dump(),
                        "expected_validity_label": target.validity_label,
                        "expected_canonical_aoi": target.canonical_aoi,
                        "preserved_digits": core_digits,
                    },
                }
            )
            taken += 1

    rng.shuffle(grpo_records)
    with open(DATASETS_DIR / "hz_grpo_prompts_2k.jsonl", "w", encoding="utf-8") as f:
        for rec in grpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  GRPO prompts={len(grpo_records):,}")

    # =========================================================================
    # 5. Build hz_agent_traj_3k.jsonl (3,000 multi-turn DuckDB tool trajectories)
    # =========================================================================
    print("[6/6] Building 3,000 Tool-Agent multi-turn trajectories (1~2 tool steps)...")
    agent_records: list[dict] = []
    agent_pool = [
        r
        for r in (
            train_pools["aoi_synonym"]
            + train_pools["legacy_admin"]
            + train_pools["brushing"]
            + train_pools["shop_numeric"]
        )
        if r["split_key"] not in val_split_keys and r["road_no"]
    ]
    rng.shuffle(agent_pool)
    seen_agent: set[int] = set()

    for r in agent_pool:
        if len(agent_records) >= 3000:
            break
        if r["row_id"] in seen_agent:
            continue
        seen_agent.add(r["row_id"])
        masked_in = mask_pii_structure_preserving(r["norm_address"])
        target = build_silver_target(r, road_to_town, aoi_variant_map, masked_in)
        dist = r["norm_district"]
        rno = r["road_no"]

        # Choose most relevant read-only DuckDB tool
        if r["has_buxiang_town"] or not r["norm_township"]:
            tool_name = "resolve_township_by_road"
            tool_args = {"district": dist, "road_no": rno}
            resolved_t = road_to_town.get((dist, rno), "")
            tool_result = {"matched": bool(resolved_t), "township": resolved_t}
        else:
            tool_name = "verify_road_aoi"
            tool_args = {"district": dist, "road_no": rno, "aoi_query": r["aoi_candidate"]}
            top_aois = road_aois.get((dist, rno), [])[:3]
            tool_result = {
                "road_exists": bool(top_aois) or ((dist, rno) in road_to_town),
                "distinct_township_cnt": r["distinct_township_cnt"],
                "singleton_aoi_ratio": r["singleton_aoi_ratio"],
                "top_candidates": top_aois,
            }

        traj = {
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": f"请核验并规范化以下疑难运单地址：\n{masked_in}"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(tool_args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": tool_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                },
                {
                    "role": "assistant",
                    "content": target.model_dump_json(ensure_ascii=False),
                },
            ],
            "meta": {"tool_used": tool_name, "split_key": r["split_key"]},
        }
        agent_records.append(traj)

    with open(DATASETS_DIR / "hz_agent_traj_3k.jsonl", "w", encoding="utf-8") as f:
        for rec in agent_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done in {time.time() - t0:.1f}s! All 5 core datasets & eval lockfile generated.")
    print(f"  - hz_golden_eval_1200.jsonl : {len(golden_records):,} rows ({len(eval_split_keys):,} locked split_keys)")
    print(f"  - hz_sft_train_12k.jsonl    : {len(sft_train):,} rows")
    print(f"  - hz_sft_val_1k.jsonl       : {len(sft_val):,} rows")
    print(f"  - hz_dpo_pairs_5k.jsonl     : {len(dpo_records):,} pairs")
    print(f"  - hz_grpo_prompts_2k.jsonl  : {len(grpo_records):,} prompts")
    print(f"  - hz_agent_traj_3k.jsonl    : {len(agent_records):,} trajectories")


if __name__ == "__main__":
    main()
