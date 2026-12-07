"""
Phase 4 - Script 04b: Exp-4 Full-Funnel Pipeline (Stage 1 Rules + Stage 2 Gazetteer Guardrails + Stage 3 GRPO LLM).

Architecture (Zero-Leakage, Production-Realistic):
  - Stage 1 (Deterministic Pre-LLM & Unsupervised Group Anti-Brushing):
      1. Unsupervised group index built strictly from raw address aggregation in
         `data/interim/hz_stage1_tagged_388k.parquet` keyed by `(norm_district, road_no)`:
           - `group_cross_town_anomaly` (same district+road_no spans >= 4 townships)
           - `group_fake_aoi_cluster` (>30 singleton AOIs & ratio >= 0.65)
      2. Deterministic single-record physical bound violation (`unit > 40`, `floor > 65`, `bldg > 150`).
      3. Deterministic non-address note regex (`NON_ADDRESS_NOTE_RE`), applied when not brushing.
      4. Deterministic cross-city admin conflict detector (`杭州市` co-occurring with another city).
  - Stage 3 (LLM Backbone):
      - `Exp-3 Qwen3-4B GRPO` predictions on `hz_golden_eval_1200.jsonl`.
  - Stage 2 (Post-LLM Hangzhou 2026 Gazetteer & Consistency Guardrails):
      1. Validate `(district, township)` against `hz_admin_tree_2026.json` (`HangzhouAdminEngine`).
      2. Repair impossible `(district, township)` pairs where `township` uniquely maps to a valid district.
      3. Prevent LLM from mutating an already-valid, unambiguous 2026 Hangzhou district present in input
         (e.g., `临平区` -> `余杭区` or `钱塘区` -> `上城区` hallucination).
      4. Enforce Pydantic v2 `AddressNormOutput` schema validity.

Outputs:
  - `outputs/preds/full_funnel/pred_exp4_full_funnel_on_golden1200.jsonl`
  - Prints funnel routing & guardrail intervention breakdown.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from common import (
    EVAL_DIR,
    INTERIM_DIR,
    OUTPUTS_DIR,
    AddressNormOutput,
    HangzhouAdminEngine,
    extract_road_no,
    normalize_text_lossless,
)

# ---------------------------------------------------------------------------
# Stage 1 deterministic detectors (shared with scripts/01_audit_and_stage1.py)
# ---------------------------------------------------------------------------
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
THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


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


def build_unsupervised_group_brushing_index(parquet_path: Path) -> set[tuple[str, str]]:
    """
    Build lookup set of `(norm_district, road_no)` flagged by unsupervised group anti-brushing
    (cross-township >= 4 or fake singleton AOI cluster) from the 388k Stage 1 table.
    Strictly unsupervised: uses NO ground-truth or eval labels.
    """
    tbl = pq.read_table(
        parquet_path,
        columns=["norm_district", "road_no", "group_cross_town_anomaly", "group_fake_aoi_cluster"],
    )
    d = tbl.to_pydict()
    flagged: set[tuple[str, str]] = set()
    for i in range(tbl.num_rows):
        if d["group_cross_town_anomaly"][i] or d["group_fake_aoi_cluster"][i]:
            dist = d["norm_district"][i] or ""
            rno = d["road_no"][i] or ""
            if rno and "号" in rno:
                flagged.add((dist, rno))
    return flagged


def detect_input_district_township(
    norm_addr: str, engine: HangzhouAdminEngine
) -> tuple[str, str, str]:
    """Extract raw district/township from input address text and run HangzhouAdminEngine.upgrade_admin."""
    raw_dist = ""
    # Check legacy split districts and standard districts in text (prefer earliest match)
    all_dist_cands = list(engine.valid_townships.keys()) + list(engine.cond_district_map.keys()) + list(engine.direct_district_map.keys())
    best_pos = 10**9
    for cand in all_dist_cands:
        pos = norm_addr.find(cand)
        if 0 <= pos < best_pos:
            best_pos = pos
            raw_dist = cand

    raw_town = ""
    if raw_dist in engine.valid_townships:
        for t in engine.valid_townships[raw_dist]:
            if t in norm_addr:
                raw_town = t
                break
    else:
        for t in engine.township_to_districts:
            if t in norm_addr:
                raw_town = t
                break

    return engine.upgrade_admin(raw_dist, raw_town, norm_addr)


def parse_llm_pred(raw_pred: dict | str) -> dict:
    if isinstance(raw_pred, dict):
        return AddressNormOutput.model_validate(raw_pred).model_dump()
    cleaned = THINK_RE.sub("", str(raw_pred)).strip()
    cleaned = FENCE_RE.sub("", cleaned).strip()
    return AddressNormOutput.model_validate_json(cleaned).model_dump()


def apply_full_funnel(
    input_address: str,
    llm_pred: dict,
    engine: HangzhouAdminEngine,
    group_brushing_keys: set[tuple[str, str]],
    stats: Counter,
) -> dict:
    """
    Combine Stage 1 deterministic signals + Stage 3 GRPO LLM + Stage 2 gazetteer guardrails.
    Returns validated 8-field dict conforming to AddressNormOutput.
    """
    out = json.loads(json.dumps(llm_pred, ensure_ascii=False))
    norm_addr = normalize_text_lossless(input_address)
    in_dist, in_town, upgrade_tag = detect_input_district_township(norm_addr, engine)
    _, road_no = extract_road_no(norm_addr)

    # ------------------------------------------------------------------
    # Stage 1: Deterministic & Unsupervised Group Risk Detection
    # ------------------------------------------------------------------
    is_group_brush = bool(road_no and "号" in road_no and (in_dist, road_no) in group_brushing_keys)
    is_phys_brush = check_physical_bound_violation(norm_addr)
    is_s1_brush = is_group_brush or is_phys_brush
    is_non_addr_note = bool(NON_ADDRESS_NOTE_RE.search(norm_addr))

    # Cross-city conflict: both 杭州市 and another prefecture-level city appear in the prefix/address
    other_city_m = OTHER_CITY_RE.search(norm_addr[:24])
    is_cross_city_conflict = bool(other_city_m and "杭州市" in norm_addr[:28])

    # Precedence: Stage 1 Brushing > Stage 1 Non-Address Note > Cross-City Conflict > Stage 3 LLM
    if is_s1_brush:
        if out["validity_label"] != "FAKE_BRUSHING_SUSPECT":
            stats["s1_brushing_override"] += 1
        else:
            stats["s1_brushing_confirmed"] += 1
        out["validity_label"] = "FAKE_BRUSHING_SUSPECT"
    elif is_non_addr_note:
        if out["validity_label"] != "NON_ADDRESS_NOTE":
            stats["s1_non_addr_note_override"] += 1
        else:
            stats["s1_non_addr_note_confirmed"] += 1
        out["validity_label"] = "NON_ADDRESS_NOTE"
    elif is_cross_city_conflict:
        if out["validity_label"] != "ADMIN_CONFLICT":
            stats["s2_cross_city_override"] += 1
        else:
            stats["s2_cross_city_confirmed"] += 1
        out["validity_label"] = "ADMIN_CONFLICT"
        return AddressNormOutput.model_validate(out).model_dump()

    # ------------------------------------------------------------------
    # Stage 2: Post-LLM Hangzhou 2026 Gazetteer Consistency Guardrails
    # ------------------------------------------------------------------
    if out["validity_label"] != "ADMIN_CONFLICT":
        an = out.get("admin_norm") or {}
        p_dist = (an.get("district") or "").strip()
        p_town = (an.get("township") or "").strip()

        # Guardrail 2a: If LLM produced an invalid (district, township) pair, but township
        # uniquely belongs to a valid 2026 district in hz_admin_tree_2026.json, repair district.
        if p_town and (not engine.is_valid_pair(p_dist, p_town)):
            cands = engine.township_to_districts.get(p_town, [])
            if len(cands) == 1:
                fixed_dist = cands[0]
                if p_dist and p_dist != fixed_dist:
                    out["pure_address"] = out["pure_address"].replace(p_dist, fixed_dist, 1)
                an["district"] = fixed_dist
                p_dist = fixed_dist
                stats["s2_gazetteer_pair_repaired"] += 1

        # Guardrail 2b: Prevent LLM from mutating an unambiguous valid 2026 district from input
        # when no legacy upgrade was needed and no second Hangzhou district exists in input.
        if (
            in_dist in engine.valid_townships
            and upgrade_tag == ""
            and p_dist
            and p_dist != in_dist
            and p_dist not in norm_addr
        ):
            # Ensure input doesn't contain a different valid district or township belonging to p_dist
            other_dists_in_input = [d for d in engine.valid_townships if d in norm_addr]
            if len(other_dists_in_input) == 1 and other_dists_in_input[0] == in_dist:
                if (not p_town) or engine.is_valid_pair(in_dist, p_town):
                    out["pure_address"] = out["pure_address"].replace(p_dist, in_dist, 1)
                    an["district"] = in_dist
                    stats["s2_district_hallucination_reverted"] += 1

        # Guardrail 2c: If LLM still left a legacy district name (e.g. 江干区/下城区), upgrade via engine
        if p_dist and p_dist not in engine.valid_townships:
            up_d, up_t, up_tag = engine.upgrade_admin(p_dist, p_town, norm_addr)
            if up_d in engine.valid_townships and up_d != p_dist:
                out["pure_address"] = out["pure_address"].replace(p_dist, up_d, 1)
                an["district"] = up_d
                if up_t:
                    an["township"] = up_t
                stats["s2_legacy_admin_upgraded"] += 1

        out["admin_norm"] = an

    return AddressNormOutput.model_validate(out).model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp-4 Full-Funnel Pipeline on hz_golden_eval_1200.")
    parser.add_argument(
        "--golden",
        type=Path,
        default=EVAL_DIR / "hz_golden_eval_1200.jsonl",
        help="Path to golden eval jsonl",
    )
    parser.add_argument(
        "--grpo-pred",
        type=Path,
        default=OUTPUTS_DIR / "preds" / "grpo" / "pred_exp3_qwen3_4b_grpo_on_golden1200.jsonl",
        help="Path to Stage 3 GRPO prediction jsonl",
    )
    parser.add_argument(
        "--stage1-parquet",
        type=Path,
        default=INTERIM_DIR / "hz_stage1_tagged_388k.parquet",
        help="Path to Stage 1 tagged parquet (for unsupervised group anti-brushing index)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUTS_DIR / "preds" / "full_funnel" / "pred_exp4_full_funnel_on_golden1200.jsonl",
        help="Output prediction jsonl path",
    )
    args = parser.parse_args()

    engine = HangzhouAdminEngine()
    print(f"[1/3] Building unsupervised group anti-brushing index from {args.stage1_parquet.name}...")
    group_brushing_keys = build_unsupervised_group_brushing_index(args.stage1_parquet)
    print(f"      Indexed {len(group_brushing_keys):,} flagged (district, road_no) hotspots.")

    golden = [json.loads(l) for l in args.golden.read_text(encoding="utf-8").splitlines() if l.strip()]
    grpo_raw = [json.loads(l) for l in args.grpo_pred.read_text(encoding="utf-8").splitlines() if l.strip()]
    grpo_by_id = {r["eval_id"]: parse_llm_pred(r.get("prediction", r.get("output", {}))) for r in grpo_raw}

    print(f"[2/3] Running Exp-4 Full Funnel on {len(golden)} golden samples...")
    stats: Counter = Counter()
    out_rows: list[dict] = []
    for rec in golden:
        eid = rec["eval_id"]
        merged = apply_full_funnel(
            input_address=rec["input_address"],
            llm_pred=grpo_by_id[eid],
            engine=engine,
            group_brushing_keys=group_brushing_keys,
            stats=stats,
        )
        out_rows.append(
            {
                "eval_id": eid,
                "model": "exp4_full_funnel_s1_s2_grpo",
                "prediction": merged,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[3/3] Saved {len(out_rows)} predictions -> {args.out}")
    print("Funnel Intervention Breakdown:")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v}")


if __name__ == "__main__":
    main()
