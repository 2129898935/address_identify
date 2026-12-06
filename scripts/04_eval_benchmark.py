"""
Phase 4 - Script 04: Automated Quantitative Evaluation Benchmark Engine.

Evaluates either:
  - Baseline-0 (V1 production rule output embedded in golden eval) via `--baseline-v1`
  - Any model prediction jsonl (`pred_{model_name}_on_golden1200.jsonl`) via `--pred <path>`

Outputs JSON report to outputs/reports/eval_{name}.json and prints a clean Acceptance Gates summary.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

from common import EVAL_DIR, OUTPUTS_DIR, AddressNormOutput

DIGITS_RE = re.compile(r"\d+")
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?:转\d{3,6})?(?!\d)")
THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
LABELS_5 = [
    "VALID_DELIVERABLE",
    "FUZZY_MISSING_DETAIL",
    "FAKE_BRUSHING_SUSPECT",
    "NON_ADDRESS_NOTE",
    "ADMIN_CONFLICT",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digits_conserved(gold_pure: str, pred_pure: str) -> bool:
    if not gold_pure:
        return True
    g_digits = Counter(DIGITS_RE.findall(PHONE_RE.sub("", gold_pure)))
    p_digits = Counter(DIGITS_RE.findall(PHONE_RE.sub("", pred_pure)))
    return g_digits == p_digits


def evaluate(golden: list[dict], preds_by_id: dict[str, dict | str], run_name: str) -> dict:
    n = len(golden)
    schema_valid = 0
    exact_match = 0
    digit_ok = 0
    fuzz_sum = 0.0

    shop_total, shop_ok = 0, 0
    admin_total, admin_ok = 0, 0
    aoi_total, aoi_ok = 0, 0
    clean_total, clean_false_corr = 0, 0

    y_true: list[str] = []
    y_pred: list[str] = []

    for rec in golden:
        eid = rec["eval_id"]
        bucket = rec["bucket"]
        gold = rec["target"]
        raw_pred = preds_by_id.get(eid)

        pred_dict = None
        if isinstance(raw_pred, dict):
            try:
                pred_dict = AddressNormOutput.model_validate(raw_pred).model_dump()
                schema_valid += 1
            except Exception:
                pred_dict = raw_pred
        elif isinstance(raw_pred, str):
            cleaned = THINK_RE.sub("", raw_pred).strip()
            cleaned = FENCE_RE.sub("", cleaned).strip()
            try:
                pred_dict = AddressNormOutput.model_validate_json(cleaned).model_dump()
                schema_valid += 1
            except Exception:
                try:
                    parsed = json.loads(cleaned)
                    pred_dict = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    pred_dict = {}
        else:
            pred_dict = {}

        g_pure = (gold.get("pure_address") or "").strip()
        p_pure = (pred_dict.get("pure_address") or "").strip() if isinstance(pred_dict.get("pure_address"), str) else ""
        g_label = gold.get("validity_label", "VALID_DELIVERABLE")
        p_label = pred_dict.get("validity_label", "VALID_DELIVERABLE") if isinstance(pred_dict.get("validity_label"), str) else "VALID_DELIVERABLE"

        y_true.append(g_label)
        y_pred.append(p_label if p_label in LABELS_5 else "VALID_DELIVERABLE")

        if p_pure == g_pure:
            exact_match += 1
        if digits_conserved(g_pure, p_pure):
            digit_ok += 1
        fuzz_sum += fuzz.ratio(g_pure, p_pure)

        if bucket == "bucket_1_shop_numeric_entity":
            shop_total += 1
            if digits_conserved(g_pure, p_pure) and fuzz.ratio(g_pure, p_pure) >= 92.0:
                shop_ok += 1

        if bucket == "bucket_5_legacy_admin_buxiang":
            admin_total += 1
            ga = gold.get("admin_norm", {})
            pa = pred_dict.get("admin_norm") if isinstance(pred_dict.get("admin_norm"), dict) else {}
            if ga.get("district") == pa.get("district") and ga.get("township") == pa.get("township"):
                admin_ok += 1

        if bucket == "bucket_6_aoi_synonym" and gold.get("canonical_aoi"):
            aoi_total += 1
            p_aoi = pred_dict.get("canonical_aoi") if isinstance(pred_dict.get("canonical_aoi"), str) else ""
            if p_aoi.strip() == gold["canonical_aoi"].strip():
                aoi_ok += 1

        if bucket == "bucket_7_clean_standard" and g_label == "VALID_DELIVERABLE":
            clean_total += 1
            if p_pure != g_pure or p_label != g_label:
                clean_false_corr += 1

    macro_f1 = f1_score(y_true, y_pred, labels=LABELS_5, average="macro", zero_division=0)
    per_cls = precision_recall_fscore_support(y_true, y_pred, labels=LABELS_5, zero_division=0)
    cls_metrics = {}
    for i, lbl in enumerate(LABELS_5):
        cls_metrics[lbl] = {
            "precision": round(float(per_cls[0][i]), 4),
            "recall": round(float(per_cls[1][i]), 4),
            "f1": round(float(per_cls[2][i]), 4),
            "support": int(per_cls[3][i]),
        }

    report = {
        "run_name": run_name,
        "total_eval_samples": n,
        "acceptance_gates": {
            "json_schema_valid_rate": round(schema_valid / n, 4),
            "pure_address_exact_match": round(exact_match / n, 4),
            "pure_address_avg_fuzz": round(fuzz_sum / n, 2),
            "digit_conservation_rate": round(digit_ok / n, 4),
            "shop_numeric_preservation_rate": round(shop_ok / max(1, shop_total), 4),
            "brushing_precision": cls_metrics["FAKE_BRUSHING_SUSPECT"]["precision"],
            "brushing_recall": cls_metrics["FAKE_BRUSHING_SUSPECT"]["recall"],
            "brushing_f1": cls_metrics["FAKE_BRUSHING_SUSPECT"]["f1"],
            "fuzzy_reject_f1": cls_metrics["FUZZY_MISSING_DETAIL"]["f1"],
            "legacy_admin_exact_rate": round(admin_ok / max(1, admin_total), 4),
            "aoi_canonical_exact_rate": round(aoi_ok / max(1, aoi_total), 4),
            "clean_false_correction_rate_FCR": round(clean_false_corr / max(1, clean_total), 4),
            "validity_5cls_macro_f1": round(float(macro_f1), 4),
        },
        "per_class_validity_metrics": cls_metrics,
        "confusion_matrix_labels": LABELS_5,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS_5).tolist(),
    }
    return report


def build_v1_baseline_preds(golden: list[dict]) -> dict[str, dict]:
    """Reconstruct Baseline-0 (current production V1 rule output) into the 8-field schema."""
    preds: dict[str, dict] = {}
    for rec in golden:
        flags = rec.get("v1_flags", "")
        if "admin_conflict" in flags:
            lbl = "ADMIN_CONFLICT"
        elif "low_quality" in flags:
            lbl = "FUZZY_MISSING_DETAIL"
        else:
            lbl = "VALID_DELIVERABLE"
        preds[rec["eval_id"]] = {
            "admin_norm": {"province": "浙江省", "city": "杭州市", "district": "", "township": ""},
            "pure_address": rec.get("v1_pure_address", ""),
            "canonical_aoi": "",
            "detail_room": "",
            "extracted_station": "",
            "extracted_instruction": "",
            "extracted_pii": "",
            "validity_label": lbl,
        }
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate address normalization models on hz_golden_eval_1200.")
    parser.add_argument(
        "--golden",
        type=Path,
        default=EVAL_DIR / "hz_golden_eval_1200_teacher.jsonl",
        help="Path to golden eval jsonl",
    )
    parser.add_argument("--baseline-v1", action="store_true", help="Evaluate production V1 baseline")
    parser.add_argument("--pred", type=Path, default=None, help="Path to model prediction jsonl")
    parser.add_argument("--name", type=str, default=None, help="Run name for report")
    parser.add_argument("--stage", type=str, default="", help="Optional subfolder under outputs/reports (e.g. baseline, sft, dpo, grpo, failed)")
    args = parser.parse_args()

    golden_path = args.golden if args.golden.exists() else (EVAL_DIR / "hz_golden_eval_1200.jsonl")
    golden = load_jsonl(golden_path)

    if args.baseline_v1:
        run_name = args.name or "baseline_0_v1_rules"
        preds = build_v1_baseline_preds(golden)
    elif args.pred:
        run_name = args.name or args.pred.stem
        raw_preds = load_jsonl(args.pred)
        preds = {r["eval_id"]: r.get("prediction", r.get("output", {})) for r in raw_preds}
    else:
        raise SystemExit("Specify either --baseline-v1 or --pred <path>")

    report = evaluate(golden, preds, run_name)
    out_dir = (OUTPUTS_DIR / "reports" / args.stage) if args.stage else (OUTPUTS_DIR / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{run_name}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Evaluation Report: {run_name} ({golden_path.name}) ===")
    for k, v in report["acceptance_gates"].items():
        print(f"  {k:36s}: {v}")
    print(f"Saved full report -> {out_path}")


if __name__ == "__main__":
    main()
