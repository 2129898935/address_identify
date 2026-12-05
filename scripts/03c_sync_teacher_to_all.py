"""
Phase 2 - Script 03c: Sync Teacher-Refined Labels Across All Datasets (Golden, SFT, DPO, GRPO, Agent).

Promotes teacher-refined files to canonical dataset paths (preserving .silver.bak backups)
and propagates teacher labels by address match into DPO chosen, GRPO verifiable_meta, and Agent final outputs.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from common import DATASETS_DIR, EVAL_DIR

DIGITS_RE = re.compile(r"\d+")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def promote_if_exists(teacher_path: Path, canonical_path: Path) -> bool:
    if not teacher_path.exists():
        return False
    bak_path = canonical_path.with_suffix(".silver.bak.jsonl")
    if not bak_path.exists() and canonical_path.exists():
        shutil.copy2(canonical_path, bak_path)
    shutil.copy2(teacher_path, canonical_path)
    print(f"[Promoted] {teacher_path.name} -> {canonical_path.name}")
    return True


def main() -> None:
    # 1. Promote Golden Eval, SFT Val, SFT Train
    promote_if_exists(EVAL_DIR / "hz_golden_eval_1200_teacher.jsonl", EVAL_DIR / "hz_golden_eval_1200.jsonl")
    promote_if_exists(DATASETS_DIR / "hz_sft_val_1k_teacher.jsonl", DATASETS_DIR / "hz_sft_val_1k.jsonl")
    promote_if_exists(DATASETS_DIR / "hz_sft_train_12k_teacher.jsonl", DATASETS_DIR / "hz_sft_train_12k.jsonl")

    # 2. Build lookup map: masked_address -> teacher_target_dict from teacher-refined SFT train
    teacher_map: dict[str, dict] = {}
    sft_train = load_jsonl(DATASETS_DIR / "hz_sft_train_12k.jsonl")
    for r in sft_train:
        if r.get("meta", {}).get("teacher_model"):
            addr = r["messages"][1]["content"].split("\n", 1)[-1].strip()
            teacher_map[addr] = json.loads(r["messages"][-1]["content"])

    print(f"[Sync] Indexed {len(teacher_map):,} teacher-refined training targets for downstream sync.")

    # 3. Sync into DPO pairs (upgrade chosen if matched & still differs from rejected)
    dpo_path = DATASETS_DIR / "hz_dpo_pairs_5k.jsonl"
    dpo = load_jsonl(dpo_path)
    dpo_upgraded = 0
    for r in dpo:
        addr = r["prompt"][1]["content"].split("\n", 1)[-1].strip()
        if addr in teacher_map:
            new_chosen_str = json.dumps(teacher_map[addr], ensure_ascii=False)
            if new_chosen_str != r["rejected"][0]["content"]:
                r["chosen"][0]["content"] = new_chosen_str
                r["meta"]["teacher_synced"] = True
                dpo_upgraded += 1
    write_jsonl(dpo_path, dpo)
    print(f"  DPO pairs upgraded with teacher chosen   : {dpo_upgraded:,}/{len(dpo):,}")

    # 4. Sync into GRPO prompts (upgrade verifiable_meta)
    grpo_path = DATASETS_DIR / "hz_grpo_prompts_2k.jsonl"
    grpo = load_jsonl(grpo_path)
    grpo_upgraded = 0
    for r in grpo:
        addr = r["prompt"][1]["content"].split("\n", 1)[-1].strip()
        if addr in teacher_map:
            t = teacher_map[addr]
            r["verifiable_meta"]["expected_pure_address"] = t["pure_address"]
            r["verifiable_meta"]["expected_admin"] = t["admin_norm"]
            r["verifiable_meta"]["expected_validity_label"] = t["validity_label"]
            r["verifiable_meta"]["expected_canonical_aoi"] = t["canonical_aoi"]
            r["verifiable_meta"]["preserved_digits"] = DIGITS_RE.findall(t["pure_address"])
            r["verifiable_meta"]["teacher_synced"] = True
            grpo_upgraded += 1
    write_jsonl(grpo_path, grpo)
    print(f"  GRPO prompts upgraded with teacher meta  : {grpo_upgraded:,}/{len(grpo):,}")

    # 5. Sync into Agent trajectories (upgrade final assistant response)
    agent_path = DATASETS_DIR / "hz_agent_traj_3k.jsonl"
    agent = load_jsonl(agent_path)
    agent_upgraded = 0
    for r in agent:
        addr = r["messages"][1]["content"].split("\n", 1)[-1].strip()
        if addr in teacher_map:
            r["messages"][-1]["content"] = json.dumps(teacher_map[addr], ensure_ascii=False)
            r["meta"]["teacher_synced"] = True
            agent_upgraded += 1
    write_jsonl(agent_path, agent)
    print(f"  Agent trajs upgraded with teacher output : {agent_upgraded:,}/{len(agent):,}")


if __name__ == "__main__":
    main()
