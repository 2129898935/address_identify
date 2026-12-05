"""Verification script: checks row counts, Pydantic v2 schema validity, anti-leakage, and PII masking."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from common import (
    DATASETS_DIR,
    EVAL_DIR,
    GAZETTEER_DIR,
    INTERIM_DIR,
    AddressNormOutput,
)

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_unmasked_phones(text: str) -> list[str]:
    # Our deterministic masker maps all 11-digit mobile numbers to 139XXXXXXXX
    return [m.group(1) for m in PHONE_RE.finditer(text) if not m.group(1).startswith("139")]


def main() -> None:
    eval_keys = set((EVAL_DIR / "hz_eval_split_keys.txt").read_text(encoding="utf-8").splitlines())
    print(f"Locked eval split_keys: {len(eval_keys):,}")

    # 1. Golden Eval
    golden = load_jsonl(EVAL_DIR / "hz_golden_eval_1200.jsonl")
    assert len(golden) == 1200, f"Expected 1200 golden rows, got {len(golden)}"
    g_buckets = Counter(r["bucket"] for r in golden)
    g_labels = Counter(r["target"]["validity_label"] for r in golden)
    unmasked_cnt = 0
    for r in golden:
        AddressNormOutput.model_validate(r["target"])
        unmasked_cnt += len(check_unmasked_phones(r["input_address"]))
    print(f"[PASS] hz_golden_eval_1200.jsonl: {len(golden)} rows | unmasked_phones={unmasked_cnt}")
    print(f"       buckets={dict(g_buckets)}")
    print(f"       labels ={dict(g_labels)}")

    # 2. SFT Train & Val
    sft_train = load_jsonl(DATASETS_DIR / "hz_sft_train_12k.jsonl")
    sft_val = load_jsonl(DATASETS_DIR / "hz_sft_val_1k.jsonl")
    assert len(sft_train) == 12000
    assert len(sft_val) == 1000
    train_keys = {r["meta"]["split_key"] for r in sft_train}
    val_keys = {r["meta"]["split_key"] for r in sft_val}
    assert len(eval_keys & train_keys) == 0, "LEAKAGE: eval vs sft_train!"
    assert len(eval_keys & val_keys) == 0, "LEAKAGE: eval vs sft_val!"
    assert len(train_keys & val_keys) == 0, "LEAKAGE: sft_train vs sft_val!"
    for name, ds in [("hz_sft_train_12k.jsonl", sft_train), ("hz_sft_val_1k.jsonl", sft_val)]:
        um = 0
        src_cnt = Counter()
        for r in ds:
            AddressNormOutput.model_validate_json(r["messages"][-1]["content"])
            um += len(check_unmasked_phones(r["messages"][1]["content"]))
            src_cnt[r["meta"]["source_type"]] += 1
        print(f"[PASS] {name:26s}: {len(ds):,} rows | 0 leakage | unmasked_phones={um} | mix={dict(src_cnt)}")

    # 3. DPO Pairs
    dpo = load_jsonl(DATASETS_DIR / "hz_dpo_pairs_5k.jsonl")
    assert len(dpo) == 5000
    dpo_keys = {r["meta"]["split_key"] for r in dpo}
    assert len(eval_keys & dpo_keys) == 0, "LEAKAGE: eval vs dpo!"
    neg_cnt = Counter()
    um = 0
    for r in dpo:
        AddressNormOutput.model_validate_json(r["chosen"][0]["content"])
        AddressNormOutput.model_validate_json(r["rejected"][0]["content"])
        um += len(check_unmasked_phones(r["prompt"][1]["content"]))
        neg_cnt[r["meta"]["neg_type"]] += 1
    print(f"[PASS] hz_dpo_pairs_5k.jsonl     : {len(dpo):,} pairs | 0 leakage | unmasked_phones={um} | neg={dict(neg_cnt)}")

    # 4. GRPO Prompts
    grpo = load_jsonl(DATASETS_DIR / "hz_grpo_prompts_2k.jsonl")
    assert len(grpo) == 2000
    grpo_keys = {r["verifiable_meta"]["split_key"] for r in grpo}
    assert len(eval_keys & grpo_keys) == 0, "LEAKAGE: eval vs grpo!"
    um = sum(len(check_unmasked_phones(r["prompt"][1]["content"])) for r in grpo)
    gb = Counter(r["verifiable_meta"]["bucket"] for r in grpo)
    print(f"[PASS] hz_grpo_prompts_2k.jsonl  : {len(grpo):,} rows  | 0 leakage | unmasked_phones={um} | buckets={dict(gb)}")

    # 5. Agent Trajectories
    agent = load_jsonl(DATASETS_DIR / "hz_agent_traj_3k.jsonl")
    assert len(agent) == 3000
    agent_keys = {r["meta"]["split_key"] for r in agent}
    assert len(eval_keys & agent_keys) == 0, "LEAKAGE: eval vs agent!"
    um = 0
    tools = Counter()
    for r in agent:
        AddressNormOutput.model_validate_json(r["messages"][-1]["content"])
        um += len(check_unmasked_phones(r["messages"][1]["content"]))
        tools[r["meta"]["tool_used"]] += 1
    print(f"[PASS] hz_agent_traj_3k.jsonl    : {len(agent):,} trajs | 0 leakage | unmasked_phones={um} | tools={dict(tools)}")

    # File sizes summary
    print("\n=== Artifact File Sizes ===")
    for folder in [GAZETTEER_DIR, INTERIM_DIR, DATASETS_DIR, EVAL_DIR]:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                mb = p.stat().st_size / (1024 * 1024)
                print(f"  {p.relative_to(folder.parent.parent).as_posix():50s} {mb:7.2f} MB")

    # Print 2 sample records from golden eval
    print("\n=== Sample Golden Eval Records ===")
    for r in [golden[0], golden[400]]:
        print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
