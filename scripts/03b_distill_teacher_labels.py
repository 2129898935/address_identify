"""
Phase 2 - Script 03b: Teacher LLM Distillation & Label Refinement (OpenAI-Compatible API).

Reads API settings from .env in project root:
  TEACHER_API_BASE, TEACHER_API_KEY, TEACHER_MODEL, TEACHER_CONCURRENCY, TEACHER_TIMEOUT_SEC

Usage examples:
  # 1. Smoke test 10 samples from Golden Eval first:
  python scripts/03b_distill_teacher_labels.py --target golden --limit 10

  # 2. Refine full 1,200 Golden Eval set (resumable):
  python scripts/03b_distill_teacher_labels.py --target golden

  # 3. Refine hard cases in SFT train (v1_hard_relabel + aoi_alignment + brushing_fuzzy_reject):
  python scripts/03b_distill_teacher_labels.py --target sft_hard
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (
    DATASETS_DIR,
    EVAL_DIR,
    ROOT,
    AddressNormOutput,
    HangzhouAdminEngine,
)

TEACHER_SYSTEM_PROMPT = """你是杭州市运单地址规范化与风控标注专家。请将输入运单地址严格解析为如下 8 字段 JSON（不要输出任何额外解释或 markdown 代码块）：
{
  "admin_norm": {"province": "浙江省", "city": "杭州市", "district": "", "township": ""},
  "pure_address": "",
  "canonical_aoi": "",
  "detail_room": "",
  "extracted_station": "",
  "extracted_instruction": "",
  "extracted_pii": "",
  "validity_label": "VALID_DELIVERABLE"
}

必须严格遵守以下标注红线：
1. 【pure_address 完整前缀规范】当 validity_label 为 VALID_DELIVERABLE / FAKE_BRUSHING_SUSPECT / FUZZY_MISSING_DETAIL 时，pure_address 必须以规范化后的完整“浙江省杭州市{district}{township}”开头，后接完整道路门牌、小区/商铺名和楼栋室号（不要省略省市区镇，也不要省略商铺名和室号！）。例如输入“浙江省杭州市江干区下沙街道6号大街20号黑8台球送货上门谢谢”，pure_address 必须为“浙江省杭州市钱塘区下沙街道6号大街20号黑8台球”。当 validity_label 为 NON_ADDRESS_NOTE 时 pure_address 置空 ""。
2. 【商铺与数字保真】严禁删除商铺名（如“黑8台球”“犀牛百货”“包子店”“便利店”“超市”）、严禁篡改核心门牌数字（如 238号、116-122号、S206、1909信箱4分箱）。仅剥离无意义系统随机哈希串（如 b48457d3）、配送备注和个人隐私。
3. 【无损剥离】将配送备注（如“送货上门”“不要放驿站”“丰巢拒收请送上门”“扫码收货”“退回请保持全新”）放入 extracted_instruction；将驿站/快递柜放入 extracted_station；将手机号/分机号/收件人放入 extracted_pii；绝不允许语义反转（如把“丰巢拒收”改成“丰巢”）。
4. 【杭州 2026 区划升级】江干区+下沙/白杨->钱塘区，江干区+九堡/彭埠/笕桥/丁兰/四季青/凯旋/采荷/闸弄口->上城区；下城区->拱墅区；余杭区+临平/东湖/南苑/星桥/运河/乔司/崇贤/塘栖->临平区；萧山区+河庄/义蓬/新湾/临江/前进->钱塘区；新街镇->新街街道，九堡镇->九堡街道，乔司镇->乔司街道，塘栖街道->塘栖镇。
5. 【canonical_aoi 与 detail_room】canonical_aoi 只填小区/大厦/园区/商铺主体名（不含路名门牌，如“星火公寓”“银江宾馆”“黑8台球”）；detail_room 只填楼栋/单元/楼层/室号/信箱（如“1幢西侧负一楼”“1220”“8楼3单元1905室”，不含道路门牌号）。
6. 【validity_label 五选一】：
   - VALID_DELIVERABLE：正常可派送的真实地址
   - FUZZY_MISSING_DETAIL：仅到街道/镇级或明显缺失路号/小区/楼栋无法派送
   - FAKE_BRUSHING_SUSPECT：刷单/虚假地址（如楼层>65层、单元>40单元、栋>150栋、或参考信号标明群体刷单聚集）
   - NON_ADDRESS_NOTE：非地址文本（如“补面单”“收不了货勿发”“仅退款”）
   - ADMIN_CONFLICT：非杭州市区县（如鄞州区、路桥区、东阳市等）或严重行政区划冲突"""

JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?:转\d{3,6})?(?!\d)")
DIGITS_RE = re.compile(r"\d+")


def load_dotenv(env_path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    # Environment variables take precedence
    for k in ("TEACHER_API_BASE", "TEACHER_API_KEY", "TEACHER_MODEL", "TEACHER_CONCURRENCY", "TEACHER_TIMEOUT_SEC"):
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    return cfg


def call_openai_compatible(
    api_base: str,
    api_key: str,
    model: str,
    user_content: str,
    timeout_sec: int = 60,
    max_retries: int = 3,
) -> dict:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"].strip()
                content = JSON_FENCE_RE.sub("", content).strip()
                parsed = json.loads(content)
                # Strict Pydantic v2 validation
                validated = AddressNormOutput.model_validate(parsed)
                return validated.model_dump()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            # Fallback if endpoint doesn't support response_format=json_object
            if e.code == 400 and "response_format" in err_body and "response_format" in payload:
                payload.pop("response_format", None)
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                continue
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:300]}")
        except Exception as e:
            last_err = e

        backoff = 2 * (3 ** attempt)
        time.sleep(min(backoff, 18))

    raise RuntimeError(f"Failed after {max_retries} retries: {last_err}")


def check_guardrails(input_addr: str, teacher_out: dict, engine: HangzhouAdminEngine) -> tuple[bool, str]:
    """Programmatic guardrails: verify no hallucinated core house numbers."""
    # Remove phone numbers before comparing digits
    in_no_phone = PHONE_RE.sub("", input_addr)
    in_digits = set(DIGITS_RE.findall(in_no_phone))
    out_digits = set(DIGITS_RE.findall(teacher_out.get("pure_address", "")))
    # Any new multi-digit number in pure_address not present in input is suspicious hallucination
    invented = [d for d in out_digits if len(d) >= 2 and d not in in_digits]
    if invented:
        return False, f"invented_digits={invented}"

    # If valid deliverable, district (if present) should be valid Hangzhou district
    dist = teacher_out.get("admin_norm", {}).get("district", "")
    if teacher_out.get("validity_label") == "VALID_DELIVERABLE" and dist and dist not in engine.valid_townships:
        return False, f"invalid_hz_district={dist}"

    return True, "ok"


def distill_golden(cfg: dict[str, str], limit: int | None) -> None:
    src_path = EVAL_DIR / "hz_golden_eval_1200.jsonl"
    ckpt_path = EVAL_DIR / "hz_golden_eval_1200.teacher_ckpt.jsonl"
    out_path = EVAL_DIR / "hz_golden_eval_1200_teacher.jsonl"

    records = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        records = records[:limit]

    # Load existing checkpoint for resume
    done_map: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["eval_id"]] = r

    todo = [r for r in records if r["eval_id"] not in done_map]
    print(f"[Golden Eval] total={len(records)}, already_done={len(done_map)}, todo={len(todo)}")

    engine = HangzhouAdminEngine()
    api_base = cfg["TEACHER_API_BASE"]
    api_key = cfg["TEACHER_API_KEY"]
    model = cfg["TEACHER_MODEL"]
    workers = int(cfg.get("TEACHER_CONCURRENCY", "8"))
    timeout = int(cfg.get("TEACHER_TIMEOUT_SEC", "60"))

    def _process(rec: dict) -> tuple[str, dict | None, str]:
        hint = (
            f"输入地址：{rec['input_address']}\n"
            f"参考分层桶：{rec['bucket']}\n"
            f"参考初标风险标签：{rec['target']['validity_label']}"
        )
        try:
            teacher_target = call_openai_compatible(api_base, api_key, model, hint, timeout)
            ok, reason = check_guardrails(rec["input_address"], teacher_target, engine)
            if not ok:
                return rec["eval_id"], None, f"guardrail_reject:{reason}"
            new_rec = dict(rec)
            new_rec["silver_target"] = rec["target"]
            new_rec["target"] = teacher_target
            new_rec["teacher_model"] = model
            return rec["eval_id"], new_rec, "ok"
        except Exception as e:
            return rec["eval_id"], None, str(e)

    ok_cnt, fail_cnt = 0, 0
    t0 = time.time()
    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process, r) for r in todo]
            for idx, fut in enumerate(as_completed(futs), start=1):
                eid, new_rec, status = fut.result()
                if new_rec is not None:
                    done_map[eid] = new_rec
                    ckpt_f.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                    print(f"  [WARN] {eid}: {status}")
                if idx % 50 == 0 or idx == len(todo):
                    print(f"  Progress: {idx}/{len(todo)} | ok={ok_cnt} fail={fail_cnt} | elapsed={time.time()-t0:.1f}s")

    # Write ordered output file (falling back to silver if any single row failed)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            final_r = done_map.get(r["eval_id"], r)
            f.write(json.dumps(final_r, ensure_ascii=False) + "\n")

    print(f"[Done] Saved teacher-refined eval set to {out_path} ({len(done_map)}/{len(records)} teacher-refined).")


def distill_sft_file(cfg: dict[str, str], src_name: str, ckpt_name: str, out_name: str, limit: int | None) -> None:
    src_path = DATASETS_DIR / src_name
    ckpt_path = DATASETS_DIR / ckpt_name
    out_path = DATASETS_DIR / out_name

    records = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Only distill hard/ambiguous subsets; synthetic_recovery & clean_identity already have exact ground truth!
    hard_indices = [
        i
        for i, r in enumerate(records)
        if r.get("meta", {}).get("source_type") in ("v1_hard_relabel", "aoi_alignment", "brushing_fuzzy_reject")
    ]
    if limit:
        hard_indices = hard_indices[:limit]

    done_map: dict[int, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[obj["idx"]] = obj["record"]

    todo_indices = [i for i in hard_indices if i not in done_map]
    print(f"[{src_name}] target_hard={len(hard_indices)}, already_done={len(done_map)}, todo={len(todo_indices)}")

    engine = HangzhouAdminEngine()
    api_base = cfg["TEACHER_API_BASE"]
    api_key = cfg["TEACHER_API_KEY"]
    model = cfg["TEACHER_MODEL"]
    workers = int(cfg.get("TEACHER_CONCURRENCY", "12"))
    timeout = int(cfg.get("TEACHER_TIMEOUT_SEC", "60"))

    def _process(i: int) -> tuple[int, dict | None, str]:
        rec = records[i]
        user_msg = rec["messages"][1]["content"]
        addr = user_msg.split("\n", 1)[-1].strip()
        silver = json.loads(rec["messages"][-1]["content"])
        hint = f"输入地址：{addr}\n参考初标风险标签：{silver['validity_label']}"
        try:
            teacher_target = call_openai_compatible(api_base, api_key, model, hint, timeout)
            ok, reason = check_guardrails(addr, teacher_target, engine)
            if not ok:
                return i, None, f"guardrail_reject:{reason}"
            new_rec = json.loads(json.dumps(rec))
            new_rec["messages"][-1]["content"] = json.dumps(teacher_target, ensure_ascii=False)
            new_rec["meta"]["teacher_model"] = model
            return i, new_rec, "ok"
        except Exception as e:
            return i, None, str(e)

    ok_cnt, fail_cnt = 0, 0
    t0 = time.time()
    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process, i) for i in todo_indices]
            for step, fut in enumerate(as_completed(futs), start=1):
                idx, new_rec, status = fut.result()
                if new_rec is not None:
                    done_map[idx] = new_rec
                    ckpt_f.write(json.dumps({"idx": idx, "record": new_rec}, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                if step % 100 == 0 or step == len(todo_indices):
                    print(f"  Progress: {step}/{len(todo_indices)} | ok={ok_cnt} fail={fail_cnt} | elapsed={time.time()-t0:.1f}s")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(records):
            final_r = done_map.get(i, r)
            f.write(json.dumps(final_r, ensure_ascii=False) + "\n")

    print(f"[Done] Saved teacher-refined set to {out_path} ({len(done_map)} hard rows refined).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill teacher LLM labels with guardrails.")
    parser.add_argument("--target", choices=["golden", "sft_val", "sft_hard"], default="golden")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing (e.g. --limit 10)")
    args = parser.parse_args()

    cfg = load_dotenv(ROOT / ".env")
    if not cfg.get("TEACHER_API_KEY"):
        raise SystemExit(
            "ERROR: TEACHER_API_KEY is empty! Please open D:\\Python\\PythonProject\\2.address_identify\\.env "
            "and fill in TEACHER_API_BASE, TEACHER_API_KEY, and TEACHER_MODEL."
        )

    print(f"Using model={cfg['TEACHER_MODEL']} @ {cfg['TEACHER_API_BASE']} (concurrency={cfg.get('TEACHER_CONCURRENCY', 12)})")
    if args.target == "golden":
        distill_golden(cfg, args.limit)
    elif args.target == "sft_val":
        distill_sft_file(cfg, "hz_sft_val_1k.jsonl", "hz_sft_val_1k.teacher_ckpt.jsonl", "hz_sft_val_1k_teacher.jsonl", args.limit)
    elif args.target == "sft_hard":
        distill_sft_file(cfg, "hz_sft_train_12k.jsonl", "hz_sft_train_12k.teacher_ckpt.jsonl", "hz_sft_train_12k_teacher.jsonl", args.limit)


if __name__ == "__main__":
    main()
