"""
Phase 5 - Script 07: Minimal Local Offline Live-Testing Web App (GGUF + Exp-4 Full Funnel).

Launch locally:
  .venv/Scripts/python.exe -m streamlit run scripts/07_local_demo_app.py

Requires:
  - outputs/models/qwen3_4b_grpo_q4_k_m.gguf (exported from notebooks/colab_06_export_gguf.ipynb)
  - llama-cpp-python (installed in .venv)
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st

from common import (
    INTERIM_DIR,
    OUTPUTS_DIR,
    AddressNormOutput,
    HangzhouAdminEngine,
    mask_pii_structure_preserving,
    normalize_text_lossless,
)

st.set_page_config(
    page_title="杭州运单地址实时校勘测试",
    page_icon=":material/edit_location_alt:",
    layout="centered",
)

SYSTEM_PROMPT = (
    "你是杭州市运单地址规范化专家。请将输入地址解析为严格合法的8字段JSON："
    "admin_norm(province/city/district/township)、pure_address、canonical_aoi、detail_room、"
    "extracted_station、extracted_instruction、extracted_pii、validity_label。"
    "规则：1.严禁删除商铺名或篡改门牌数字；2.无损剥离配送备注、驿站尾缀与脱敏手机号/收件人；"
    "3.升级杭州旧行政区划；4.validity_label仅限VALID_DELIVERABLE/FUZZY_MISSING_DETAIL/"
    "FAKE_BRUSHING_SUSPECT/NON_ADDRESS_NOTE/ADMIN_CONFLICT五选一。仅输出JSON。"
)

THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

LABEL_META: dict[str, tuple[str, str, str]] = {
    "VALID_DELIVERABLE": ("正常可派送", "green", ":material/check_circle:"),
    "FUZZY_MISSING_DETAIL": ("模糊缺项", "orange", ":material/help_outline:"),
    "FAKE_BRUSHING_SUSPECT": ("疑似刷单", "red", ":material/gpp_bad:"),
    "NON_ADDRESS_NOTE": ("非地址备注", "violet", ":material/speaker_notes_off:"),
    "ADMIN_CONFLICT": ("区划冲突", "blue", ":material/wrong_location:"),
}

PRESET_EXAMPLES: dict[str, list[str]] = {
    "商铺数字保护": [
        "浙江省杭州市萧山区瓜沥镇坎红路13781380号光明水果店旁沙县小吃送货上门不要放驿站",
        "浙江省杭州市上城区南星街道凤山路79号院小店",
        "浙江省杭州市萧山区临浦镇临东路10香烟店",
        "浙江省杭州市萧山区新街街道新农都叶盛科创园3区3317MLEEJIA",
        "浙江省杭州市临安区锦南街道福兴路2号御城涵园3A501",
    ],
    "复杂派送备注": [
        "浙江省杭州市西湖区蒋村街道五常港路万科庐1期19-2-603麻烦送货上门放丰巢拒收电话13812345678",
        "浙江省杭州市上城区三村佳苑2号楼2单元2栋601放驿站投诉送上门",
        "浙江省杭州市上城区湖滨街道铂思湾酒店放前台",
        "浙江省杭州市西湖区转塘街道良户家苑12幢两单元401送门口谢谢",
        "浙江省杭州市临安区玲珑街道潭村15号3楼麻烦放里面电梯口",
    ],
    "跨镇街刷单": [
        "浙江省杭州市拱墅区上塘街道湖州东路400号怡华便利店",
        "浙江省杭州市拱墅区上塘街道湖州东路400号美美理发店后门",
        "浙江省杭州市萧山区宁围街道振宁路13号4号楼4楼3A10室",
        "浙江省杭州市拱墅区祥符街道华电弄99号至8号顺利便利店",
        "浙江省杭州市拱墅区潮鸣街道大树路888号地缘小区9座A区4栋209室",
    ],
    "物理极值刷单": [
        "浙江省杭州市拱墅区潮鸣街道大树路1088号11栋91单元5241室",
        "浙江省杭州市临平区南苑街道西安社区西区820号小吃街店铺208栋284室",
        "浙江省杭州市临平区乔司街道艺尚小镇西区570号芳芳府A01座小吃街店铺413栋137号",
        "浙江省杭州市临平区南苑街道西安社区西区820号小吃街店铺399栋481室",
        "浙江省杭州市临平区南苑街道西安社区西区882号楼村中路十号院还湖小区82楼34单元A7295",
    ],
    "老旧区划升级": [
        "浙江省杭州市余杭区临平街道五州路43号酷朵工厂店一楼",
        "浙江省杭州市余杭区临平街道临平丝绸城A183",
        "浙江省杭州市余杭区南苑街道河南埭路82-85号毛毛水果东湖立交桥店",
        "浙江省杭州市余杭区临平运河街道五洲路42-1号轻云城1011号10楼1011",
        "浙江省杭州市江干区南肖埠庆和苑6幢2-502室",
    ],
    "跨市行政冲突": [
        "浙江省宁波市鄞州区杭州市临平区南苑街道西安社区西区597号中宇小区4860间",
        "浙江省台州市椒江区杭州市临平区南苑街道西安社区西区586号咕噜府6018座振免店铺26栋703室",
        "浙江省台州市黄岩区杭州市临平区南苑街道西安社区西区583号中宇小区28260",
        "浙江省嘉兴市秀洲区杭州市临平区南苑街道西安社区西区512号中宇小区5398间",
        "浙江省台州市路桥区杭州市临平区南苑街道西安社区西区581号中宇小区7312间",
    ],
}


def _load_funnel_module():
    """Dynamically import Stage 1/2 full-funnel helpers from scripts/04b_eval_exp4_full_funnel.py."""
    mod_path = Path(__file__).resolve().parent / "04b_eval_exp4_full_funnel.py"
    spec = importlib.util.spec_from_file_location("exp4_funnel", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_gguf_paths() -> tuple[Path | None, Path | None]:
    """Return (base_or_merged_gguf, optional_lora_gguf)."""
    models_dir = OUTPUTS_DIR / "models"
    merged = models_dir / "qwen3_4b_grpo_q4_k_m.gguf"
    if merged.exists():
        return merged, None

    base_gguf = models_dir / "qwen3_4b_base_gguf" / "Qwen3-4B-Q4_K_M.gguf"
    lora_gguf = models_dir / "grpo_final_lora.gguf"
    if base_gguf.exists() and lora_gguf.exists():
        return base_gguf, lora_gguf

    if models_dir.exists():
        cands = [p for p in sorted(models_dir.rglob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True) if "lora" not in p.name.lower()]
        if cands:
            return cands[0], (lora_gguf if lora_gguf.exists() else None)
    return None, None


@st.cache_resource(show_spinner="正在初始化杭州 2026 区划库与群体反刷单索引...")
def load_stage12_resources():
    funnel_mod = _load_funnel_module()
    engine = HangzhouAdminEngine()
    parquet_path = INTERIM_DIR / "hz_stage1_tagged_388k.parquet"
    brushing_keys = (
        funnel_mod.build_unsupervised_group_brushing_index(parquet_path)
        if parquet_path.exists()
        else set()
    )
    return funnel_mod, engine, brushing_keys


@st.cache_resource(show_spinner="首次加载本地 Qwen3-4B + GRPO LoRA (GGUF) 模型中，约需 2~3 秒...")
def load_local_gguf(model_path_str: str, lora_path_str: str | None = None):
    from llama_cpp import Llama

    n_threads = max(4, min(12, (os.cpu_count() or 8) // 2 + 2))
    kwargs: dict[str, Any] = {
        "model_path": model_path_str,
        "n_ctx": 1024,
        "n_threads": n_threads,
        "verbose": False,
    }
    if lora_path_str:
        kwargs["lora_path"] = lora_path_str
        kwargs["lora_scale"] = 1.0
    return Llama(**kwargs)


def infer_gguf(llm, addr: str) -> tuple[dict[str, Any], str]:
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n请规范化以下运单地址：\n{addr}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    resp = llm(
        prompt,
        max_tokens=256,
        temperature=0.0,
        top_p=1.0,
        stop=["<|im_end|>", "<|endoftext|>"],
    )
    raw_text = (resp["choices"][0]["text"] or "").strip()
    cleaned = FENCE_RE.sub("", THINK_RE.sub("", raw_text).strip()).strip()
    try:
        parsed = AddressNormOutput.model_validate_json(cleaned).model_dump()
    except Exception:
        try:
            start = cleaned.find("{")
            obj, _ = json.JSONDecoder().raw_decode(cleaned[start:] if start >= 0 else cleaned)
            parsed = AddressNormOutput.model_validate(obj).model_dump()
        except Exception:
            parsed = AddressNormOutput(pure_address=addr).model_dump()
    return parsed, raw_text


def infer_remote_api(base_url: str, addr: str) -> tuple[dict[str, Any], str]:
    endpoint = base_url.rstrip("/") + "/normalize"
    payload = json.dumps({"address": addr}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_pred = data.get("prediction", {})
    parsed = AddressNormOutput.model_validate(raw_pred).model_dump()
    return parsed, str(data.get("raw_text", ""))


# ---------------------------------------------------------------------------
# UI Layout (Minimal Centered Dispatch Tester)
# ---------------------------------------------------------------------------
funnel_mod, engine, brushing_keys = load_stage12_resources()
gguf_path, lora_gguf_path = find_gguf_paths()

if "remote_api_url" not in st.session_state:
    st.session_state.remote_api_url = ""

remote_url = (st.session_state.remote_api_url or "").strip().rstrip("/")
backend_ready = bool(remote_url) or (gguf_path is not None)

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("杭州运单地址实时校勘测试", icon=":material/edit_location_alt:", anchor=False)
    if remote_url:
        st.badge("Colab T4 接口模式", icon=":material/cloud_done:", color="green")
    elif gguf_path and lora_gguf_path:
        st.badge("本地离线模式 (Qwen3-4B + GRPO LoRA)", icon=":material/memory:", color="green")
    elif gguf_path:
        st.badge("本地离线模式 (GGUF)", icon=":material/memory:", color="green")
    else:
        st.badge("规则预览模式", icon=":material/link:", color="orange")

st.caption("输入任意杭州运单地址，实时调用 Qwen3-4B GRPO 模型与 Exp-4 规则护栏输出标准 8 字段结果。")

# Connection bar (Colab API URL — zero download!)
with st.container(border=True):
    url_col, chk_col = st.columns([4, 1.3], vertical_alignment="bottom")
    with url_col:
        st.text_input(
            "Colab T4 推理接口 URL（运行 notebooks/colab_07_serve_api.ipynb 后粘贴）",
            key="remote_api_url",
            placeholder="https://xxxx.trycloudflare.com（留空则自动尝试本地 GGUF）",
        )
    with chk_col:
        if st.button("测试连通性", icon=":material/wifi_tethering:", width="stretch", disabled=not bool(st.session_state.remote_api_url.strip())):
            try:
                u = st.session_state.remote_api_url.strip().rstrip("/") + "/health"
                with urllib.request.urlopen(u, timeout=10) as r:
                    info = json.loads(r.read().decode("utf-8"))
                st.success(f"已连接：{info.get('gpu', 'GPU')} ({info.get('model', 'GRPO')})", icon=":material/check_circle:")
            except Exception as exc:
                st.error(f"连接失败：{exc}", icon=":material/error:")

# Session state for preset dropdowns & freely editable input box
preset_cats = list(PRESET_EXAMPLES.keys())
if "preset_cat" not in st.session_state:
    st.session_state.preset_cat = preset_cats[0]
if "preset_addr" not in st.session_state:
    st.session_state.preset_addr = PRESET_EXAMPLES[st.session_state.preset_cat][0]
if "demo_input_addr" not in st.session_state:
    st.session_state.demo_input_addr = st.session_state.preset_addr


def _on_cat_change() -> None:
    first_addr = PRESET_EXAMPLES[st.session_state.preset_cat][0]
    st.session_state.preset_addr = first_addr
    st.session_state.demo_input_addr = first_addr


def _on_addr_change() -> None:
    st.session_state.demo_input_addr = st.session_state.preset_addr


# Preset single-select dropdowns + editable address box (same card layout)
with st.container(border=True):
    sel_c1, sel_c2 = st.columns([1.4, 3.6], gap="small")
    with sel_c1:
        st.selectbox(
            "典型场景（6 类）",
            options=preset_cats,
            key="preset_cat",
            on_change=_on_cat_change,
        )
    with sel_c2:
        cat_addrs = PRESET_EXAMPLES[st.session_state.preset_cat]
        if st.session_state.preset_addr not in cat_addrs:
            st.session_state.preset_addr = cat_addrs[0]
        st.selectbox(
            f"选择典型地址（{len(cat_addrs)} 条 · 单选填入下方可自由编辑）",
            options=cat_addrs,
            format_func=lambda s: f"[{cat_addrs.index(s) + 1}/{len(cat_addrs)}] {s}",
            key="preset_addr",
            on_change=_on_addr_change,
        )

    addr_input = st.text_area(
        "输入待规范化运单地址（可自由编辑）",
        key="demo_input_addr",
        height=92,
        placeholder="例如：浙江省杭州市西湖区文三路100号3幢201送货上门不要放驿站...",
    )

    ctrl_l, ctrl_m, ctrl_r = st.columns([2.2, 2.2, 1.6], vertical_alignment="center")
    with ctrl_l:
        use_funnel = st.toggle("启用 Exp-4 全链路护栏", value=True, key="use_funnel")
    with ctrl_m:
        auto_mask = st.toggle("自动脱敏手机号/姓名", value=True, key="auto_mask")
    with ctrl_r:
        run_clicked = st.button("开始规范化", icon=":material/play_arrow:", type="primary", width="stretch")

if run_clicked:
    raw_in = (addr_input or "").strip()
    if not raw_in:
        st.info("请先在上方输入框填写一条运单地址。", title="输入为空")
    else:
        proc_in = mask_pii_structure_preserving(raw_in) if auto_mask else raw_in
        stats: Counter = Counter()

        t_llm = 0.0
        backend_label = "未加载（规则预览模式）"
        active_url = (st.session_state.remote_api_url or "").strip().rstrip("/")
        if active_url:
            t0 = time.perf_counter()
            try:
                with st.spinner("正在调用 Colab T4 GRPO 模型推理..."):
                    llm_out, _ = infer_remote_api(active_url, proc_in)
                t_llm = time.perf_counter() - t0
                backend_label = f"Colab T4 远程推理：{t_llm:.2f} s"
            except Exception as exc:
                st.error(f"调用 Colab 接口失败：{exc}", title="远程推理请求失败", icon=":material/error:")
                st.stop()
        elif gguf_path:
            llm = load_local_gguf(str(gguf_path), str(lora_gguf_path) if lora_gguf_path else None)
            t0 = time.perf_counter()
            with st.spinner("本地 CPU 推理中（i7-12700 多线程，通常 8-10 秒）..."):
                llm_out, _ = infer_gguf(llm, proc_in)
            t_llm = time.perf_counter() - t0
            backend_label = f"本地离线推理：{t_llm:.2f} s"
        else:
            norm_a = normalize_text_lossless(proc_in)
            d_n, t_n, _ = funnel_mod.detect_input_district_township(norm_a, engine)
            llm_out = AddressNormOutput(
                admin_norm={"province": "浙江省", "city": "杭州市", "district": d_n, "township": t_n},
                pure_address=norm_a,
                validity_label="VALID_DELIVERABLE",
            ).model_dump()

        t1 = time.perf_counter()
        if use_funnel:
            final_out = funnel_mod.apply_full_funnel(
                input_address=proc_in,
                llm_pred=llm_out,
                engine=engine,
                group_brushing_keys=brushing_keys,
                stats=stats,
            )
        else:
            final_out = llm_out
        t_cpu_ms = (time.perf_counter() - t1) * 1000.0

        # Output Card
        with st.container(border=True):
            v_lbl = final_out.get("validity_label", "VALID_DELIVERABLE")
            cn_lbl, color_lbl, icon_lbl = LABEL_META.get(v_lbl, (v_lbl, "gray", ":material/label:"))

            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("规范化输出结果", anchor=False)
                st.badge(f"{cn_lbl} ({v_lbl})", icon=icon_lbl, color=color_lbl)
                mode_tag = "Exp-4 全链路" if use_funnel else "纯 GRPO 模型"
                st.badge(mode_tag, color="blue")

            st.caption("规范纯地址 (`pure_address` · 右上角可一键复制)")
            st.code(final_out.get("pure_address") or "(空)", language=None)

            an = final_out.get("admin_norm") or {}
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.markdown(
                    f"**2026 标准行政区划**  \n"
                    f"`{an.get('province') or '—'}` / `{an.get('city') or '—'}` / "
                    f"`{an.get('district') or '—'}` / `{an.get('township') or '—'}`"
                )
                st.markdown(
                    f"**标准 AOI / 房号明细**  \n"
                    f"AOI：`{final_out.get('canonical_aoi') or '—'}` ｜ 房号：`{final_out.get('detail_room') or '—'}`"
                )
            with c2:
                st.markdown(
                    f"**无损剥离字段**  \n"
                    f"- 驿站：`{final_out.get('extracted_station') or '—'}`\n"
                    f"- 派送备注：`{final_out.get('extracted_instruction') or '—'}`\n"
                    f"- 脱敏 PII：`{final_out.get('extracted_pii') or '—'}`"
                )

            if stats:
                hit_map = {
                    "s1_brushing_override": "Stage 1 拦截疑似刷单（群体热点/物理极值）",
                    "s1_brushing_confirmed": "Stage 1 与 GRPO 双重确认疑似刷单",
                    "s1_non_addr_note_override": "Stage 1 拦截非地址备注/退货仓",
                    "s1_non_addr_note_confirmed": "Stage 1 与 GRPO 双重确认非地址备注",
                    "s2_cross_city_override": "Stage 2 拦截跨市行政冲突",
                    "s2_cross_city_confirmed": "Stage 2 与 GRPO 双重确认跨市冲突",
                    "s2_gazetteer_pair_repaired": "Stage 2 杭州 2026 区划树自动纠偏",
                    "s2_district_hallucination_reverted": "Stage 2 撤销区划幻觉改写",
                    "s2_legacy_admin_upgraded": "Stage 2 老旧行政区划自动升级",
                }
                fired = [hit_map.get(k, k) for k in stats]
                st.info(" ｜ ".join(fired), title="Exp-4 规则护栏触发记录", icon=":material/shield:")

            st.caption(f"{backend_label}  ｜  Stage 1/2 CPU 护栏：{t_cpu_ms:.2f} ms")

            with st.expander("查看完整 8 字段 JSON 输出", icon=":material/data_object:"):
                st.json(final_out)
