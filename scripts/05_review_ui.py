"""
Phase 5 - Script 05: Hangzhou Waybill Address Normalization — 5-Stage Evaluation & Human Review UI.

Launch locally:
  .venv/Scripts/python.exe -m streamlit run scripts/05_review_ui.py

Features:
  1. 5-Stage Scoreboard & 388k CPU Funnel Throughput Overview (ECharts + KPI cards)
  2. 5-Model Side-by-Side Badcase Inspection & Human Verification Queue (with JSONL export)
  3. Per-Class Metrics & 5x5 Confusion Matrix Explorer
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from common import EVAL_DIR, OUTPUTS_DIR

st.set_page_config(
    page_title="杭州运单地址规范化 · 五阶段评测与人工抽检台",
    page_icon=":material/fact_check:",
    layout="wide",
)

THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

MODEL_SPECS: list[tuple[str, str, Path | None, Path]] = [
    (
        "baseline_0",
        "Baseline-0 (V1规则)",
        None,
        OUTPUTS_DIR / "reports" / "baseline" / "eval_baseline_0_v1_rules.json",
    ),
    (
        "sft",
        "Exp-1 (SFT)",
        OUTPUTS_DIR / "preds" / "sft" / "pred_exp1_qwen3_4b_sft_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "sft" / "eval_exp1_qwen3_4b_sft.json",
    ),
    (
        "dpo_v2",
        "Exp-2b (DPO-v2)",
        OUTPUTS_DIR / "preds" / "dpo" / "pred_exp2_qwen3_4b_dpo_v2_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "dpo" / "eval_exp2_qwen3_4b_dpo_v2.json",
    ),
    (
        "grpo",
        "Exp-3 (GRPO)",
        OUTPUTS_DIR / "preds" / "grpo" / "pred_exp3_qwen3_4b_grpo_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "grpo" / "eval_exp3_qwen3_4b_grpo.json",
    ),
    (
        "exp4",
        "Exp-4 (全链路漏斗)",
        OUTPUTS_DIR / "preds" / "full_funnel" / "pred_exp4_full_funnel_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "full_funnel" / "eval_exp4_full_funnel.json",
    ),
]

BUCKET_LABELS: dict[str, str] = {
    "bucket_1_shop_numeric_entity": "桶1 · 商铺/数字实体保护",
    "bucket_2_complex_instruction": "桶2 · 复杂派送指令/脱敏PII",
    "bucket_3_brushing_fake": "桶3 · 刷单/虚假/非地址备注",
    "bucket_4_fuzzy_incomplete": "桶4 · 模糊缺项地址",
    "bucket_5_legacy_admin_buxiang": "桶5 · 老旧区划/不详/冲突",
    "bucket_6_aoi_synonym": "桶6 · AOI 同义归一化",
    "bucket_7_clean_standard": "桶7 · 干净标准地址 (FCR)",
}

LABEL_BADGE_COLOR: dict[str, str] = {
    "VALID_DELIVERABLE": "green",
    "FUZZY_MISSING_DETAIL": "orange",
    "FAKE_BRUSHING_SUSPECT": "red",
    "NON_ADDRESS_NOTE": "violet",
    "ADMIN_CONFLICT": "blue",
}


def _parse_pred_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        cleaned = FENCE_RE.sub("", THINK_RE.sub("", raw).strip()).strip()
        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


@st.cache_data(show_spinner="正在加载黄金评测集与五阶段预测结果...")
def load_all_data() -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Any] | None]:
    golden_path = EVAL_DIR / "hz_golden_eval_1200.jsonl"
    golden = [json.loads(l) for l in golden_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    preds: dict[str, dict[str, dict[str, Any]]] = {}
    reports: dict[str, dict[str, Any]] = {}

    # Reconstruct Baseline-0 (V1 rules) directly from golden eval metadata
    v1_map: dict[str, dict[str, Any]] = {}
    for rec in golden:
        flags = rec.get("v1_flags", "")
        if "admin_conflict" in flags:
            lbl = "ADMIN_CONFLICT"
        elif "low_quality" in flags:
            lbl = "FUZZY_MISSING_DETAIL"
        else:
            lbl = "VALID_DELIVERABLE"
        v1_map[rec["eval_id"]] = {
            "admin_norm": {"province": "浙江省", "city": "杭州市", "district": "", "township": ""},
            "pure_address": rec.get("v1_pure_address", ""),
            "canonical_aoi": "",
            "detail_room": "",
            "extracted_station": "",
            "extracted_instruction": "",
            "extracted_pii": "",
            "validity_label": lbl,
        }
    preds["baseline_0"] = v1_map

    for key, _, pred_path, rep_path in MODEL_SPECS:
        if pred_path is not None and pred_path.exists():
            m: dict[str, dict[str, Any]] = {}
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                m[row["eval_id"]] = _parse_pred_obj(row.get("prediction", row.get("output", {})))
            preds[key] = m
        if rep_path.exists():
            reports[key] = json.loads(rep_path.read_text(encoding="utf-8"))

    cpu_bench_path = OUTPUTS_DIR / "reports" / "perf" / "cpu_funnel_388k_bench.json"
    cpu_bench = json.loads(cpu_bench_path.read_text(encoding="utf-8")) if cpu_bench_path.exists() else None
    return golden, preds, reports, cpu_bench


# Initialize session state for human reviews
if "human_reviews" not in st.session_state:
    st.session_state.human_reviews = {}
if "case_cursor" not in st.session_state:
    st.session_state.case_cursor = 0

golden, preds_by_model, reports_by_model, cpu_bench = load_all_data()

# Top header
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("杭州运单地址规范化 · 评测与人工抽检台", anchor=False)
    st.badge(f"黄金评测集 {len(golden):,} 条", icon=":material/verified:", color="green")

active_view = st.segmented_control(
    "功能视图",
    ["五阶段指标总榜", "五模型并排抽检台", "混淆矩阵与逐类诊断"],
    default="五阶段指标总榜",
    selection_mode="single",
    key="active_view",
)

# ---------------------------------------------------------------------------
# VIEW 1: 5-Stage Scoreboard & 388k CPU Funnel Throughput
# ---------------------------------------------------------------------------
if active_view == "五阶段指标总榜":
    exp4_g = reports_by_model.get("exp4", {}).get("acceptance_gates", {})
    grpo_g = reports_by_model.get("grpo", {}).get("acceptance_gates", {})

    with st.container(horizontal=True):
        st.metric(
            "Exp-4 五类 Macro-F1",
            f"{exp4_g.get('validity_5cls_macro_f1', 0):.4f}",
            f"+{(exp4_g.get('validity_5cls_macro_f1', 0) - grpo_g.get('validity_5cls_macro_f1', 0)) * 100:.2f}pp vs GRPO",
            border=True,
        )
        st.metric(
            "刷单召回率 (Recall)",
            f"{exp4_g.get('brushing_recall', 0) * 100:.2f}%",
            f"+{(exp4_g.get('brushing_recall', 0) - grpo_g.get('brushing_recall', 0)) * 100:.2f}pp vs GRPO",
            border=True,
        )
        st.metric(
            "Pure Address EM",
            f"{exp4_g.get('pure_address_exact_match', 0) * 100:.2f}%",
            f"+{(exp4_g.get('pure_address_exact_match', 0) - grpo_g.get('pure_address_exact_match', 0)) * 100:.2f}pp vs GRPO",
            border=True,
        )
        if cpu_bench:
            full_b = cpu_bench["benchmarks"]["full_388k_waybills"]
            st.metric(
                "38.8万条 CPU 规则层吞吐",
                f"{full_b['throughput_qps_single_core']:,.0f} req/s",
                f"CPU 分流 {full_b['stage1_2_offload_ratio'] * 100:.1f}%",
                border=True,
            )

    # Evolution chart (ECharts)
    chart_rows = []
    table_rows = []
    for key, label, _, _ in MODEL_SPECS:
        g = reports_by_model.get(key, {}).get("acceptance_gates", {})
        if not g:
            continue
        chart_rows.append(
            {
                "阶段": label,
                "5类 Macro-F1": round(g.get("validity_5cls_macro_f1", 0) * 100, 2),
                "刷单 F1": round(g.get("brushing_f1", 0) * 100, 2),
                "老旧区划修复": round(g.get("legacy_admin_exact_rate", 0) * 100, 2),
                "Pure EM": round(g.get("pure_address_exact_match", 0) * 100, 2),
            }
        )
        table_rows.append(
            {
                "实验阶段": label,
                "JSON合规%": round(g.get("json_schema_valid_rate", 0) * 100, 2),
                "Pure EM%": round(g.get("pure_address_exact_match", 0) * 100, 2),
                "商铺保护%": round(g.get("shop_numeric_preservation_rate", 0) * 100, 2),
                "数字守恒%": round(g.get("digit_conservation_rate", 0) * 100, 2),
                "刷单召回%": round(g.get("brushing_recall", 0) * 100, 2),
                "刷单F1%": round(g.get("brushing_f1", 0) * 100, 2),
                "模糊F1%": round(g.get("fuzzy_reject_f1", 0) * 100, 2),
                "区划修复%": round(g.get("legacy_admin_exact_rate", 0) * 100, 2),
                "AOI精确%": round(g.get("aoi_canonical_exact_rate", 0) * 100, 2),
                "误改率FCR%": round(g.get("clean_false_correction_rate_FCR", 0) * 100, 2),
                "5类Macro-F1": round(g.get("validity_5cls_macro_f1", 0), 4),
            }
        )

    chart_df = pd.DataFrame(chart_rows)
    with st.container(border=True):
        st.subheader("五阶段核心指标演进（%）", anchor=False)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 100},
                "series": [
                    {"type": "bar", "name": "5类 Macro-F1"},
                    {"type": "bar", "name": "刷单 F1"},
                    {"type": "line", "name": "老旧区划修复", "smooth": True},
                    {"type": "line", "name": "Pure EM", "smooth": True},
                ],
            },
            height=340,
            alt="5-stage progression showing Macro-F1 rising from 22.5% to 89.6% and brushing F1 from 0% to 88.2%",
        )

    with st.container(border=True):
        st.subheader("全量评测总榜（1,200 条黄金评测集）", anchor=False)
        st.dataframe(
            pd.DataFrame(table_rows),
            hide_index=True,
            alt="Full quantitative evaluation scoreboard across Baseline-0, SFT, DPO-v2, GRPO, and Exp-4",
        )

    if cpu_bench:
        with st.container(border=True):
            st.subheader("本地 CPU 规则/护栏层实测吞吐（单核 Python，无 GPU）", anchor=False)
            b_rows = []
            for name, r in cpu_bench["benchmarks"].items():
                b_rows.append(
                    {
                        "测试规模": f"{r['num_waybills']:,} 条",
                        "总耗时 (s)": r["total_sec"],
                        "单核吞吐 (req/s)": f"{r['throughput_qps_single_core']:,.1f}",
                        "P50 延迟 (μs)": r["p50_latency_us"],
                        "P95 延迟 (μs)": r["p95_latency_us"],
                        "P99 延迟 (μs)": r["p99_latency_us"],
                        "CPU 分流率": f"{r['stage1_2_offload_ratio'] * 100:.1f}%",
                        "路由至 GPU 比例": f"{r['stage3_llm_routing_ratio'] * 100:.1f}%",
                    }
                )
            st.dataframe(
                pd.DataFrame(b_rows),
                hide_index=True,
                alt="Single-core CPU throughput benchmark on 100k and 388k Hangzhou waybills",
            )

# ---------------------------------------------------------------------------
# VIEW 2: 5-Model Side-by-Side Badcase Inspection & Human Review Queue
# ---------------------------------------------------------------------------
elif active_view == "五模型并排抽检台":
    col_f1, col_f2, col_f3 = st.columns([2, 2, 2], vertical_alignment="bottom")
    with col_f1:
        bucket_options = ["全部桶"] + list(BUCKET_LABELS.keys())
        sel_bucket = st.selectbox(
            "按评测桶筛选",
            bucket_options,
            format_func=lambda x: "全部 7 个评测桶" if x == "全部桶" else BUCKET_LABELS[x],
            key="filter_bucket",
        )
    with col_f2:
        focus_mode = st.selectbox(
            "按差异/Badcase 类型筛选",
            [
                "全部样本",
                "Exp-4 修复了 GRPO 错误",
                "Exp-4 标签与标准答案不一致",
                "Exp-4 纯地址与标准答案不一致",
                "干净地址误改 (Bucket 7 FCR)",
                "已人工标为 Badcase",
            ],
            key="filter_focus",
        )
    with col_f3:
        kw = st.text_input("关键词搜索（地址或 eval_id）", placeholder="例如：湖州东路 / HZ-EVAL-0003", key="filter_kw")

    filtered: list[dict[str, Any]] = []
    for rec in golden:
        eid = rec["eval_id"]
        if sel_bucket != "全部桶" and rec["bucket"] != sel_bucket:
            continue
        if kw.strip() and (kw.strip() not in rec["input_address"] and kw.strip() not in eid):
            continue

        gold = rec["target"]
        p_grpo = preds_by_model.get("grpo", {}).get(eid, {})
        p_exp4 = preds_by_model.get("exp4", {}).get(eid, {})

        g_lbl, g_pure = gold.get("validity_label", ""), gold.get("pure_address", "").strip()
        grpo_ok = p_grpo.get("validity_label") == g_lbl and (p_grpo.get("pure_address") or "").strip() == g_pure
        exp4_lbl_ok = p_exp4.get("validity_label") == g_lbl
        exp4_pure_ok = (p_exp4.get("pure_address") or "").strip() == g_pure

        if focus_mode == "Exp-4 修复了 GRPO 错误" and not ((not grpo_ok) and exp4_lbl_ok and exp4_pure_ok):
            continue
        if focus_mode == "Exp-4 标签与标准答案不一致" and exp4_lbl_ok:
            continue
        if focus_mode == "Exp-4 纯地址与标准答案不一致" and exp4_pure_ok:
            continue
        if focus_mode == "干净地址误改 (Bucket 7 FCR)" and not (
            rec["bucket"] == "bucket_7_clean_standard" and (not exp4_lbl_ok or not exp4_pure_ok)
        ):
            continue
        if focus_mode == "已人工标为 Badcase" and st.session_state.human_reviews.get(eid, {}).get("status") != "badcase":
            continue

        filtered.append(rec)

    if not filtered:
        st.info("当前筛选条件下无匹配样本，请放宽筛选条件。", title="无匹配样本")
    else:
        st.session_state.case_cursor = max(0, min(st.session_state.case_cursor, len(filtered) - 1))

        nav_l, nav_m, nav_r, nav_exp = st.columns([1, 4, 1, 2], vertical_alignment="bottom")
        with nav_l:
            if st.button("上一条", icon=":material/arrow_back:", width="stretch", disabled=st.session_state.case_cursor <= 0):
                st.session_state.case_cursor -= 1
                st.rerun()
        with nav_m:
            chosen_idx = st.selectbox(
                f"当前命中 {len(filtered)} 条样本（跳转选择）",
                options=list(range(len(filtered))),
                index=st.session_state.case_cursor,
                format_func=lambda i: f"[{i + 1}/{len(filtered)}] {filtered[i]['eval_id']} · {filtered[i]['input_address'][:42]}",
                key="jump_select",
            )
            if chosen_idx != st.session_state.case_cursor:
                st.session_state.case_cursor = chosen_idx
                st.rerun()
        with nav_r:
            if st.button("下一条", icon=":material/arrow_forward:", width="stretch", disabled=st.session_state.case_cursor >= len(filtered) - 1):
                st.session_state.case_cursor += 1
                st.rerun()
        with nav_exp:
            review_jsonl = "\n".join(
                json.dumps({"eval_id": k, **v}, ensure_ascii=False)
                for k, v in st.session_state.human_reviews.items()
            )
            st.download_button(
                f"导出抽检记录 ({len(st.session_state.human_reviews)})",
                data=review_jsonl or "",
                file_name="hz_human_review_decisions.jsonl",
                mime="application/jsonl",
                icon=":material/download:",
                width="stretch",
                disabled=len(st.session_state.human_reviews) == 0,
            )

        rec = filtered[st.session_state.case_cursor]
        eid = rec["eval_id"]
        gold = rec["target"]

        # Input + Gold reference box
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{eid}** · {BUCKET_LABELS.get(rec['bucket'], rec['bucket'])}")
                g_lbl = gold.get("validity_label", "VALID_DELIVERABLE")
                st.badge(f"标准标签: {g_lbl}", color=LABEL_BADGE_COLOR.get(g_lbl, "gray"))
            st.markdown(f"**原始输入地址**：`{rec['input_address']}`")
            ga = gold.get("admin_norm", {})
            st.markdown(
                f"**黄金标准 pure_address**：`{gold.get('pure_address', '')}`  \n"
                f"**标准区划**：`{ga.get('district', '')} / {ga.get('township', '')}` · "
                f"**AOI**：`{gold.get('canonical_aoi', '') or '—'}` · "
                f"**备注**：`{gold.get('extracted_instruction', '') or '—'}` · "
                f"**驿站**：`{gold.get('extracted_station', '') or '—'}`"
            )

        # 5-Model Side-by-Side Comparison Cards
        cols = st.columns(5)
        for col, (mkey, mlabel, _, _) in zip(cols, MODEL_SPECS):
            pred = preds_by_model.get(mkey, {}).get(eid, {})
            p_lbl = pred.get("validity_label", "MISSING")
            p_pure = (pred.get("pure_address") or "").strip()
            pa = pred.get("admin_norm") if isinstance(pred.get("admin_norm"), dict) else {}
            lbl_match = p_lbl == gold.get("validity_label")
            pure_match = p_pure == (gold.get("pure_address") or "").strip()

            with col:
                with st.container(border=True):
                    st.markdown(f"**{mlabel}**")
                    status_text = "完全匹配" if (lbl_match and pure_match) else ("标签一致" if lbl_match else "标签偏差")
                    status_color = "green" if (lbl_match and pure_match) else ("orange" if lbl_match else "red")
                    st.badge(status_text, color=status_color)
                    st.badge(p_lbl, color=LABEL_BADGE_COLOR.get(p_lbl, "gray"))
                    st.caption("pure_address")
                    st.code(p_pure or "(空)", language=None)
                    st.caption(f"区划: {pa.get('district', '') or '—'} / {pa.get('township', '') or '—'}")
                    st.caption(f"AOI: {pred.get('canonical_aoi', '') or '—'}")
                    if pred.get("extracted_instruction") or pred.get("extracted_station") or pred.get("extracted_pii"):
                        st.caption(
                            f"剥离: {pred.get('extracted_station', '')} "
                            f"{pred.get('extracted_instruction', '')} "
                            f"{pred.get('extracted_pii', '')}"
                        )

        # Human Review Decision Bar
        with st.container(border=True):
            cur_rev = st.session_state.human_reviews.get(eid, {})
            r_col1, r_col2, r_col3, r_col4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
            with r_col1:
                note_val = st.text_input(
                    "人工复核备注（可选）",
                    value=cur_rev.get("note", ""),
                    placeholder="记录误改原因或规则优化建议...",
                    key=f"note_{eid}",
                )
            with r_col2:
                if st.button("通过", icon=":material/check_circle:", width="stretch", key=f"pass_{eid}"):
                    st.session_state.human_reviews[eid] = {"status": "pass", "note": note_val}
                    st.rerun()
            with r_col3:
                if st.button("标记 Badcase", icon=":material/cancel:", width="stretch", key=f"bad_{eid}"):
                    st.session_state.human_reviews[eid] = {"status": "badcase", "note": note_val}
                    st.rerun()
            with r_col4:
                if st.button("待讨论", icon=":material/help:", width="stretch", key=f"hold_{eid}"):
                    st.session_state.human_reviews[eid] = {"status": "review", "note": note_val}
                    st.rerun()
            if cur_rev:
                st.caption(f"当前裁决状态：**{cur_rev['status']}** · 备注：{cur_rev.get('note') or '无'}")

# ---------------------------------------------------------------------------
# VIEW 3: Per-Class Metrics & Confusion Matrix Explorer
# ---------------------------------------------------------------------------
else:
    stage_labels = {k: lbl for k, lbl, _, _ in MODEL_SPECS if k in reports_by_model}
    sel_stage = st.segmented_control(
        "选择查看阶段",
        options=list(stage_labels.keys()),
        default="exp4" if "exp4" in stage_labels else list(stage_labels.keys())[-1],
        format_func=lambda k: stage_labels[k],
        key="cm_stage",
    )
    rep = reports_by_model.get(sel_stage, {})
    per_cls = rep.get("per_class_validity_metrics", {})
    cm_labels = rep.get("confusion_matrix_labels", [])
    cm_mat = rep.get("confusion_matrix", [])

    c1, c2 = st.columns([1, 1])
    with c1:
        with st.container(border=True):
            st.subheader("五分类逐类指标", anchor=False)
            cls_df = pd.DataFrame(
                [
                    {
                        "类别": lbl,
                        "Precision": f"{m['precision'] * 100:.2f}%",
                        "Recall": f"{m['recall'] * 100:.2f}%",
                        "F1": f"{m['f1'] * 100:.2f}%",
                        "Support": m["support"],
                    }
                    for lbl, m in per_cls.items()
                ]
            )
            st.dataframe(cls_df, hide_index=True, alt=f"Per-class precision, recall, and F1 for {stage_labels.get(sel_stage, '')}")

    with c2:
        with st.container(border=True):
            st.subheader("5×5 混淆矩阵（行=真实标签，列=预测标签）", anchor=False)
            if cm_labels and cm_mat:
                short = [x.split("_")[0] for x in cm_labels]
                cm_df = pd.DataFrame(cm_mat, index=[f"真:{s}" for s in short], columns=[f"预:{s}" for s in short])
                st.dataframe(cm_df, alt=f"5x5 confusion matrix for {stage_labels.get(sel_stage, '')}")
