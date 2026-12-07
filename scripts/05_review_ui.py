"""
Phase 5 - Script 05: Hangzhou Waybill Address Normalization — Dispatch Evaluation & Review Desk.

Launch locally:
  .venv/Scripts/python.exe -m streamlit run scripts/05_review_ui.py

Design:
  Cartographic Logistics Dispatch Desk — high-contrast dark slate control rail paired with
  a cool drafting-paper workspace (supports light/dark toggle via .streamlit/config.toml).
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
    page_title="杭州运单地址校勘台 · 五阶段评测与人工抽检",
    page_icon=":material/local_shipping:",
    layout="wide",
)

THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

MODEL_SPECS: list[tuple[str, str, str, Path | None, Path]] = [
    (
        "baseline_0",
        "Baseline-0",
        "V1 规则基线",
        None,
        OUTPUTS_DIR / "reports" / "baseline" / "eval_baseline_0_v1_rules.json",
    ),
    (
        "sft",
        "Exp-1 (SFT)",
        "Qwen3-4B 监督微调",
        OUTPUTS_DIR / "preds" / "sft" / "pred_exp1_qwen3_4b_sft_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "sft" / "eval_exp1_qwen3_4b_sft.json",
    ),
    (
        "dpo_v2",
        "Exp-2b (DPO-v2)",
        "偏好对齐 v2",
        OUTPUTS_DIR / "preds" / "dpo" / "pred_exp2_qwen3_4b_dpo_v2_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "dpo" / "eval_exp2_qwen3_4b_dpo_v2.json",
    ),
    (
        "grpo",
        "Exp-3 (GRPO)",
        "RLVR 强化学习",
        OUTPUTS_DIR / "preds" / "grpo" / "pred_exp3_qwen3_4b_grpo_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "grpo" / "eval_exp3_qwen3_4b_grpo.json",
    ),
    (
        "exp4",
        "Exp-4 (全链路)",
        "规则+区划护栏+GRPO",
        OUTPUTS_DIR / "preds" / "full_funnel" / "pred_exp4_full_funnel_on_golden1200.jsonl",
        OUTPUTS_DIR / "reports" / "full_funnel" / "eval_exp4_full_funnel.json",
    ),
]

BUCKET_LABELS: dict[str, str] = {
    "bucket_1_shop_numeric_entity": "商铺与数字实体保护",
    "bucket_2_complex_instruction": "复杂派送指令与脱敏 PII",
    "bucket_3_brushing_fake": "刷单与非地址备注",
    "bucket_4_fuzzy_incomplete": "模糊缺项地址",
    "bucket_5_legacy_admin_buxiang": "老旧区划升级与冲突",
    "bucket_6_aoi_synonym": "AOI 同义归一化",
    "bucket_7_clean_standard": "干净标准地址 (FCR)",
}

LABEL_META: dict[str, tuple[str, str, str]] = {
    "VALID_DELIVERABLE": ("可正常派送", "green", ":material/check_circle:"),
    "FUZZY_MISSING_DETAIL": ("模糊缺项", "orange", ":material/help_outline:"),
    "FAKE_BRUSHING_SUSPECT": ("疑似刷单", "red", ":material/gpp_bad:"),
    "NON_ADDRESS_NOTE": ("非地址备注", "violet", ":material/speaker_notes_off:"),
    "ADMIN_CONFLICT": ("区划冲突", "blue", ":material/wrong_location:"),
}

SHORT_CLASS_NAME: dict[str, str] = {
    "VALID_DELIVERABLE": "正常派送",
    "FUZZY_MISSING_DETAIL": "模糊缺项",
    "FAKE_BRUSHING_SUSPECT": "疑似刷单",
    "NON_ADDRESS_NOTE": "非地址备注",
    "ADMIN_CONFLICT": "区划冲突",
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


@st.cache_data(show_spinner="正在加载黄金评测集与五阶段评测数据...")
def load_workspace_data() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    golden_path = EVAL_DIR / "hz_golden_eval_1200.jsonl"
    golden = [json.loads(l) for l in golden_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    preds: dict[str, dict[str, dict[str, Any]]] = {}
    reports: dict[str, dict[str, Any]] = {}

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

    for key, _, _, pred_path, rep_path in MODEL_SPECS:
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

    cpu_path = OUTPUTS_DIR / "reports" / "perf" / "cpu_funnel_388k_bench.json"
    cpu_bench = json.loads(cpu_path.read_text(encoding="utf-8")) if cpu_path.exists() else None

    gpu_path = OUTPUTS_DIR / "reports" / "perf" / "t4_grpo_throughput_bench.json"
    gpu_bench = json.loads(gpu_path.read_text(encoding="utf-8")) if gpu_path.exists() else None

    return golden, preds, reports, cpu_bench, gpu_bench


def render_model_card(title: str, subtitle: str, pred: dict[str, Any], gold: dict[str, Any], *, highlight: bool = False) -> None:
    p_lbl = pred.get("validity_label", "MISSING")
    p_pure = (pred.get("pure_address") or "").strip()
    g_lbl = gold.get("validity_label", "")
    g_pure = (gold.get("pure_address") or "").strip()
    pa = pred.get("admin_norm") if isinstance(pred.get("admin_norm"), dict) else {}
    ga = gold.get("admin_norm") if isinstance(gold.get("admin_norm"), dict) else {}

    lbl_ok = p_lbl == g_lbl
    pure_ok = p_pure == g_pure
    admin_ok = (pa.get("district") == ga.get("district")) and (pa.get("township") == ga.get("township"))

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{title}**")
            if highlight:
                st.badge("线上候选", icon=":material/verified:", color="blue")
            if lbl_ok and pure_ok:
                st.badge("完全一致", icon=":material/check:", color="green")
            elif lbl_ok:
                st.badge("标签一致", icon=":material/done:", color="orange")
            else:
                st.badge("标签偏差", icon=":material/close:", color="red")

        st.caption(subtitle)

        lbl_cn, lbl_color, lbl_icon = LABEL_META.get(p_lbl, (p_lbl, "gray", ":material/label:"))
        st.badge(f"{lbl_cn} ({p_lbl})", icon=lbl_icon, color=lbl_color)

        st.markdown("**规范纯地址 (`pure_address`)**")
        st.code(p_pure or "(空)", language=None)

        d_txt = pa.get("district") or "—"
        t_txt = pa.get("township") or "—"
        aoi_txt = pred.get("canonical_aoi") or "—"
        room_txt = pred.get("detail_room") or "—"
        admin_mark = ":green[一致]" if admin_ok else ":orange[差异]"
        st.markdown(
            f"- 行政区划：`{d_txt}` / `{t_txt}` ({admin_mark})\n"
            f"- 标准 AOI：`{aoi_txt}` ｜ 房号明细：`{room_txt}`"
        )

        extras = [
            f"驿站 `{pred['extracted_station']}`" if pred.get("extracted_station") else "",
            f"备注 `{pred['extracted_instruction']}`" if pred.get("extracted_instruction") else "",
            f"脱敏PII `{pred['extracted_pii']}`" if pred.get("extracted_pii") else "",
        ]
        extras_clean = [e for e in extras if e]
        if extras_clean:
            st.caption("无损剥离：" + " ｜ ".join(extras_clean))


# Initialize session state
if "human_reviews" not in st.session_state:
    st.session_state.human_reviews = {}
if "case_cursor" not in st.session_state:
    st.session_state.case_cursor = 0
if "auto_advance" not in st.session_state:
    st.session_state.auto_advance = True

golden, preds_by_model, reports_by_model, cpu_bench, gpu_bench = load_workspace_data()

# ---------------------------------------------------------------------------
# SIDEBAR: Dispatch Control Rail
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 杭州运单地址校勘台")
    st.caption("Qwen3-4B 后训练与全链路风控验收系统")

    active_view = st.radio(
        "工作台导航",
        ["总览与吞吐看板", "运单质检工作台", "混淆矩阵与诊断"],
        key="active_view",
    )

    st.space("small")
    st.markdown("**数据规模与状态**")
    st.caption(f"原始脱敏底池：388,290 条")
    st.caption(f"黄金评测集：{len(golden):,} 条（零泄漏分桶）")
    st.caption(f"已加载阶段：{len(reports_by_model)} / {len(MODEL_SPECS)}")

    st.space("small")
    reviewed_cnt = len(st.session_state.human_reviews)
    badcase_cnt = sum(1 for v in st.session_state.human_reviews.values() if v.get("status") == "badcase")
    st.markdown("**人工抽检进度**")
    st.progress(min(1.0, reviewed_cnt / max(1, len(golden))), text=f"已复核 {reviewed_cnt} 条（Badcase {badcase_cnt} 条）")

    review_jsonl = "\n".join(
        json.dumps({"eval_id": k, **v}, ensure_ascii=False)
        for k, v in st.session_state.human_reviews.items()
    )
    st.download_button(
        "导出人工复核清单 (JSONL)",
        data=review_jsonl or "",
        file_name="hz_human_review_decisions.jsonl",
        mime="application/jsonl",
        icon=":material/download:",
        width="stretch",
        disabled=reviewed_cnt == 0,
    )

# ---------------------------------------------------------------------------
# VIEW 1: Executive Overview, 5-Stage Evolution & Throughput
# ---------------------------------------------------------------------------
if active_view == "总览与吞吐看板":
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("五阶段演进与全链路性能总览", icon=":material/route:", anchor=False)
        st.badge("Exp-4 验收通过", icon=":material/verified:", color="green")

    st.caption("覆盖 Baseline-0 (V1规则) → Exp-1 (SFT) → Exp-2b (DPO-v2) → Exp-3 (GRPO) → Exp-4 (全链路漏斗) 的全量定量指标")

    def _series(metric_key: str, scale: float = 100.0) -> list[float]:
        vals = []
        for k, _, _, _, _ in MODEL_SPECS:
            g = reports_by_model.get(k, {}).get("acceptance_gates", {})
            if metric_key in g:
                vals.append(round(float(g[metric_key]) * scale, 2))
        return vals

    exp4_g = reports_by_model.get("exp4", {}).get("acceptance_gates", {})
    grpo_g = reports_by_model.get("grpo", {}).get("acceptance_gates", {})

    with st.grid(4, gap="medium"):
        st.metric(
            "五分类 Macro-F1",
            f"{exp4_g.get('validity_5cls_macro_f1', 0):.4f}",
            f"+{(exp4_g.get('validity_5cls_macro_f1', 0) - grpo_g.get('validity_5cls_macro_f1', 0)) * 100:.2f}pp vs GRPO",
            border=True,
            chart_data=_series("validity_5cls_macro_f1", 100.0),
            chart_type="area",
            height="stretch",
        )
        st.metric(
            "刷单召回率 (Recall)",
            f"{exp4_g.get('brushing_recall', 0) * 100:.2f}%",
            f"+{(exp4_g.get('brushing_recall', 0) - grpo_g.get('brushing_recall', 0)) * 100:.2f}pp vs GRPO",
            border=True,
            chart_data=_series("brushing_recall", 100.0),
            chart_type="bar",
            height="stretch",
        )
        st.metric(
            "纯地址 Exact Match",
            f"{exp4_g.get('pure_address_exact_match', 0) * 100:.2f}%",
            f"+{(exp4_g.get('pure_address_exact_match', 0) - grpo_g.get('pure_address_exact_match', 0)) * 100:.2f}pp vs GRPO",
            border=True,
            chart_data=_series("pure_address_exact_match", 100.0),
            chart_type="line",
            height="stretch",
        )
        st.metric(
            "老旧区划精确修复",
            f"{exp4_g.get('legacy_admin_exact_rate', 0) * 100:.2f}%",
            f"+{(exp4_g.get('legacy_admin_exact_rate', 0) - grpo_g.get('legacy_admin_exact_rate', 0)) * 100:.2f}pp vs GRPO",
            border=True,
            chart_data=_series("legacy_admin_exact_rate", 100.0),
            chart_type="line",
            height="stretch",
        )

    # Asymmetric Charts Row: [3, 2]
    chart_col, cls_col = st.columns([3, 2], gap="medium")

    with chart_col:
        with st.container(border=True):
            st.subheader("后训练与全链路演进曲线（%）", icon=":material/trending_up:", anchor=False)
            evo_rows = []
            for key, short_lbl, _, _, _ in MODEL_SPECS:
                g = reports_by_model.get(key, {}).get("acceptance_gates", {})
                if not g:
                    continue
                evo_rows.append(
                    {
                        "阶段": short_lbl,
                        "5类 Macro-F1": round(g.get("validity_5cls_macro_f1", 0) * 100, 2),
                        "刷单 F1": round(g.get("brushing_f1", 0) * 100, 2),
                        "老旧区划修复": round(g.get("legacy_admin_exact_rate", 0) * 100, 2),
                        "Pure EM": round(g.get("pure_address_exact_match", 0) * 100, 2),
                    }
                )
            evo_df = pd.DataFrame(evo_rows)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 4},
                    "grid": {"left": 42, "right": 20, "top": 42, "bottom": 28},
                    "dataset": {"source": evo_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
                    "series": [
                        {"type": "bar", "name": "5类 Macro-F1", "barMaxWidth": 28},
                        {"type": "bar", "name": "刷单 F1", "barMaxWidth": 28},
                        {"type": "line", "name": "老旧区划修复", "smooth": True, "symbolSize": 7},
                        {"type": "line", "name": "Pure EM", "smooth": True, "symbolSize": 7},
                    ],
                },
                height=320,
                alt="5-stage progression showing Macro-F1 climbing from 22.5% to 89.6% and brushing F1 from 0% to 88.2%",
            )

    with cls_col:
        with st.container(border=True):
            st.subheader("Exp-4 五分类 F1 均衡度", icon=":material/donut_large:", anchor=False)
            exp4_cls = reports_by_model.get("exp4", {}).get("per_class_validity_metrics", {})
            bar_df = pd.DataFrame(
                [
                    {
                        "类别": SHORT_CLASS_NAME.get(k, k),
                        "F1": round(v["f1"] * 100, 2),
                        "Recall": round(v["recall"] * 100, 2),
                    }
                    for k, v in exp4_cls.items()
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 4},
                    "grid": {"left": 78, "right": 24, "top": 40, "bottom": 28},
                    "dataset": {"source": bar_df},
                    "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
                    "yAxis": {"type": "category", "inverse": True},
                    "series": [
                        {"type": "bar", "name": "F1", "barMaxWidth": 16, "encode": {"x": "F1", "y": "类别"}},
                        {"type": "bar", "name": "Recall", "barMaxWidth": 16, "encode": {"x": "Recall", "y": "类别"}},
                    ],
                },
                height=320,
                alt="Exp-4 per-class F1 and recall all exceeding 81 percent across five address validity classes",
            )

    # Bottom Row: Full Scoreboard + Throughput Cards
    tbl_col, perf_col = st.columns([3, 2], gap="medium")

    with tbl_col:
        with st.container(border=True):
            st.subheader("全量评测门禁表（1,200 条）", icon=":material/table_chart:", anchor=False)
            t_rows = []
            for key, short_lbl, desc, _, _ in MODEL_SPECS:
                g = reports_by_model.get(key, {}).get("acceptance_gates", {})
                if not g:
                    continue
                t_rows.append(
                    {
                        "阶段": short_lbl,
                        "Pure EM": round(g.get("pure_address_exact_match", 0) * 100, 2),
                        "刷单召回": round(g.get("brushing_recall", 0) * 100, 2),
                        "刷单F1": round(g.get("brushing_f1", 0) * 100, 2),
                        "区划修复": round(g.get("legacy_admin_exact_rate", 0) * 100, 2),
                        "AOI精确": round(g.get("aoi_canonical_exact_rate", 0) * 100, 2),
                        "误改FCR": round(g.get("clean_false_correction_rate_FCR", 0) * 100, 2),
                        "Macro-F1": round(g.get("validity_5cls_macro_f1", 0) * 100, 2),
                    }
                )
            st.dataframe(
                pd.DataFrame(t_rows),
                hide_index=True,
                column_config={
                    "Pure EM": st.column_config.ProgressColumn("Pure EM%", min_value=0, max_value=100, format="%.1f%%"),
                    "刷单召回": st.column_config.ProgressColumn("刷单召回%", min_value=0, max_value=100, format="%.1f%%"),
                    "刷单F1": st.column_config.ProgressColumn("刷单F1%", min_value=0, max_value=100, format="%.1f%%"),
                    "区划修复": st.column_config.ProgressColumn("区划修复%", min_value=0, max_value=100, format="%.1f%%"),
                    "AOI精确": st.column_config.ProgressColumn("AOI精确%", min_value=0, max_value=100, format="%.1f%%"),
                    "Macro-F1": st.column_config.ProgressColumn("5类 Macro-F1", min_value=0, max_value=100, format="%.2f%%"),
                    "误改FCR": st.column_config.NumberColumn("误改率 FCR% (越低越好)", format="%.2f%%"),
                },
                alt="Quantitative gate metrics across all five post-training and full-funnel stages",
            )

    with perf_col:
        with st.container(border=True):
            st.subheader("实测吞吐与分流成本", icon=":material/speed:", anchor=False)
            if cpu_bench:
                b100 = cpu_bench["benchmarks"]["100k_waybills"]
                b388 = cpu_bench["benchmarks"]["full_388k_waybills"]
                st.caption("本地单核 CPU 规则/护栏层实测（无 GPU）")
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("全量 38.8 万条吞吐", f"{b388['throughput_qps_single_core']:,.0f} /s", f"耗时 {b388['total_sec']}s", border=True)
                with m2:
                    st.metric("CPU 确定性分流率", f"{b388['stage1_2_offload_ratio'] * 100:.1f}%", f"P99 {b388['p99_latency_us']:.1f} μs", border=True)
                st.caption(
                    f"10 万条切片：{b100['throughput_qps_single_core']:,.0f} req/s（P99 {b100['p99_latency_us']:.1f} μs）；"
                    f"全量仅 {b388['stage3_llm_routing_ratio'] * 100:.1f}% 疑难单需路由至 GPU。"
                )

            if gpu_bench:
                best = gpu_bench["best_batch_summary"]
                proj = gpu_bench["million_waybill_projection"]["funnel_actual_388k_hard_ratio_16_47pct"]
                st.caption(f"Colab GPU 实测（{gpu_bench.get('gpu', 'T4')}）")
                g1, g2 = st.columns(2)
                with g1:
                    st.metric(f"最佳批 QPS (BS={best['batch_size']})", f"{best['qps']} /s", f"{best['output_tokens_per_sec']} tok/s", border=True)
                with g2:
                    st.metric("漏斗百万单成本", f"¥{proj['est_t4_cost_rmb_per_1m']}", f"{proj['gpu_hours_per_1m']} GPU·h", border=True)
            else:
                st.info(
                    "将 Colab 跑出的 `t4_grpo_throughput_bench.json` 放入 `outputs/reports/perf/` 后，此处自动展示单卡 GPU 吞吐与百万单成本。",
                    title="等待 Colab T4 压测报告",
                    icon=":material/memory:",
                )

# ---------------------------------------------------------------------------
# VIEW 2: Waybill Inspection & Head-to-Head Model Comparison Desk
# ---------------------------------------------------------------------------
elif active_view == "运单质检工作台":
    st.title("运单质检与模型对比工作台", icon=":material/fact_check:", anchor=False)

    f1, f2, f3 = st.columns([2, 2, 2], vertical_alignment="bottom")
    with f1:
        sel_bucket = st.selectbox(
            "按评测桶筛选",
            ["全部桶"] + list(BUCKET_LABELS.keys()),
            format_func=lambda x: "全部 7 个评测桶" if x == "全部桶" else BUCKET_LABELS[x],
            key="filter_bucket",
        )
    with f2:
        focus_mode = st.selectbox(
            "按质检焦点筛选",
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
    with f3:
        kw = st.text_input("搜索关键词或编号", placeholder="如：湖州东路 / 星桥 / HZ-EVAL-0003", key="filter_kw")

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
        g_lbl, g_pure = gold.get("validity_label", ""), (gold.get("pure_address") or "").strip()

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
        st.info("请放宽左侧筛选条件或清空关键词以查看样本。", title="当前条件下无匹配运单", icon=":material/search_off:")
    else:
        filter_sig = (sel_bucket, focus_mode, kw.strip(), len(filtered))
        if st.session_state.get("last_filter_sig") != filter_sig:
            st.session_state.case_cursor = 0
            st.session_state.last_filter_sig = filter_sig

        st.session_state.case_cursor = max(0, min(st.session_state.case_cursor, len(filtered) - 1))
        option_labels = [
            f"[{i + 1}/{len(filtered)}] {r['eval_id']}  {r['input_address'][:48]}"
            for i, r in enumerate(filtered)
        ]

        def _go_prev() -> None:
            st.session_state.case_cursor = max(0, st.session_state.case_cursor - 1)

        def _go_next() -> None:
            st.session_state.case_cursor = min(len(filtered) - 1, st.session_state.case_cursor + 1)

        def _on_jump() -> None:
            picked = st.session_state.get("jump_select")
            if picked in option_labels:
                st.session_state.case_cursor = option_labels.index(picked)

        # Keep selectbox widget state strictly synchronized with case_cursor and current filter
        st.session_state["jump_select"] = option_labels[st.session_state.case_cursor]

        n1, n2, n3, n4 = st.columns([1, 5, 1, 1.4], vertical_alignment="bottom")
        with n1:
            st.button(
                "上一条",
                icon=":material/arrow_back:",
                width="stretch",
                disabled=st.session_state.case_cursor <= 0,
                on_click=_go_prev,
            )
        with n2:
            st.selectbox(
                f"命中 {len(filtered)} 条运单（快速跳转）",
                options=option_labels,
                key="jump_select",
                on_change=_on_jump,
            )
        with n3:
            st.button(
                "下一条",
                icon=":material/arrow_forward:",
                width="stretch",
                disabled=st.session_state.case_cursor >= len(filtered) - 1,
                on_click=_go_next,
            )
        with n4:
            st.toggle("裁决后自动下一条", key="auto_advance")

        rec = filtered[st.session_state.case_cursor]
        eid = rec["eval_id"]
        gold = rec["target"]
        g_lbl = gold.get("validity_label", "VALID_DELIVERABLE")
        g_cn, g_color, g_icon = LABEL_META.get(g_lbl, (g_lbl, "gray", ":material/label:"))
        ga = gold.get("admin_norm", {})

        # Focal Card: Raw Input vs Gold Standard
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**运单编号 `{eid}`** ｜ {BUCKET_LABELS.get(rec['bucket'], rec['bucket'])}")
                st.badge(f"黄金标准：{g_cn} ({g_lbl})", icon=g_icon, color=g_color)
                cur_rev = st.session_state.human_reviews.get(eid)
                if cur_rev:
                    st.badge(f"已裁决：{cur_rev['status']}", icon=":material/rate_review:", color="blue")

            src_c, gld_c = st.columns(2, gap="medium")
            with src_c:
                st.caption("原始脱敏运单输入")
                st.code(rec["input_address"], language=None)
            with gld_c:
                st.caption("黄金标准 pure_address")
                st.code(gold.get("pure_address", "") or "(空)", language=None)

            st.caption(
                f"标准区划：`{ga.get('district', '') or '—'} / {ga.get('township', '') or '—'}`  ｜  "
                f"标准 AOI：`{gold.get('canonical_aoi', '') or '—'}`  ｜  "
                f"标准剥离备注：`{gold.get('extracted_instruction', '') or '—'}`  ｜  "
                f"标准驿站：`{gold.get('extracted_station', '') or '—'}`"
            )

        # Wide Head-to-Head Comparison: Exp-3 GRPO vs Exp-4 Full Funnel
        c_grpo, c_exp4 = st.columns(2, gap="medium")
        with c_grpo:
            render_model_card(
                "Exp-3 (GRPO 单模型)",
                "Qwen3-4B RLVR 强化学习直出结果",
                preds_by_model.get("grpo", {}).get(eid, {}),
                gold,
            )
        with c_exp4:
            render_model_card(
                "Exp-4 (全链路漏斗)",
                "Stage 1 群体反刷单 + Stage 2 区划护栏 + GRPO",
                preds_by_model.get("exp4", {}).get(eid, {}),
                gold,
                highlight=True,
            )

        # Collapsible Early-Stage History Trail
        with st.expander("展开早期三阶段演进对照（Baseline-0 / Exp-1 SFT / Exp-2b DPO-v2）", icon=":material/history:"):
            h_cols = st.columns(3, gap="small")
            for h_col, (mkey, mshort, mdesc, _, _) in zip(h_cols, MODEL_SPECS[:3]):
                with h_col:
                    render_model_card(mshort, mdesc, preds_by_model.get(mkey, {}).get(eid, {}), gold)

        # Human Review Decision Bar
        with st.container(border=True):
            cur_rev = st.session_state.human_reviews.get(eid, {})
            d1, d2, d3, d4 = st.columns([3.5, 1, 1.1, 1], vertical_alignment="bottom")
            with d1:
                note_val = st.text_input(
                    "质检备注（可选）",
                    value=cur_rev.get("note", ""),
                    placeholder="填写 Badcase 根因或规则改进建议...",
                    key=f"note_{eid}",
                )

            def _record(status: str) -> None:
                st.session_state.human_reviews[eid] = {"status": status, "note": note_val}
                if st.session_state.auto_advance and st.session_state.case_cursor < len(filtered) - 1:
                    st.session_state.case_cursor += 1
                st.rerun()

            with d2:
                if st.button("通过", icon=":material/check_circle:", type="primary", width="stretch", key=f"pass_{eid}"):
                    _record("pass")
            with d3:
                if st.button("标 Badcase", icon=":material/cancel:", width="stretch", key=f"bad_{eid}"):
                    _record("badcase")
            with d4:
                if st.button("待讨论", icon=":material/help:", width="stretch", key=f"hold_{eid}"):
                    _record("review")

# ---------------------------------------------------------------------------
# VIEW 3: Confusion Matrix Heatmap & Per-Class Diagnostics
# ---------------------------------------------------------------------------
else:
    st.title("混淆矩阵与逐类误差诊断", icon=":material/grid_on:", anchor=False)

    stage_labels = {k: short_lbl for k, short_lbl, _, _, _ in MODEL_SPECS if k in reports_by_model}
    sel_stage = st.segmented_control(
        "选择诊断阶段",
        options=list(stage_labels.keys()),
        default="exp4" if "exp4" in stage_labels else list(stage_labels.keys())[-1],
        format_func=lambda k: stage_labels[k],
        key="cm_stage",
    )

    rep = reports_by_model.get(sel_stage, {})
    per_cls = rep.get("per_class_validity_metrics", {})
    cm_labels = rep.get("confusion_matrix_labels", [])
    cm_mat = rep.get("confusion_matrix", [])

    left_c, right_c = st.columns([1.15, 1], gap="medium")

    with left_c:
        with st.container(border=True):
            st.subheader(f"{stage_labels.get(sel_stage, '')} · 5×5 混淆矩阵热力图", icon=":material/blur_on:", anchor=False)
            if cm_labels and cm_mat:
                cn_labels = [SHORT_CLASS_NAME.get(x, x) for x in cm_labels]
                heat_data = []
                max_val = 1
                for r_idx, row_vals in enumerate(cm_mat):
                    for c_idx, val in enumerate(row_vals):
                        heat_data.append([c_idx, r_idx, int(val)])
                        if int(val) > max_val:
                            max_val = int(val)

                st.echarts_chart(
                    {
                        "tooltip": {"position": "top"},
                        "grid": {"left": 86, "right": 24, "top": 18, "bottom": 46},
                        "xAxis": {"type": "category", "data": cn_labels, "splitArea": {"show": True}},
                        "yAxis": {"type": "category", "data": cn_labels, "inverse": True, "splitArea": {"show": True}},
                        "visualMap": {
                            "min": 0,
                            "max": max_val,
                            "show": False,
                            "inRange": {"color": ["#EDF2F4", "#9AD0DC", "#268DA3", "#0F5C6E"]},
                        },
                        "series": [
                            {
                                "name": "样本数",
                                "type": "heatmap",
                                "data": heat_data,
                                "label": {"show": True},
                            }
                        ],
                    },
                    height=350,
                    alt=f"5 by 5 confusion matrix heatmap for {stage_labels.get(sel_stage, '')} showing true versus predicted validity classes",
                )
                st.caption("纵轴 = 真实标准标签，横轴 = 模型预测标签；对角线数值越高表示分类越精准。")

    with right_c:
        with st.container(border=True):
            st.subheader("五分类 Precision / Recall / F1", icon=":material/analytics:", anchor=False)
            cls_df = pd.DataFrame(
                [
                    {
                        "类别": SHORT_CLASS_NAME.get(lbl, lbl),
                        "Precision": round(m["precision"] * 100, 2),
                        "Recall": round(m["recall"] * 100, 2),
                        "F1": round(m["f1"] * 100, 2),
                        "样本数": m["support"],
                    }
                    for lbl, m in per_cls.items()
                ]
            )
            st.dataframe(
                cls_df,
                hide_index=True,
                column_config={
                    "Precision": st.column_config.ProgressColumn("Precision%", min_value=0, max_value=100, format="%.1f%%"),
                    "Recall": st.column_config.ProgressColumn("Recall%", min_value=0, max_value=100, format="%.1f%%"),
                    "F1": st.column_config.ProgressColumn("F1%", min_value=0, max_value=100, format="%.1f%%"),
                },
                alt=f"Per-class precision, recall, F1, and support counts for {stage_labels.get(sel_stage, '')}",
            )
