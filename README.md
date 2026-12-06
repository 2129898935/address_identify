# 杭州市运单地址规范化与后训练（Address Normalization & Post-Training）

面向百万级快递运单场景的中文地址规范化、风控拦截与大模型后训练项目（基于杭州市 `330100` 真实运单数据，388,290 条样本）。

## 项目简介

传统基于正则规则的地址清洗方案在真实物流场景中存在五大痛点：
1. **暴力删词毁址**：误删含数字/量词的商铺名与特殊门牌（如 `黑8台球`、`包子店`、`116-122号`）；
2. **备注与隐私剥离失真**：配送指令、驿站尾缀、脱敏手机号/收件人混杂，易发生语义反转（如 `丰巢拒收请送上门` 被误改）；
3. **刷单假地址难识别**：同门牌跨多街道异常、随机造假小区集群、物理楼层/栋数越界；
4. **模糊残缺单漏放**：仅到街道/镇级、`不详乡镇` 等不可派送地址；
5. **行政区划旧称残留**：如 `江干区`、`下城区`、`余杭区临平街道`、`萧山区前进街道`、`旧镇改街道` 等。

本项目采用 **“本地确定性清洗与群体风控（Stage 1）+ 本地地理知识库检索（Stage 2）+ 垂域小模型后训练（Stage 3: Qwen3-4B SFT → DPO → GRPO）+ L3 Tool-Agent 消歧”** 的分层漏斗架构，将非结构化运单地址解析为严格合规的 **8 字段 JSON** 及 **5 类有效性标签（`validity_label`）**。

## 统一输出 Schema

```json
{
  "admin_norm": {
    "province": "浙江省",
    "city": "杭州市",
    "district": "钱塘区",
    "township": "下沙街道"
  },
  "pure_address": "浙江省杭州市钱塘区下沙街道6号大街20号黑8台球俱乐部",
  "canonical_aoi": "黑8台球俱乐部",
  "detail_room": "",
  "extracted_station": "",
  "extracted_instruction": "丰巢拒收请送上门",
  "extracted_pii": "13900001234",
  "validity_label": "VALID_DELIVERABLE"
}
```

`validity_label` 枚举：`VALID_DELIVERABLE` | `FUZZY_MISSING_DETAIL` | `FAKE_BRUSHING_SUSPECT` | `NON_ADDRESS_NOTE` | `ADMIN_CONFLICT`。

## 项目结构

```text
address_identify/
├── data/
│   ├── gazetteer/          # 杭州 2026 四级行政区划树、区划别名映射契约、AOI 种子库与 TF-IDF 索引
│   ├── interim/            # Stage 1 现网缺陷审计报告 (hz_v1_audit_report.json)
│   ├── datasets/           # 严格脱敏与防泄漏切分的 SFT / DPO / GRPO / Agent 数据集
│   └── eval/               # 1,200 条分层黄金评测集 (hz_golden_eval_1200.jsonl)
├── scripts/
│   ├── common.py                       # 公共 Schema (Pydantic) 与杭州行政区划升级引擎
│   ├── 00_explore_raw.py               # 原始底表探索脚本
│   ├── 01_audit_and_stage1.py          # 数据体检、群体反刷单与非破坏性预标
│   ├── 02_build_gazetteer.py           # 构建本地地理知识底座
│   ├── 03_build_datasets.py            # 保结构脱敏、按路号防泄漏切分与 5 份数据集构建
│   ├── 03b_distill_teacher_labels.py   # 教师模型标签蒸馏与精标脚本
│   ├── 03c_sync_teacher_to_all.py      # 教师标签跨数据集同步脚本
│   ├── 04_eval_benchmark.py            # 自动化多维度定量评测引擎
│   └── verify_datasets.py              # 数据集完整性与防泄漏核验脚本
├── notebooks/
│   ├── colab_01_sft_unsloth.ipynb      # 阶段 1：Qwen3-4B Unsloth SFT 微调
│   ├── colab_02_dpo_unsloth.ipynb      # 阶段 2：DPO 偏好对齐（防删词毁址与语义反转）
│   ├── colab_03_grpo_rlvr.ipynb        # 阶段 3：GRPO 5 维可验证奖励强化学习 (RLVR)
│   └── colab_04_vllm_batch_infer.ipynb # 阶段 4：黄金集批量推理与 vLLM 吞吐压测
├── outputs/
│   ├── preds/              # 各阶段模型在 1,200 黄金评测集上的预测输出
│   └── reports/            # 自动化评测指标与混淆矩阵 JSON 报告
└── requirements.txt        # 本地 CPU 处理与评测依赖
```

## 快速开始

### 1. 安装本地依赖

```bash
uv venv .venv
uv pip install -r requirements.txt
```

### 2. 运行自动化评测（1,200 条黄金集）

```bash
# 评测现网 V1 规则基线 (Baseline-0)
python scripts/04_eval_benchmark.py --golden data/eval/hz_golden_eval_1200.jsonl --baseline-v1 --name baseline_0_v1_rules

# 评测模型预测文件
python scripts/04_eval_benchmark.py \
  --golden data/eval/hz_golden_eval_1200.jsonl \
  --pred outputs/preds/pred_exp1_qwen3_4b_sft_on_golden1200.jsonl \
  --name exp1_qwen3_4b_sft
```

## 当前消融实验进展（1,200 条黄金集）

| 核心指标 | `Baseline-0`<br>现网 V1 规则 | `Baseline-1`<br>原生 Qwen3-4B | `Exp-1`<br>Qwen3-4B SFT | `Exp-2`<br>**Qwen3-4B SFT + DPO-v2** | `Exp-3`<br>SFT + DPO + GRPO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JSON Schema 合法率** | 100.0% | 0.0% | **100.0%** | **100.0%** | TBD |
| **纯地址精确匹配 (EM)** | 54.75% | 42.25% | **85.67%** | 84.50% | TBD |
| **门牌数字零篡改率** | 95.42% | 94.42% | **98.25%** | 97.75% | TBD |
| **商铺/门牌保真率** | 72.00% | 51.00% | **92.50%** | 92.00% | TBD |
| **刷单拦截 Precision / Recall** | 0% / 0% | 0% / 0% | 95.24% / 20.51% | **75.00% / 44.62%** | TBD |
| **刷单拦截 F1** | 0.0% | 0.0% | 33.76% | **55.95%** | TBD |
| **光杆/模糊单拒识 F1** | 22.58% | 1.13% | **98.00%** | 97.33% | TBD |
| **旧区划修复精确率** | 16.67% | 0.0% | **89.33%** | 84.67% | TBD |
| **同地异名 AOI 归一率** | 0.0% | 0.0% | **93.00%** | 92.50% | TBD |
| **正常单误改率 (FCR ↓)** | 31.31% | 44.44% | **10.10%** | 13.13% | TBD |
| **五分类 Macro-F1** | 0.2250 | 0.1915 | 0.5840 | **0.6033** | TBD |
