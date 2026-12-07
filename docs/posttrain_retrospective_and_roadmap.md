# 课题二（百万级杭州运单地址规范化与后训练）工程复盘与模型提分路线图

> **日期**：2026-12-07  
> **范围**：Stage 3 (`Exp-3 GRPO`) 调优与验收、Stage 4 (`Exp-4` 全链路漏斗)、Stage 5（38.8 万 CPU + Colab T4 双层压测、Streamlit 质检台重塑、Windows 无独显本地离线 GGUF 部署）

---

## 一、核心交付成果总览

### 1. 五阶段定量演进总榜（`hz_golden_eval_1200.jsonl`，1,200 条零泄漏黄金评测集）

| 指标 | Baseline-0 (V1规则) | Exp-1 (SFT) | Exp-2b (DPO-v2) | Exp-3 (GRPO) | **Exp-4 (全链路漏斗)** | 全程净提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **JSON Schema 合规率** | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** | 保持 100% |
| **Pure Address Exact Match** | 54.75% | 85.67% | 84.50% | 85.42% | **86.00%** | **+31.25pp** |
| **商铺/数字实体保护率** | 72.00% | 92.50% | 92.00% | **93.00%** | 92.50% | **+20.50pp** |
| **核心数字守恒率** | 95.42% | **98.25%** | 97.75% | 97.75% | 97.75% | +2.33pp |
| **刷单 Precision / Recall** | 0.0 / 0.0% | 95.2 / 20.5% | 75.0 / 44.6% | 73.9 / 61.0% | **81.66% / 95.90%** | **Recall +95.9pp** |
| **刷单 F1** | 0.00% | 33.76% | 55.95% | 66.85% | **88.21%** | **+88.21pp** |
| **模糊缺项 F1** | 22.58% | **98.00%** | 97.33% | 97.66% | 97.66% | +75.08pp |
| **老旧区划修复 Exact** | 16.67% | 89.33% | 84.67% | 90.00% | **90.67%** | **+74.00pp** |
| **AOI 标准化 Exact** | — | 93.00% | 92.50% | **95.00%** | **95.00%** | — |
| **干净地址误改率 FCR（越低越好）** | 31.31% | **10.10%** | 13.13% | 14.14% | **13.13%** | **-18.18pp** |
| **5 类 Macro-F1** | 0.2250 | 0.5840 | 0.6033 | 0.7064 | **0.8963** | **+67.13pp** |

- **`Exp-4` 五分类逐类 F1 全部突破 0.81+**：`VALID_DELIVERABLE` `0.9658`、`FUZZY_MISSING_DETAIL` `0.9766`、`FAKE_BRUSHING_SUSPECT` `0.8821`（**0 条漏放至正常派送**）、`NON_ADDRESS_NOTE` `0.8462`（Recall `100%`）、`ADMIN_CONFLICT` `0.8108`。

### 2. 双层真实吞吐与百万运单算力成本

| 压测层级 | 硬件环境 | 实测规模 | 实测吞吐 | 延迟 / 显存 | 百万运单推演 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1/2 规则与区划护栏** | 本地单核 Python CPU | 388,290 条全量 | **`24,093 req/s`**（10万切片 `70,674 req/s`） | P99 `41.5 μs` | CPU 分流 **88.8%**，仅 **11.2%** 疑难单进 GPU |
| **Stage 3 GRPO GPU 推理** | Colab 单卡 Tesla T4 | 2,032 次请求（BS=16 跑满 1,200 条） | **`1.57 req/s`**（`211.9 tok/s`） | 均摊 `637.2 ms/req`，峰值显存 `4.76 GB`，JSON `100%` | 纯 LLM：`176.9 GPU·h`（**¥442.32**）<br/>**Exp-4 漏斗**（16.47% 路由）：`29.1 GPU·h`（**¥72.85，直降 83.5%**） |
| **本地无独显离线推理** | i7-12700 (20线程) + 32 GB RAM | `Qwen3-4B-Q4_K_M.gguf` + `grpo_final_lora.gguf` | 本地免网直出 | 加载 `1.97s`，单条实测输出完整 8 字段 JSON | 彻底摆脱海外网络，随时本机演示 |

---

## 二、实战踩坑记录、根因分析与解决效果

### 坑 1：GRPO 奖励函数非对称惩罚 & 行政区划弱校验
- **现象**：初版 GRPO 奖励脚本对「异常漏放为正常」罚 `-1.5`，但对「正常误杀为异常」罚 `0`，存在诱导模型盲目拒单/抬高 FCR 的风险；区划校验也未精确核对 2026 区划树。
- **解法**（[colab_03_grpo_rlvr.ipynb](file:///d:/Python/PythonProject/2.address_identify/notebooks/colab_03_grpo_rlvr.ipynb)）：
  - 改为**对称惩罚**（异常→正常 `-0.8`，正常→异常 `-0.8`，跨异常误判 `-0.3`，完全匹配 `+0.25`）；
  - 接入 `hz_admin_tree_2026.json` 精确匹配 `district + township`（全对 `+0.15`、仅区对 `+0.05`、错区/未升级 `-0.2`）。
- **效果**：`Exp-3 GRPO` 5 类 Macro-F1 较 DPO-v2 暴涨 **`+10.31pp`**（`0.6033 → 0.7064`），`ADMIN_CONFLICT` F1 翻倍（`0.4082 → 0.8108`），老旧区划修复升至 `90.00%`。

### 坑 2：Colab 仅能连上免费 T4（15 GB VRAM）跑 GRPO 易 OOM / 截断
- **现象**：GRPO 需要同 Prompt 多采样（`num_generations=4`），显存压力远大于 SFT/DPO；若 `max_completion_length` 设短会截断 8 字段 JSON。
- **解法**：实测 DPO-v2 最大输出约 185 tokens，精细压紧 `max_seq_length=640`（`384 + 256`），启用 `PatchFastRL("GRPO", FastLanguageModel)`、`paged_adamw_8bit`、`per_device_train_batch_size=4, num_generations=4, grad_accum=2, max_steps=250, save_steps=25`。
- **效果**：在 T4 上约 **45 分钟**稳跑 250 步（2,000 次 rollout），全程 **`clipped_ratio=0.0000`**（0 截断）、**`kl` 稳定在 `0.33~0.44`** 无漂移，Reward 从 `0.61` 爬升至 `0.78`。

### 坑 3：`Exp-4` 跨市冲突护栏清空 `admin_norm` 导致老旧区划指标轻微回退
- **现象**：初版 [04b_eval_exp4_full_funnel.py](file:///d:/Python/PythonProject/2.address_identify/scripts/04b_eval_exp4_full_funnel.py) 在命中跨市冲突（如 `宁波市/台州市 + 杭州市`）时，把 `admin_norm` 全部置空，导致 `legacy_admin_exact_rate` 反而比 GRPO 降了 `1.33pp`（`90.00% → 88.67%`）。
- **解法**：通过差异脚本快速定位到 6 条受影响样本；跨市冲突分支仅修正 `validity_label = "ADMIN_CONFLICT"`，保留模型已提取的 `admin_norm`。
- **效果**：`legacy_admin_exact_rate` 反超 GRPO 升至 **`90.67%`**（历史新高），同时 `Pure Address EM` 刷新纪录至 **`86.00%`**。

### 坑 4：Streamlit 质检台切换筛选条件后下拉框显示旧状态（`命中 32 条` vs `[1/31]`）
- **现象**：[05_review_ui.py](file:///d:/Python/PythonProject/2.address_identify/scripts/05_review_ui.py) 最初给 `st.selectbox` 传入 `range(len(filtered))` 和固定 `key="jump_select"`，筛选集变化后 `0` 仍在合法索引内，Streamlit 复用了旧缓存显示文本。
- **解法**：增加筛选条件签名 `filter_sig` 变化时自动将 `case_cursor` 归零，并将下拉选项改为含当前总数的唯一字符串列表 + `on_change` / `on_click` 回调严格同步 `st.session_state["jump_select"]`。
- **效果**：通过 Agent API 连续切换全部筛选集验证，标题计数与下拉框选中项 100% 实时对齐。

### 坑 5：Unsloth 对 NF4 4-bit 基座拒绝执行 `save_pretrained_gguf` 合并
- **现象**：`final_lora` 的 `adapter_config.json` 指向 NF4 4-bit 基座，新版 Unsloth 在 `save_pretrained_gguf` 内部强制要求 16-bit 基座，即便传入 `save_method="forced_merged_4bit"` 仍抛 `RuntimeError`；后续改用 16-bit 合并又因残留显存触发 `accelerate` 的 `offload_dir` 报错，且海外 Google Drive 下载 2.5 GB 大文件极易断流。
- **解法**：彻底绕开 Colab 大文件导出与海外下载——只从 Drive 下载 **132 MB** 的 `final_lora`；本地编写纯 Python 无 PyTorch 依赖的 [07b_convert_lora_to_gguf.py](file:///d:/Python/PythonProject/2.address_identify/scripts/07b_convert_lora_to_gguf.py) **1 秒**转成 `63.0 MB` 的 `grpo_final_lora.gguf`；基座直接从国内魔搭拉取官方 `Qwen3-4B-Q4_K_M.gguf` 并由 `llama-cpp-python` 原生 `lora_path=` 挂载运行。
- **效果**：省去 20+ GB 中间 FP16 合并磁盘开销，完全摆脱 Google 网络依赖。

### 坑 6：魔搭单线程下载 2.5 GB 基座仅 `600 KB/s`
- **现象**：`modelscope.snapshot_download` 默认单连接速度约 `600~800 KB/s`，预计耗时 50 分钟。
- **解法**：编写 12 线程 HTTP Range 分片并发下载脚本（用 `Range: bytes=0-0` 解析真实 CDN 跳转地址与 `Content-Range` 总字节数，16 MB 分片并发写盘 + 失败自动重试）。
- **效果**：下载速度飙升至 **`25.28 MB/s`**（提速 **30 倍+**），2.33 GB 仅用 **94.2 秒**完成。

### 坑 7：Windows 本地 `llama-cpp-python` 与官方 `llama-server.exe` 双双报 `0xC0000005` 空指针崩溃
- **现象**：更换多个 `llama-cpp-python` 版本甚至下载官方 `llama-server.exe --version` 均在初始化阶段直接退出（`RC=3221225477` / `access violation reading 0x0000000000000000`）。
- **根因**：排查 `C:\Windows\System32\msvcp140.dll` 发现版本为 **`14.31.30919.0`**（2022 老版本），触发了 VS 2022 17.10+ 编译产物在旧版 `msvcp140.dll` 上调用 `std::mutex` 的已知 ABI 崩溃。
- **解法**：安装微软官方最新版 Visual C++ 运行库（`vc_redist.x64.exe`，10 秒完成）。
- **效果**：立即根治，`Qwen3-4B-Q4_K_M.gguf + grpo_final_lora.gguf` 在本机 i7-12700 上 **1.97 秒**完成加载并稳定推理。

### 坑 8：GGUF 量化模型偶发尾部多输出 1 个 `}` 导致 `json.loads` 报错
- **现象**：实机测试中模型输出合法 8 字段 JSON 末尾偶发多跟 1 个 `}`（`Extra data`）。
- **解法**：在 [07_local_demo_app.py](file:///d:/Python/PythonProject/2.address_identify/scripts/07_local_demo_app.py) 的 `infer_gguf()` 中增加 `json.JSONDecoder().raw_decode()` 容错解析。
- **效果**：在保持 Pydantic v2 严格 8 字段校验的前提下，彻底消除尾部多余字符引起的解析失败。

---

## 三、后续模型提分与工程进阶路线图

当前系统已达到 `Macro-F1 = 0.8963`、`刷单召回 = 95.90%`、`Pure EM = 86.00%`，如果要从 **“可验收”** 进一步冲刺 **“工业级极致（Macro-F1 ≥ 0.94, FCR < 5%, 数字守恒 ≥ 99.5%）”**，建议按优先级推进以下 5 项：

### 1. 压低干净地址误改率 FCR（`13.13% → < 3%`）
- **根因**：当前 `Exp-4` 评测时 1,200 条全部经过了 LLM，导致 Bucket 7 干净地址被模型偶发误改（如把已合规的区划乱改、去掉末尾“号”或误判为刷单）。
- **改进**：上线**保守型 Stage 2 快车道（Fast-Path）**——当运单同时满足「无 Stage 1 风险标 + 2026 标准区划 + 含明确门牌与楼栋/室号 + 无括号/备注/驿站/手机号」时直接跳过 LLM 原样输出，既可将 FCR 压至 `< 3%`，又直接兑现 88.8% CPU 算力节省。

### 2. 提升刷单精确率（`81.66% → ≥ 92%`）与 `NON_ADDRESS_NOTE` 模型原生识别力
- **根因**：GRPO 仍有 42 条刷单误报（如公路里程碑地址 `淳开线7KM100米处` 被误判刷单），且 GRPO 训练池中 `NON_ADDRESS_NOTE` 样本为 0，目前全靠 Stage 1 正则兜底。
- **改进**：
  - 使用 [05_review_ui.py](file:///d:/Python/PythonProject/2.address_identify/scripts/05_review_ui.py) 人工复核这 42 条 FP 与漏检样本，导出 `hz_human_review_decisions.jsonl`；
  - 将“长公路/农村/特殊编号的合法地址”作为硬负样本、“含勿发/退货仓/空包等非地址备注”补入 200~300 条正样本，做一轮轻量 **DPO-v3 / GRPO-v2（100 步，T4 约 20 分钟）**。

### 3. 核心数字守恒率冲刺 `≥ 99.5%`（当前 `97.75%`）
- **根因**：残余 27 条数字不守恒多发生在超长复杂备注中（LLM 剥离备注时顺手误删了紧邻的楼层/房号数字，或漏删了备注里的无关编号）。
- **改进**：在 Stage 2 后置护栏增加**确定性数字守恒校验器**——比对 `input_address` 去掉手机号/分机号与 `extracted_instruction`/`extracted_station` 后的数字集合与 `pure_address` 数字集合，发现核心门牌/房号数字丢失时自动触发二次约束解码或回退人工复核队列。

### 4. 线上推理加速与成本再降 3~5 倍
- **当前**：Colab T4 使用 Unsloth 原生 `generate`（`BS=16` 实测 `1.57 req/s`，全链路百万单约 `¥72.85`）。
- **改进**：合并 FP16 权重后使用 **vLLM + AWQ/FP8 量化 + `--enable-prefix-caching`**（所有请求共享 ~160 tokens 的固定 `SYSTEM_PROMPT` KV Cache，配合 Continuous Batching），单卡 T4/L4 吞吐预计提升至 `6~12 req/s`，结合漏斗分流可将百万运单 GPU 算力成本压入 **`¥15 ~ ¥25`**。

### 5. 地名库反哺飞轮（课题一 ↔ 课题二闭环）
- 定期消费 [unknown_admin_signals.jsonl](file:///d:/Python/PythonProject/2.address_identify/data/gazetteer/unknown_admin_signals.jsonl) 中的高频未知镇街与新楼盘 AOI 信号，经人工确认后回写 `hz_admin_tree_2026.json` 与 `hz_aoi_catalog.jsonl`，实现无需重训模型即可持续修复新撤并区划与新交付小区。
