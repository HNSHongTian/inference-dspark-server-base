# Xing4 29B · MTP + DSpark 混合推理与评测

本文对应 `inference-dspark_repo_cp` 工作区，基线为 `inference-dspark_repo_server_base`。命令从服务器上包含 `vllm/`、`vllm-ascend/` 和 `tools/` 的根目录执行。下文使用 TP16、DP1、PP1、Ascend V2、eager 和 greedy。

**每轮仍提交 7 个候选。** 已确定的 Anchor 保持不变，原生 MTP 预测第 1 个候选，DSpark 使用这个预测作为 Markov 前驱，递推后 6 个候选。主模型统一验证。整个方案复用已训练的两套权重，无需续训。

- 已有 `bench_smoke/config.json` 时，可直接执行第 2 节的启动脚本。
- 只比较原生 DSpark 与混合推理时，直接执行第 3 节。离线评测自行加载模型，无需 HTTP 服务。同一组 NPU 上请先停止在线服务。
- 第 4 节按仓库相对路径列出适配文件。仅复制测试脚本不足以启用混合推理。

## 1. 一轮推理如何执行

```mermaid
flowchart TD
    A["主模型已确认前缀，末尾为 Anchor A，位置 t"] --> B["原生 MTP 单步预测 M1"]
    A --> C["DSpark 输入 A 和 6 个 MASK，读取 5 层辅助隐藏状态"]
    C --> D["一次 Backbone 前向得到 7 行基础 logits"]
    B --> E["第 1 个候选 y1 = M1"]
    D --> F["从第 2 行开始，基础 logits 加上前驱 Token 的 Markov 偏置"]
    E --> F
    F --> G["依次生成 y2 到 y7，拼成 7 个候选"]
    G --> H["主模型一次验证，按位置取 greedy 预测"]
    H --> I{"7 个候选都接受？"}
    I -->|否| J["输出连续接受前缀及首个拒绝处的主模型替换 Token"]
    I -->|是| K["输出 7 个候选及 1 个主模型 bonus Token"]
    J --> L["更新有效序列和 KV 状态"]
    K --> L
    L --> M{"遇到停止条件？"}
    M -->|否| A
    M -->|是| N["返回生成结果"]
```

图中两条输入分支表示数据依赖。当前实现先调用 MTP，再调用 DSpark，未实现两次前向的并发执行。在线时不需要开启 Trace。

| 项目 | 本次 B7 配置 |
|---|---|
| 主模型 | `Xing4_0ForCausalLM`，40 层，单层原生 MTP，`hc_mult=4` |
| MTP 输入 | 取收缩后的 3584 维隐藏状态，不能额外乘 4 |
| DSpark | 5 层 GQA，SWA 2048，辅助层 1、10、19、28、37，MASK ID 139 |
| Query | `sample_from_anchor=true`，输入为 Anchor + 6 个 MASK，位置 t 到 t+6 |
| 候选 | 采样索引 0 到 6，预测位置 t+1 到 t+7。索引 0 的预测由 MTP 接管 |
| Markov | `vanilla`，后 6 次的前驱依次是 M1、y2、y3、y4、y5、y6 |
| Attention 与 KV | MTP 注册到第 40 层，DSpark 注册到第 41–45 层，均从 0 编号。调度器管理物理块，DSpark 使用独立的 Query slot 缓冲区 |

**为什么不能最后只改输出第 0 列？** 当 MTP 与 DSpark 首预测不同时，第二位置的 Markov 偏置必须使用 MTP 的预测，后面各位置也可能改变。若首预测相同，在同一份基础 logits 下，两条 greedy 候选链应完全一致。

## 2. 启动在线 vLLM 服务

### 2.1 共用环境

在已经安装匹配版本的 CANN、TorchNPU、vLLM 和 vLLM-Ascend 的容器内执行。请将 `ROOT` 改成部署了这份代码的目录。

```bash
export ROOT=/hpfs/huawei-2607/xiaoyf/code/vllm-default-2
cd "$ROOT"
export T="$ROOT/tools/mtp1_dspark6_29b"
export PYTHONPATH="$ROOT/vllm:$ROOT/vllm-ascend:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
python3 "$T/install.py"
```

`install.py` 只检查源码接口。若出现 `Hybrid V2 source checks passed`，可继续启动。以下两种启动方式任选一种。

### 2.2 方式 A · 复用离线评测的模型路径

```bash
python3 "$T/serve_xing4_hybrid.py" --config "$ROOT/bench_smoke/config.json" --dry-run

python3 "$T/serve_xing4_hybrid.py" \
  --config "$ROOT/bench_smoke/config.json" \
  --host 127.0.0.1 --port 8000 --name xing4-hybrid
```

这里的配置文件由批量评测脚本生成。首次运行还没有该文件时，用方式 B。前台服务使用 Ctrl+C 停止。默认仅监听本机，跨机访问时可改用指定业务网卡 IP，并配置访问控制。

### 2.3 方式 B · 直接传递服务参数

替换 `DRAFT` 为含有 `config.json` 和草稿权重的目录。主模型目录须含原生 MTP 权重。

```bash
export MODEL=/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf
export DRAFT=/path/to/dspark_b7_checkpoint

python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name xing4-hybrid --host 127.0.0.1 --port 8000 \
  --trust-remote-code --tensor-parallel-size 16 \
  --data-parallel-size 1 --pipeline-parallel-size 1 \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 --seed 42 \
  --enforce-eager --enable-chunked-prefill --no-enable-prefix-caching \
  --speculative-config "{
    \"method\":\"dspark\",\"model\":\"$DRAFT\",
    \"num_speculative_tokens\":7,\"draft_sample_method\":\"greedy\",
    \"rejection_sample_method\":\"standard\"}" \
  --additional-config '{
    "enable_cpu_binding":true,"enable_dsa_cp":false,
    "mtp1_dspark6":{},"dspark_aligned_greedy":true}'
```

| 开关 | 作用 |
|---|---|
| `mtp1_dspark6` | 该键存在即进入混合分支。切回原生 DSpark 时删除整个键，不能写成 `false` |
| `dspark_aligned_greedy` | 在标准 greedy 验证下使用普通采样器求各位置预测，再按连续匹配长度输出。原生与混合对照都应保留此开关 |
| `--enforce-eager` | 当前混合路径要求 eager、PP1，禁用 EPLB 和 PD 分离。固定 Anchor Trace 还要求 DP1 和单请求 |

仅在整批请求均为 `temperature=0`、不传概率草稿 logits、未使用 FP64 Gumbel 等条件下启用 Aligned Greedy。混合温度批次会回退，不能据此判断非零温度的采样正确性。当前方案不使用 Confidence Head 选路。

### 2.4 检查服务与首个请求

另开一个终端执行以下命令。请求中明确传入 `temperature=0`。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"xing4-hybrid","messages":[{"role":"user","content":"解方程 3x+7=52，并验算。"}],"temperature":0,"max_tokens":128}'
curl --noproxy '*' -fsS http://127.0.0.1:8000/metrics | grep 'vllm:spec_decode'
```

服务启动时查找 `MTP1+DSpark6 loaded`，请求后查找 `MTP1+DSpark6 active` 和 `DSpark aligned greedy active`。只看到模型列表或投机指标不能证明首位置来源。若日志被过滤，可用离线八阶段测试核对 Markov 前驱及实际采样器调用。在线验收仍需在目标 NPU 上完成。

## 3. run_bench_mtp_dspark.sh 简要测试

先执行 2.1 的环境配置。替换以下两个路径。默认文件名是 `math500.jsonl`、`gsm8k.jsonl`、`aime25.jsonl`、`mtbench.jsonl`、`humaneval.jsonl`。如果只有部分数据集，修改 Shell 中的 `datasets=(...)` 列表，或按 3.2 准备数据。

### 3.1 每个数据集试跑 5 条

```bash
export DRAFT=/path/to/dspark_b7_checkpoint
export DATA_DIR=/path/to/benchmark
export OUT="$ROOT/bench_smoke_$(date +%Y%m%d_%H%M%S)"
LIMIT=5 TOKENS=128 BATCH=1 REPEAT=1 bash "$T/run_bench_mtp_dspark.sh"
```

默认使用 29B 主模型，设置 `MODEL` 可覆盖。新任务必须使用新目录。只检查模板时追加 `--prepare-only`，检查完再通过同一个 `OUT` 续跑。

### 3.2 GSM8K、Math500 各取文件前 100 条

`LIMIT=100` 使用固定种子的随机抽样。若要求严格按源 JSONL 顺序取前 100 行，先截取文件，再通过以下命令直接调用同一个 Python 评测入口。假设每行一条有效 JSON，超长样本会跳过，不会从第 101 行起补齐。

```bash
SUBSET=$(mktemp -d "$ROOT/first100.XXXXXX")
head -n 100 "$DATA_DIR/gsm8k.jsonl" > "$SUBSET/gsm8k.jsonl"
head -n 100 "$DATA_DIR/math500.jsonl" > "$SUBSET/math500.jsonl"
export MODEL=/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf
export OUT="$SUBSET/results"
python3 "$T/bench_mtp_dspark.py" --model "$MODEL" --draft "$DRAFT" \
  --data "gsm8k=$SUBSET/gsm8k.jsonl" --data "math500=$SUBSET/math500.jsonl" \
  --limit 0 --tokens 512 --batch 1 --repeat 2 --thinking true --tp 16 \
  --extra '{"enable_cpu_binding":true,"enable_dsa_cp":false}' --out "$OUT"
```

`prompt` 字符串默认已格式化，直接编码。原始问题装在 `prompt` 中时，加 `--format gsm8k=chat:prompt --format math500=chat:prompt`。标准 `question`、`problem` 或 `messages` 字段自动套主模型模板。`turns` 默认只取首轮。默认固定生成长度，需自然结束时追加 `--respect-eos`。

### 3.3 续跑及结果判断

```bash
# OUT 必须指向原结果目录，不能只传 --resume
OUT="$OUT" bash "$T/run_bench_mtp_dspark.sh" --resume
cat "$OUT/summary.json"
```

续跑复用 `config.json` 和已完成阶段的 `*.done.json`，从未完成的阶段重新执行。要改变模型、数据或生成参数，请另建输出目录。

| 阶段 | 验证内容 | 结果 |
|---|---|---|
| target | 纯主模型参考序列 | `target_*.jsonl` |
| dspark / hybrid | 预热后关闭 Trace，分别计时并与参考序列比对 | `dspark_*.jsonl`、`hybrid_*.jsonl` |
| paired | 在混合路径访问的同一 Anchor 上重放原生和混合候选，排除末尾不足 7 个参考 Token 的窗口 | `paired_*.jsonl` |
| 汇总 | 按数据集统计结果，检查回退和输出差异 | `summary.csv`、`summary.json`、`rpc_*.json` |

先确认 `status=OK` 与各 `*_mismatch=0`。固定 Anchor 的 `AL = 1 + 平均连续接受候选数`，`delta_AL` 为混合减原生。`pos0_gain_pp` 表示首位置提升百分点。`throughput_gain_pct` 按两组实际生成吞吐计算，包含 Prefill 和 Decode，不含加载、预热和 Trace。判断加速应以吞吐和时延为准。样本不足时置信区间为空。

## 4. 适配文件清单

路径相对 `repo_cp` 根目录。清单按两份工作目录的实际内容整理，包含推理、验证和运维工具。新文件可能尚未被 Git 跟踪，部署时需一并复制。

### 4.1 推理运行时

| 文件路径 | 适配点 | 适配原因 |
|---|---|---|
| `vllm/vllm/model_executor/models/qwen3_dspark.py` | 混合模式下 DSpark 注册层号整体加一，保留局部权重键 | 给原生 MTP 留出层号，避免 Attention 注册覆盖 |
| `vllm/vllm/v1/worker/gpu/spec_decode/speculator.py` | 按架构确定 MTP 输入缓冲宽度 | Xing4 mHC 已收缩，其他架构可能传入未收缩残差 |
| `vllm-ascend/vllm_ascend/patch/platform/patch_speculative_config.py` | 识别 Xing4 原生 MTP，统一两个 Anchor 标志并校验冲突 | 避免错误架构和首位置偏移 |
| `vllm-ascend/vllm_ascend/worker/v2/model_runner.py` | 加载完成后按开关安装 Aligned Greedy | 对原生和混合 DSpark 使用同一验证策略 |
| `vllm-ascend/vllm_ascend/worker/v2/spec_decode/__init__.py` | 按 additional_config 选择混合 Speculator | 保留原生 DSpark 服务入口和默认行为 |
| `vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp/speculator.py` | 记录 MTP 架构、预测层数和实际输入宽度 | 核实载入了正确的 MTP 和 mHC 输入 |
| `vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark/speculator.py` | 记录首轮 Anchor、MASK、Query 和预测位置快照 | 逐卡检查输入布局和候选偏移 |
| `vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py` | 加载两个草稿模型，分离 slot 缓冲，MTP 接管首候选并参与后续 Markov 递推 | 沿用 DSpark 候选总数，防止 KV 写入冲突，支持同 Anchor 对照 |
| `vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark_aligned.py` | 按请求边界比较 greedy 预测和草稿前缀，记录调用及回退次数 | 绕开曾出现跨 Rank 输出差异的原生验证路径，支持变长候选 |

### 4.2 启动、评测和诊断

| 文件路径 | 适配点 | 适配原因 |
|---|---|---|
| `tools/mtp1_dspark6_29b/serve_xing4_hybrid.py` | 从评测配置构造在线 CLI 参数 | 复用模型路径和 TP、显存配置，支持 dry-run |
| `tools/mtp1_dspark6_29b/run_bench_mtp_dspark.sh` | 设置设备、数据集、评测参数和续跑入口 | 统一批量对照的启动方式 |
| `tools/mtp1_dspark6_29b/bench_mtp_dspark.py` | 分四阶段执行，按请求隔离 Trace，检查 RPC 和输出，汇总增益 | 将接受质量与实际计时分开，避免跨请求混入记录 |
| `tools/mtp1_dspark6_29b/run_e2e.sh` | 设置八阶段测试环境和输出目录 | 简化单请求联调 |
| `tools/mtp1_dspark6_29b/e2e.py` | 逐步校验配置、宽度、布局、Attention、混合前向、KV、Markov、固定 Anchor | 定位首次失败阶段，保留严格输出校验 |
| `tools/mtp1_dspark6_29b/probe.py` | 单模式生成、Worker RPC 和配对评分 | 收集各 Rank 的真实运行状态 |
| `tools/mtp1_dspark6_29b/install.py` | 静态检查源码接口和注册入口 | 在加载大模型前发现版本不匹配 |
| `tools/mtp1_dspark6_29b/recheck_aligned.py` | 复用 TP16 B7 测试参数并比较调用计数 | 确认实际执行了替代验证路径且未回退 |
| `tools/mtp1_dspark6_29b/resume_hybrid.py` | 复查已有结果，仅重跑混合模式 | 节省重复加载开销 |
| `tools/mtp1_dspark6_29b/step3_ab.py` | 比较 native、shadow 和 aligned | 隔离原生拒绝采样异常 |
| `tools/mtp1_dspark6_29b/diagnose_greedy.py` | 对比分叉位置并支持带 logprobs 重放 | 观察候选差距和复现性 |
| `tools/mtp1_dspark6_29b/trace_dspark.py` | 记录单请求逐轮验证过程 | 核对输入、输出和拒绝位置 |
| `tools/mtp1_dspark6_29b/trace_dspark_v2.py` | 增加分块统计和验证内核中间结果快照 | 进一步定位采样阶段出现的差异 |
| `tools/mtp1_dspark6_29b/analyze_step8.py` | 仅对完全相同的公共前缀做诊断评分 | 避免用分叉后的不同上下文计算收益 |
| `tools/mtp1_dspark6_29b/README.md` | 说明八阶段复现流程和限制 | 便于运维排障和结果解释 |

### 4.3 回归测试

| 文件路径 | 适配点 | 适配原因 |
|---|---|---|
| `vllm-ascend/tests/ut/patch/platform/test_patch_speculative_config_dspark.py` | 覆盖 Anchor 标志组合及异常配置 | 防止转换语义反转 |
| `vllm-ascend/tests/ut/patch/platform/test_xing4_mtp.py` | 检查 Xing4 MTP 和 DeepSeek V4 的宽度分支 | 避免影响其他模型 |
| `tools/mtp1_dspark6_29b/test_hybrid.py` | 候选递推、词表映射、KV 归属 | 确保首位置替换与后续前驱一致 |
| `tools/mtp1_dspark6_29b/test_anchor_layout.py` | 两种布局的索引与位置 | 防止 Anchor 偏移一位 |
| `tools/mtp1_dspark6_29b/test_e2e.py` | 模拟八阶段成功与失败 | 避免误报通过 |
| `tools/mtp1_dspark6_29b/test_step3_ab.py` | 接受前缀、并列值与错误 Token | 校验采样诊断逻辑 |
| `tools/mtp1_dspark6_29b/test_aligned_greedy.py` | 变长批次、首拒绝、全接受和回退 | 防止跨请求读取 |
| `tools/mtp1_dspark6_29b/test_aligned_rpc.py` | 逐卡计数增量和异常回退 | 避免依赖 INFO 日志 |
| `tools/mtp1_dspark6_29b/test_bench_mtp_dspark.py` | 批量流程、模板、分叉和 Trace 隔离 | 保护统计口径及请求边界 |

