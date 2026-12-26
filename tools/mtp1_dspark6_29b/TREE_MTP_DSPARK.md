# Xing4 MTP + DSpark Verify-8

在已适配 MTP1 + DSpark6 的仓库根目录运行。默认不开树。树模式固定 Anchor 和第一个 MTP 候选，DSpark 在其下按累计路径对数概率选择 6 个节点。每个父节点用自己的目标词表 ID 计算 Markov 偏置，按深度读取原始 logits，在 Top64 内归一化。RoPE 使用节点深度，物理 KV 槽位按调度顺序分配。MLA 的 FIA 部分包含历史和 Anchor，FP32 合并时只加入可见的非根节点。首候选被拒时仅保留 Anchor 的 KV。按接受路径压紧 KV、输入和隐藏状态，最后一个主模型输出作为下一轮 Anchor。

## 服务器验证

~~~bash
git -c core.whitespace=cr-at-eol apply --check /tmp/tree_mtp_dspark.patch
git -c core.whitespace=cr-at-eol apply /tmp/tree_mtp_dspark.patch
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="$PWD/vllm:$PWD/vllm-ascend:${PYTHONPATH:-}"
vllm serve --help=all | grep enable-tree-mtp-dspark
~~~

输入目录需有 config.json、manifest.json 和 input_N.jsonl，使用已有 B7 评测准备目录即可。输出目录必须是新目录。首条测试命令固定输出 128 Token，输入目录的生成预算至少为 128。

~~~bash
SRC=./bench_long_128k_t2048
LIMIT=2 TOKENS=128 bash vllm-ascend/tests/e2e/run_tree_mtp_dspark.sh "$SRC" ./tree8_smoke
bash tools/mtp1_dspark6_29b/run_full_bench.sh "$SRC" --out ./tree8_full --enable-tree-mtp-dspark --fresh-target
~~~

冒烟测试分别运行 Target、线性混合、树混合，遇到逐 Token 差异以非零码结束。全量测试继承输入目录的 tokens、max_len 等参数，限定 BATCH=1。--skip-target 可省去独立主模型对照，此时无法验证主模型一致性。树模式不使用线性 paired 回放。对照 summary.json 的 hybrid_AL、tree_AL、delta_AL、各位置累计接受率、tok_s、ms_per_request 和 mismatch。tree_calls_N.json 记录各 rank 的调用计数。CPU 测试没有验证真实 NPU 上的 FIA LSE 布局、数值、TP 一致性和性能。

## 在线服务

设置 MODEL、DRAFT 和 TP 后使用以下命令。去掉 --enable-tree-mtp-dspark 即为原来的线性 MTP1 + DSpark6。保留 additional-config 内的混合模式开关。

~~~bash
vllm serve "$MODEL" --trust-remote-code --enforce-eager \
  --tensor-parallel-size "$TP" --max-num-seqs 1 --max-model-len 131072 \
  --max-num-batched-tokens 16384 --no-enable-prefix-caching \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"greedy\"}" \
  --additional-config '{"mtp1_dspark6":{},"dspark_aligned_greedy":true}' \
  --enable-tree-mtp-dspark
~~~

请求需显式传 temperature=0。仅支持 Xing4 非量化 MLA 验证、B7 anchor-first、vanilla Markov、标准 greedy、PP=CP=1。不要开启图模式、PD 分离、EPLB、惩罚项、结构化输出、min_tokens、logprobs 或线性 trace。发生错误时先检查 tree.log 中首个 worker 异常，保留源配置、summary.json、tree_calls 和 rpc 计数。
