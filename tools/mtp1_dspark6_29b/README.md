# Xing4-29B 的 MTP1 + DSpark6 验证

在安装了匹配版本的 CANN、TorchNPU、vLLM 和 vLLM-Ascend 的 Linux 机器运行。需要从当前仓库构建或以可编辑方式安装两套包，脚本将仓库源码放在 PYTHONPATH 前面。主模型目录须含原生 MTP 权重，草稿模型须为 使用 vanilla Markov 的 Qwen3 DSpark。无需额外启动 HTTP 服务。

## 运行

在仓库根目录设置两个实际 checkpoint 目录。输出目录须为新目录，默认使用时间戳和进程号。

```bash
export MODEL=/path/to/Xing4-29B
export DRAFT=/path/to/DSpark-B7
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
TP=16 TOKENS=128 MEMORY=0.85 bash tools/mtp1_dspark6_29b/run_e2e.sh
```

用 `--spec-tokens K` 指定与原生服务相同的候选数，默认 7。Anchor 保持原位，MTP 输出直接作为候选 0，候选 1 使用它计算 Markov 偏置，后续沿用逐位置递推。下文示例取 K=7。可传入 --prompt "..."、--extra '{}'。本测试使用原始文本，固定同一组 prompt IDs，greedy、忽略 EOS、最大上下文 4096，需给生成和投机留足空间。默认 TP=16，DP=PP=1，单请求，V2 eager。测试会依次在独立进程加载纯主模型、独立 MTP1、独立 DSpark7 和混合模型。启动成本包含四次权重加载。不要在有其他服务占用的卡上启动。

## 检查与产物

每步一个 step*.log。原始子进程输出在 source.log、override.log、target.log、mtp.log、dspark.log 和 hybrid.log 中。summary.json 记录 PASS、FAIL 或 SKIP。失败后流程退出码为非零。第 4 步启动混合进程，后续步骤复用同一次运行的证据。如果混合进程提前退出，查看 hybrid.log 的首个异常。

1. 调用注册后的 Ascend 配置转换，要求 deepseek_mtp、DeepSeekMTPModel 和 n_predict=1。
2. 检查运行时 hc_mult=4、MTP 输入宽度 3584，并比对独立 MTP 与主模型的输出。
3. 按原生布局检查 Anchor、MASK、采样索引和预测位置，并比对独立 DSpark 与主模型的输出。
4. 检查实际注册名。Xing4-29B 的 MTP 占用第 40 层，DSpark 从第 41 层起，checkpoint 内的局部参数名不变。
5. 逐卡对比原生和混合的首轮 Query、采样索引及预测位置，确认真实混合 forward、辅助层输入、每轮七个候选及多轮执行。
6. 验证各层 KV 绑定、独立 slot 缓冲区和逐轮写入索引。调度器统一分配及回收物理块，允许不同组共享内存池。
7. 核对 MTP 与 DSpark 的 Anchor ID 和位置，首个候选等于 MTP 输出，六次 Markov 输入等于候选的前六项。
8. 逐 token 对照纯主模型。在混合路径实际访问的相同 Anchor 和同一份 backbone logits 上，重放原始 DSpark7 与混合链。使用主模型的后七个 token 计算连续匹配长度，排除末尾不足七个参考 token 的轮次。

paired_metrics.json 中 AL = 1 + 平均连续匹配长度，pos 为累计接受率。rescued 和 regressed 分别统计混合链连续匹配更长和更短的轮次。delta_AL 为混合减原始。该指标只评价固定 Anchor 下的候选质量。诊断会同步设备、额外计算一条 Markov 链并保存 token IDs，不能作为性能测试。输出含原始 prompt 和 token IDs，请按数据权限保管。纯主模型与投机输出不一致时会严格报错，先区分数值误差与实现错误。

## 常规推理

原有 DSpark 的 speculative_config 保持 method=dspark、num_speculative_tokens=7、draft_sample_method=greedy。启用 V2 和 enforce_eager，向 additional_config 合并 {"mtp1_dspark6": {}}。不传此键保持原有路径。常规模式不记录逐轮 trace。不支持树投机、EPLB、PD 分离和图捕获。固定 Anchor 诊断仅支持单请求、DP=1。

## CPU 回归

```bash
VLLM_SRC="$PWD/vllm" python -m pytest -q tools/mtp1_dspark6_29b
```

这些测试使用模拟的设备与运行记录，不代替 Ascend 端到端运行。install.py 只检查当前源码接口，不修改已安装环境。

## 服务器基线诊断

默认遇到失败就停止。若独立 DSpark 的 Anchor 和长度检查通过，但逐 Token 比较失败，可向 run_e2e.sh 传入 `--continue-after-dspark-diff` 继续采集第 4–8 步证据。第 3 步仍记录 FAIL，最终退出码仍为 1。若混合路径与主模型输出不同，第 8 步失败且不生成固定 Anchor 评分。此选项不会跳过结构错误。

在仓库根目录运行 `VLLM_SRC="$PWD/vllm" python -m pytest -p no:cacheprovider -q tools/mtp1_dspark6_29b` 进行 CPU 检查。Anchor 测试在 CPU 上解释执行 Ascend 的标量索引逻辑，不覆盖 Triton 编译、NPU 算子和真实权重。
