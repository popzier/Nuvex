# Qwen4 单路解码的权重带宽估算

项目选用的 Qwen4-35B-A3B 混合量化模型，每生成一个新词元约用到 **1.801 GB 权重**。如果每步都从主存读一遍这些权重，连续生成 200 token/s 意味着每步只有 5 ms，平均权重读取带宽约 **360.13 GB/s**。这里的 GB 等于 10⁹ 字节。

这是按文件布局估算的流量。缓存命中、批量验证多个候选词元等复用方式可能减少主存读取量。KV 缓存、循环状态、临时缓冲、重读和缺页又会增加开销。解量化和计算也占用时间。**360.13 GB/s 只能用于评估性能目标，不能当作硬件带宽下界或真机测速结果。**

## 复现

在项目根目录运行。脚本仅用 Python 3.8 以上版本的标准库，只读主片开头至多 16 MiB。它优先使用下载完成的主片，也能在 [下载脚本](../Scripts/download.py) 完成第一个 32 MiB 块后读取临时文件。它不会下载、改写或校验整个权重文件。

```bash
python3 Scripts/weight-budget.py
python3 Scripts/weight-budget.py --rate 100 --json
# 也可以手动传入同一版本的主片路径
python3 Scripts/weight-budget.py Models/Qwen4-35B-A3B-IQ1_S-PLE1-00001-of-00002.gguf
```

[应用的模型清单](../Core/Resources/Weights.json)固定了 Unsloth UD-IQ1_S 主片与 qmint Q1_0 PLE 分片。脚本检查主片架构、量化标签、张量偏移和推算文件长度。下载中的文件能提供完整表头，但仍须等所有分片通过 SHA-256 校验才能推理。

## 每步用到哪些权重

主片含 911 个张量。GGUF 标记 41 层，其中最后一层用于多词元预测（MTP）。[当前引擎](../Backends/LlamaCpp/Apple/LlamaCppBackend.swift)默认关闭 MTP，本页按该配置估算，主干只运行编号 0 至 39 的 40 层。根据表头中的循环层标记，其中 30 层使用线性注意力，10 层使用带 QSA 索引器的注意力。[llama.cpp b13721 的主干前向计算](https://github.com/ggml-org/llama.cpp/blob/b13721/src/models/qwen4exp.cpp#L504-L639)

每层有 256 个路由专家，每步激活 8 个。每个专家在同一张量中占用相同字节数，所以分别按该层 gate、up、down 矩阵字节数乘以 8/256。路由器和共享专家每层都会执行，按全量计入密集部分。[路由和共享专家实现](https://github.com/ggml-org/llama.cpp/blob/b13721/src/models/qwen4exp.cpp#L1558-L1613)

脚本按张量实际形状和量化块大小统计，包含块内的缩放等元数据。例如 IQ1_S 每 256 个值占 50 B，Q4_K 每 256 个值占 144 B。即使主片标注 IQ1_S，注意力、专家和输出投影仍使用不同精度。[量化块规格](https://github.com/ggml-org/llama.cpp/blob/b13721/gguf-py/gguf/constants.py#L8097-L8137)

| 部分 | 字节 / 词元 |
| --- | ---: |
| 线性注意力及状态空间模型权重 | 574,364,160 |
| 全注意力投影与归一化 | 187,453,440 |
| QSA 索引器 | 26,224,640 |
| 超连接混合器，包括输出端 | 282,525,696 |
| PLE 投影、归一化和卷积 | 42,106,880 |
| 路由器 | 83,886,080 |
| 共享专家及其门控 | 86,835,200 |
| 输出投影 | 286,064,640 |
| **密集小计** | **1,569,460,736** |
| 激活的路由专家，7,398,752,256 × 8 / 256 | 231,211,008 |
| **合计** | **1,800,671,744** |

独立的输入嵌入表占 286,064,640 B，MTP 层占 486,792,192 B，两者均未计入。输入嵌入每步只查一行。第二分片仅含 PLE 查找表，每步按 16 个头取行。为便于计算，上表忽略了这两种查表操作及嵌入复制。输出投影 `output.weight` 需要计算全词表的分数，因而完整计入。[PLE 查表实现](https://github.com/ggml-org/llama.cpp/blob/b13721/src/models/qwen4exp.cpp#L1768-L1789)

## 回归测试

以下测试需要主片的第一个完整下载块。它复核主片字节总数、密集权重、专家占比和两种目标速率，另检查脚本会拒绝无效表头。

```bash
python3 - <<'PY'
import json
import subprocess
import sys

cmd = [sys.executable, "Scripts/weight-budget.py"]
def budget(rate):
    return json.loads(subprocess.check_output(cmd + ["--json", "--rate", str(rate)]))

r = budget(200)
assert (r["tensor_count"], r["trunk_layers"], r["linear_layers"], r["full_layers"]) == (911, 40, 30, 10)
assert (r["experts_per_layer"], r["active_experts_per_layer"]) == (256, 8)
assert r["dense_bytes"] == sum(r["dense_breakdown_bytes"].values()) == 1_569_460_736
assert r["active_routed_bytes"] == r["all_routed_bytes"] // 32 == 231_211_008
assert (r["header_and_padding_bytes"] + r["dense_bytes"] + r["all_routed_bytes"]
        + sum(r["excluded_first_shard_bytes"].values())) == 9_752_076_384
assert r["bytes_per_token"] == 1_800_671_744
assert r["estimated_GB_per_second"] == 360.1343488
assert budget(100)["estimated_GB_per_second"] == r["estimated_GB_per_second"] / 2
assert subprocess.run(cmd + ["/dev/null"], capture_output=True).returncode == 2
print("Weight budget checks passed")
PY
```

实测速率时应把模型加载和提示词处理分开计时。记录首个输出词元到最后一个输出词元的持续时间，用两者之间的词元间隔数除以该时间。至少生成两个词元，并注明设备、上下文长度和生成长度，以便区分短时峰值与持续解码速度。
