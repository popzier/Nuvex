#!/bin/bash
# 适配 macOS 自带 Bash 3.2。依赖准备见 Docs/Quantization.md。
set -euo pipefail

usage() {
    cat <<'EOF'
用法：Scripts/quantize.sh <本地 GGUF 或 HF 目录> <新文件.gguf> [量化类型]
类型：Q4_K_M（默认）、Q3_K_S、Q2_K
环境：LLAMA_CPP 指向 llama.cpp 源码目录，LLAMA_QUANTIZE 可指定量化器路径。
示例：Scripts/quantize.sh ~/Models/model-bf16.gguf ~/Models/model-Q3_K_S.gguf Q3_K_S
EOF
}

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

check_gguf() {
    [[ -f "$1" && -r "$1" && "$(head -c 4 "$1")" == GGUF ]] || fail "无法读取 GGUF 文件头：$1"
}

case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
input=$1
output=$2
mode=${3:-Q4_K_M}
case "$mode" in Q4_K_M|Q3_K_S|Q2_K) ;; *) fail "不支持量化类型 $mode" ;; esac
[[ -n "$input" ]] || fail '请输入本地权重路径'
[[ "$input" == /* ]] || input="$PWD/$input"
[[ "$output" == /* ]] || output="$PWD/$output"
[[ "$output" == *.gguf ]] || fail '输出文件名需要以 .gguf 结尾'
[[ ! -e "$output" && ! -L "$output" ]] || fail "输出已存在，未覆盖：$output"
folder=$(dirname "$output")
[[ -d "$folder" && -w "$folder" ]] || fail "请先创建可写的输出目录：$folder"

if [[ -d "$input" ]]; then
    [[ -f "$input/config.json" ]] || fail 'HF 目录缺少 config.json'
    [[ -n "${LLAMA_CPP:-}" && -f "$LLAMA_CPP/convert_hf_to_gguf.py" ]] ||
        fail '请设置 LLAMA_CPP，指向含 convert_hf_to_gguf.py 的 llama.cpp 源码目录'
    command -v python3 >/dev/null || fail '请激活已安装转换依赖的 Python 3 环境'
else
    check_gguf "$input"
fi

quantizer=${LLAMA_QUANTIZE:-llama-quantize}
if [[ -z "${LLAMA_QUANTIZE:-}" && -n "${LLAMA_CPP:-}" && -x "$LLAMA_CPP/build/bin/llama-quantize" ]]; then
    quantizer="$LLAMA_CPP/build/bin/llama-quantize"
fi
command -v "$quantizer" >/dev/null || fail '找不到 llama-quantize，请按 Docs/Quantization.md 准备工具'

# 中间文件与目标放在同一卷，量化完成才移至用户指定的文件名。
stage=$(mktemp -d "$folder/.qwen-quant.XXXXXXXX")
cleanup() {
    local file
    for file in "$stage/source.gguf" "$stage/result.gguf"; do
        [[ ! -f "$file" ]] || rm "$file"
    done
    rmdir "$stage"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -d "$input" ]]; then
    convert_args=(--outtype auto)
    if grep -Eq '"Qwen4MoeFor(ConditionalGeneration|CausalLM)"' "$input/config.json"; then
        # 仅导出文本主模型，保留内嵌的 PLE 表。跳过独立的多 token 预测头。
        convert_args=(--outtype bf16 --no-mtp)
        python3 - "$input" "$stage" <<'PY'
import json, pathlib, shutil, sys

source = pathlib.Path(sys.argv[1])
index = source / "model.safetensors.index.json"
if index.is_file():
    size = json.loads(index.read_text()).get("metadata", {}).get("total_size", 0)
    dtype = json.loads((source / "config.json").read_text()).get("text_config", {}).get("dtype")
    free = shutil.disk_usage(sys.argv[2]).free
    if dtype in ("bfloat16", "float16") and free < size:
        sys.exit(f"输出磁盘仅剩 {free/1e9:.1f} GB。16 位权重约 {size/1e9:.1f} GB，"
                 "还需存放量化结果，请换用更大的磁盘或直接导入现成的 GGUF。")
PY
    fi
    echo '正在将本地 HF 权重转换为 GGUF…'
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 "$LLAMA_CPP/convert_hf_to_gguf.py" \
        "$input" "${convert_args[@]}" --outfile "$stage/source.gguf"
    input="$stage/source.gguf"
    check_gguf "$input"
fi

echo "正在量化为 ${mode}…"
"$quantizer" --max-buffer-size 1024 "$input" "$stage/result.gguf" "$mode"
check_gguf "$stage/result.gguf"
mv -n "$stage/result.gguf" "$output"
[[ ! -e "$stage/result.gguf" ]] || fail '输出文件已由其他进程创建，未覆盖'
printf '已生成 %s\n' "$output"
