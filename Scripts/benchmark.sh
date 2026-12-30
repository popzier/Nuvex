#!/bin/bash
# Run the instrumented Debug build on a connected iPhone. This never installs an app.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo '用法  Scripts/benchmark.sh 设备名 qwen4|qwen3508|qwen352 cpu|repack|metal|cache [线程数] [输出上限]'
    exit 2
fi
device=$1
model=$2
mode=$3
threads=${4:-4}
tokens=${5:-64}
[[ "$tokens" =~ ^[1-9][0-9]{0,2}$ ]] && ((tokens >= 2 && tokens <= 512)) || exit 2
case "$model/$mode" in qwen4/cpu|qwen4/repack|qwen4/metal|qwen4/cache|qwen3508/cpu|qwen352/cpu|qwen3508/metal|qwen352/metal) ;; *) exit 2 ;; esac
case "$threads" in 1|2|3|4|5|6) ;; *) exit 2 ;; esac
bundle=${BUNDLE_ID:-com.example.Nuvex}
mkdir -p .build
tmp=$(mktemp -d .build/measurement.XXXXXXXX)
trap 'rm -f "$tmp/previous" "$tmp/run" "$tmp"/seen-*; rmdir "$tmp"' EXIT
get_metrics() {
    xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --source Library/Caches/QwenBench.json \
        --destination "$1" --timeout 12 -q
}
get_metrics "$tmp/previous" 2>/dev/null || echo '[]' > "$tmp/previous"
DEVICECTL_CHILD_QWEN_TEST_MODEL="$model" DEVICECTL_CHILD_QWEN_BENCH=1 \
    DEVICECTL_CHILD_QWEN_MODE="$mode" DEVICECTL_CHILD_QWEN_THREADS="$threads" \
    DEVICECTL_CHILD_QWEN_TOKENS="$tokens" \
    xcrun devicectl device process launch --terminate-existing --device "$device" "$bundle" --timeout 30
for ((i=0;i<360;i++)); do
    sleep 3
    rm -f "$tmp/run"
    if ! get_metrics "$tmp/run" 2>/dev/null; then continue; fi
    rc=0
    python3 - "$tmp" "$model" "$mode" "$threads" "$tokens" <<'PY' || rc=$?
import json, pathlib, sys, os
directory, model, mode, threads, tokens = sys.argv[1:]
path = pathlib.Path(directory)
data = json.loads((path/'run').read_text())
previous = json.loads((path/'previous').read_text())
if not data or (previous and data[0]["id"] == previous[0]["id"]): sys.exit(10)
name = next(m["title"] for m in json.loads(pathlib.Path("Core/Resources/Weights.json").read_text()) if m["id"] == model)
if data[0]["model"] != name: sys.exit("模型不匹配")
suffix = "" if tokens == "64" else f"-max{tokens}"
if mode == "cache" and os.environ.get("DEVICECTL_CHILD_QWEN_CACHE_MIB") == "2048": suffix += "-2048"
if mode == "cache" and os.environ.get("DEVICECTL_CHILD_LLAMA_MOE_CACHE_DIRECT_IO") == "0": suffix += "-buffered"
out = pathlib.Path(".build") / f"{model}-{mode}-{threads}{suffix}.json"
out.write_text(json.dumps(data, ensure_ascii=False, indent=2))
if "usage" not in data[-1]: sys.exit(data[-1]["note"])
if len(data) < 3 and data[-1].get("resources", {}).get("thermal") == 3:
    sys.exit("设备达到最高热状态，已中止后续测试。")
if not (path/f"seen-{len(data)}").exists():
    print(f"完成 {len(data)}/3", data[-1]['answer'][:28], data[-1]['note'])
    (path/f"seen-{len(data)}").touch()
if len(data) < 3: sys.exit(10)
print(name, mode, threads, "threads")
print("输入正文 / 总输入 / 输出 / 首 token 秒 / 输入 tok/s / 输出 tok/s")
for msg in data:
    u = msg["usage"]
    prefill = (u['input']-u['cached']) / u['prefillSeconds']
    rate = (u['output']-1) / u['decodeSeconds'] if u['output'] > 1 else None
    print(u['user'], u['input'], u['output'], round(u['firstTokenSeconds'],3), round(prefill,2), round(rate,2) if rate else '—')
if resources := data[-1].get("resources"):
    print("本次进程内存占用峰值 %.1f MiB，常驻内存峰值 %.1f MiB" % (
        resources["peakFootprint"]/2**20, resources["residentPeak"]/2**20))
print("原始记录", out)
PY
    if [[ "$rc" == 10 ]]; then
        if (( i % 4 == 3 )) && ! xcrun devicectl device info processes -d "$device" --search Nuvex --timeout 10 | grep -q Nuvex.app; then
            echo "进程已结束，检查手机上的运行状态。"; exit 1
        fi
        continue
    fi
    exit "$rc"
done
echo '等候测速结果超时。'
exit 1
