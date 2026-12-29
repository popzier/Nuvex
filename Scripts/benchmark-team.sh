#!/bin/bash
# Compare independent simulator programs. Leave both installed
# libraries and the running simulator app untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
old=${1:-}
new=${2:-}
if [[ $# != 2 || ! -x "$old/depth" || ! -x "$new/depth" || -f "$old/team-mode" ||
      ! -f "$new/team-mode" || $(cat "$new/team-mode") != all ]] ||
   ! grep -q '^#define QWEN_DELTA_NO_SCRATCH ' "$old/ggml-cpu.c" ||
   grep -q '^#define QWEN_WIDE ' "$old/ggml-cpu.c"; then
    echo '用法  Scripts/benchmark-team.sh <默认多候选构建目录> <QWEN_DEPTH_TEAM=all 构建目录>' >&2
    exit 2
fi
out=$(mktemp -d .build/team-results.XXXXXXXX)
echo "对照目录 $out"
Scripts/benchmark-verification.sh --depth "$old" "$new" | tee "$out/bench.log"
bench=$(awk '/^本轮数据 /{print $2;exit}' "$out/bench.log")
[[ "$bench" == .build/verify-engine.* ]]
cp "$bench"/*.json "$out/"
trace() {
    local tag=$1 build=$2 folder
    Scripts/profile-verification.sh --depth "$build" | tee "$out/$tag.log"
    folder=$(awk '/^本次记录 /{print $2;exit}' "$out/$tag.log")
    [[ "$folder" == .build/verify-profile.* ]]
    grep -E '^(GRAPH_TIME|TEAM_GROUP|TEAM_PATH|VERIFY_PATH|CORE_PATH|OP_TIME)\|' \
        "$folder/trace.log" > "$out/$tag.txt"
    cp "$folder/trace.json" "$out/$tag.json"
}
trace team "$new"
trace prior "$old"
python3 -B Tests/VerifyTeam.py "$out"
