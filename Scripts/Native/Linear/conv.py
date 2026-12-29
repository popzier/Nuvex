"""Generate an isolated ggml-cpu.c for either Fold or Paging, before or after poll.patch."""
import sys
from pathlib import Path

src, out = map(Path, sys.argv[1:])
if src.resolve() == out.resolve():
    sys.exit("Use a separate output path")
text = src.read_text()
header = Path(__file__).with_name("ReplayConv.h").read_text().removeprefix("#pragma once\n")
anchor = "typedef void (*qwen_v16_func)(const struct ggml_compute_params *, struct ggml_tensor *);"
branch = "            qwen_v16_silu(cgraph->nodes[node_n+1],params,true)) return 1;\n"
if text.count(anchor) != 1 or text.count(branch) != 1 or "qwen_replay_conv(" in text:
    sys.exit("Expected the b13721 Team/Fold CPU source with qwen_v16_silu")
# Retain the original no-callback/persistent-stop gate and poll.patch's context.
text = text.replace(anchor, header + "\n" + anchor)
text = text.replace(branch, branch + """        if (node->op == GGML_OP_CONT && qwen_replay_conv(cgraph,node_n,params)) return 2;
""")
out.write_text(text)
