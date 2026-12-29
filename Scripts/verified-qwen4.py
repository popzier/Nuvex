"""Check both pinned shards offline and print the path to the main GGUF."""
from pathlib import Path
import sys
from download import catalog, sha256
files = catalog["qwen4"]["files"]
for part in files:
    path = Path("Models") / part["name"]
    if not path.is_file() or path.stat().st_size != part["bytes"] or sha256(path) != part["sha256"]:
        sys.exit(f"请先准备校验通过的内置模型 {path}")
print((Path("Models") / files[0]["name"]).resolve())
