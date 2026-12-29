"""Build the b13721 iOS simulator replay without reading weights or starting a simulator."""
from pathlib import Path
import sys
import shlex
import shutil
import subprocess

linear, here = map(Path, sys.argv[1:])
team, fold, selection = map(Path, (linear / "sources").read_text().splitlines())
if (not str(team).startswith(".build/depth-check.") or not str(fold).startswith(".build/fold-check.")
        or (fold / "repack.o").read_bytes() != (team / "repack.o").read_bytes()):
    raise SystemExit("v23 team / fold mismatch")

out = here / "candidate"
out.mkdir(exist_ok=True)
for name in ["quants.c", "ExpertDot.h", "IQ1S.h", "IQ1M.h", "IQ1Multi.h", "IQ1Rows.h",
             "IQ2.h", "IQ2Rows.h", "IQ2Shared.h", "IQ2Multi.h"]:
    shutil.copyfile(fold / name, out / name)
subprocess.run(["patch", "-F0", "-f", "-p1", "-d", out],
               input=Path(__file__).with_name("signs.patch").read_bytes(), check=True)
# Include the old three functions in the very same translation unit. The
# magnitude grid, qwen_iq2_pm and scalar fallback must remain shared.
old = (fold / "IQ2Rows.h").read_text()
functions = old[old.index("// Load each 32-element"):]
shared = old[old.index("static inline float qwen_iq2_row_scale"):old.index("// Compile the two common strides")]
functions = functions.replace(shared, "")
for name in ["iq2_rows_partial", "iq2_four_rows", "iq2_rows"]:
    functions = functions.replace(f"qwen_{name}(", f"prior_{name}(")
(here / "Prior.h").write_text("void prior_iq2_rows(int, int, float *, const void *, const void *);\n" + functions)
(here / "Both.c").write_text('#include "candidate/quants.c"\n#include "Prior.h"\n')

args = []
flags = Path(".build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make")
for line in flags.read_text().splitlines():
    key, _, value = line.partition(" = ")
    if key in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
        args += shlex.split(value)
if not all(any(s in a for a in args) for s in ("iPhoneSimulator", "+i8mm")):
    raise SystemExit("Expected simulator flags with i8mm")
cpu = Path(".build/llama.cpp-b13721/ggml/src/ggml-cpu")
cc = ["xcrun", "clang", "-I", out, "-I", team, "-I", "Scripts/Native/Fold",
      "-I", "Scripts/Native/Expand", "-I", "Scripts/Native/Depth", "-I", "Tests",
      "-I", cpu/"arch/arm", *args, "-DQWEN_EXTENDED_PAIR", "-DQWEN_FOLD", "-c"]
def run(*command):
    subprocess.run(command, check=True)

# Produce a clean candidate object separately. It contains no test switches.
run(*cc, out/"quants.c", "-o", out/"packed.o")
run(*cc, here/"Both.c", "-o", here/"both.o")
run(*cc, "-Dqwen_iq2_rows=test_iq2_rows", fold/"ggml-cpu.c", "-o", here/"worker.o")
run(*cc, "Tests/GateSigns.c", "-o", here/"switch.o")
run("xcrun", "--sdk", "iphonesimulator", "clang++", "-arch", "arm64",
    "-mios-simulator-version-min=17.0", "-O3", "-std=c++17", "-DQWEN_MATRIX_REPLAY",
    "-I", "Tests", "-I", "Vendor/include", "-DQWEN_GATE_SIGNS", "Tests/ReplayExperts.cpp", here/"worker.o",
    here/"switch.o", here/"both.o", fold/"repack.o", "Vendor/iphonesimulator/libllama.a",
    "-framework", "Accelerate", "-framework", "Foundation", "-o", here/"replay")
(here/"sources").write_text(f"{team}\n{fold}\n{selection}\n{linear}\n")
print("Built", here/"replay")
