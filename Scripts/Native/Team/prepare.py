"""Isolated simulator graph experiment on a current check-depth.sh output."""
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
out = Path(sys.argv[1])
plan = sys.argv[2]
assert plan in ("sync", "dense", "fusion", "all", "compute")
sync = plan in ("all", "sync", "compute")
dense = plan in ("all", "dense", "compute")


def change(file, old, new, count=1):
    path = out / file
    s = path.read_text()
    if s.count(old) != count:
        sys.exit(f"请核对 {file} 中的 {old!r}，应有 {count} 处")
    path.write_text(s.replace(old, new))


cpu, repack = "ggml-cpu.c", "repack.cpp"
if sync:
    for f in ("Phases.h", "Team.h"):
        shutil.copy(here / f, out)
    for f in ("BatchExperts.h", "GateUp.h", "Depth/FloatCore.h"):
        shutil.copy(here.parent / f, out)
    change(cpu, "struct ggml_threadpool {", '#include "Phases.h"\n#include "Team.h"\nstruct ggml_threadpool {')
    change(cpu, "    atomic_bool qwen_multi;", """    atomic_bool qwen_multi;
    struct qwen_phase phase[8];""")
    change(cpu, "        atomic_init(&threadpool->qwen_multi, false);",
                "        atomic_init(&threadpool->qwen_multi, false);\n        qwen_phase_init(threadpool->phase, 0);")
    marker = "void ggml_threadpool_chunk_set("
    change(cpu, marker, """void qwen_team_sync(const struct ggml_compute_params *p) {
    if (p->nth == 8 && !p->use_ref && qwen_depth_enabled(p->threadpool)) {
        qwen_phase_wait(p->threadpool->phase, p->ith);
    } else {
        ggml_barrier(p->threadpool);
    }
}

""" + marker)
    change(cpu, '            ggml_barrier(state->threadpool);', '            qwen_team_sync(&params);')
    # Leave the final join and the generic one-thread-per-graph paths alone.
    for f in ("BatchExperts.h", "GateUp.h", "FloatCore.h", "DeltaState.h"):
        change(f, "ggml_barrier(p->threadpool);", "qwen_team_sync(p);", 2 if f == 'BatchExperts.h' else 1)
    change(repack, '#include "Depth.h"', '#include "Depth.h"\n#include "Team.h"')
    change(repack, '                ggml_barrier(params->threadpool);', '                qwen_team_sync(params);', 2)
if dense:
    shutil.copy(here.parent / "Depth/PackedQ5.h", out)
    for f in ("PackedQ8.h", "MultiQ4.h"):
        shutil.copy(here / f, out)
    change(repack, '#include "MultiQ8.h"', '#include "PackedQ8.h"')
    change(repack, 'qwen_pair8::multiply', 'qwen_packed8::pair')
    change(repack, 'qwen_multi8::multiply', 'qwen_packed8::multiply')
    change(repack, 'qwen_pair::multiply : qwen_packed5::pair',
                   'qwen_multi4::pair : qwen_packed5::pair', 2)
(out / 'team-mode').write_text(plan + '\n')
