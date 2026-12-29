"""Apply the existing cache to the private eight-worker test build."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

out, depth = map(Path, sys.argv[1:])
cpu = Path('.build/llama.cpp-b13721/ggml/src/ggml-cpu')
native = Path(__file__).resolve().parents[1]
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
for f in ('ggml-cpu.c', 'BatchExperts.h', 'repack.o'):
    shutil.copy(depth / f, out)
for f in ('quants.c', 'ExpertDot.h', 'IQ1S.h', 'IQ1M.h', 'IQ1Multi.h', 'IQ1Rows.h',
          'IQ2.h', 'IQ2Rows.h', 'IQ2Shared.h', 'IQ2Multi.h'):
    shutil.copy(cpu / 'arch/arm' / f, out)

# Allow offsets but no missing context in the shared b13721 expansion patch.
patch = (native / 'Expand/expand.patch').read_text()
for original, extra in [
    ('     atomic_bool qwen_multi;', '     struct qwen_phase phase[8];'),
    ('         atomic_init(&threadpool->qwen_multi, false);', '         qwen_phase_init(threadpool->phase, 0);')
]:
    # Include the extra worker counter in the patch context.
    lines = patch.splitlines(keepends=True)
    index = lines.index(original + '\n')
    assert lines[index-2] == ' #if defined(QWEN_SIM_VERIFY)\n'
    del lines[index-2]
    lines.insert(index, extra + '\n')
    patch = ''.join(lines)
for name in ('xs', 'iq1', 'iq2'):
    patch += (native / f'Fold/{name}.patch').read_text()
patch = patch.replace('ggml_barrier(p->threadpool);', 'qwen_team_sync(p);')
subprocess.run(['patch', '-F0', '-f', '-d', out, '-p1'], input=patch, text=True, check=True)
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(" = ")
    if key in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
for file, name in [('ggml-cpu.c','cpu'), ('quants.c','packed')]:
    subprocess.run(['xcrun', 'clang', '-I', out, '-I', depth, '-I', native/'Fold', '-I', native/'Expand',
                    '-I', native/'Depth', '-I', 'Tests', '-I', cpu/'arch/arm', *args,
                    '-DQWEN_EXTENDED_PAIR', '-DQWEN_FOLD', '-c', out/file,
                    '-o', out/(name + '.o')], check=True)
