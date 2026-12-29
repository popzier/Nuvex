"""Build the I8MM expert object against the existing eight-worker simulator CPU."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

fold, out = map(Path, sys.argv[1:])
source = Path(__file__).parent
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
cpu = Path('.build/llama.cpp-b13721/ggml/src/ggml-cpu')
args = []
for line in flags.read_text().splitlines():
    name, _, value = line.partition(' = ')
    if name in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
        args += shlex.split(value)
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
for name in ['quants.c', 'IQ1M.h', 'IQ1S.h', 'IQ1Rows.h', 'IQ1Multi.h', 'IQ2.h',
             'IQ2Rows.h', 'IQ2Shared.h', 'IQ2Multi.h', 'ExpertDot.h']:
    shutil.copy(fold / name, out)
shutil.copy(source / 'IQ1Matrix.h', out)
for name in ['iq1m', 'iq1s', 'iq2xxs']:
    subprocess.run(['patch', '-F0', '-f', '-d', out, '-p1'], check=True,
                   input=(source / (name + '.patch')).read_bytes())
compiler = ['xcrun', 'clang', '-I', out, '-I', 'Scripts/Native/Fold', '-I', 'Scripts/Native/Expand',
            '-I', 'Tests', '-I', cpu / 'arch/arm', *args, '-DQWEN_EXTENDED_PAIR', '-DQWEN_FOLD', '-c']
subprocess.run([*compiler, out / 'quants.c', '-o', out / 'packed.o'], check=True)
