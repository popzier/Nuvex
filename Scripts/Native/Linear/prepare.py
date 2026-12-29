"""Derive the local worker's kernel from the validated Team/Stream components."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

family = sys.argv[1]
if family not in ('tiles', 'chunks', 'projection'):
    sys.exit('选择 tiles、chunks 或 projection')
team, out = map(Path, sys.argv[2:4])
here = Path(__file__).parent
for f in ['MultiQ4.h', 'PackedQ5.h', 'PackedQ8.h', 'repack.cpp']:
    shutil.copy(team/f, out)
patch = (here / 'projection.patch').read_text()
if family != 'projection':
    # Only the exploratory variants need to separate pack from execute.
    prefix = Path('Scripts/Native/Stream/shared.patch').read_text().split('--- a/PackedQ5.h')[0]
    patch = prefix + (here/'explore.patch').read_text()
subprocess.run(['patch', '-F0', '-f', '-d', out, '-p1'], input=patch, text=True, check=True)
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'):
        args += shlex.split(value)
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要带有 I8MM 的模拟器构建')
compiler = ['xcrun', 'clang++', '-I', out, '-I', team, '-I', 'Scripts/Native/Linear',
            '-I', 'Scripts/Native/Depth', '-I', 'Tests', *args, '-DQWEN_EXTENDED_PAIR', '-c', out/'repack.cpp']
if family=='chunks':
    compiler.append('-DQWEN_LINEAR_CHUNKS')
for mode in sys.argv[4:]:
    opts = {'repack': [], 'benchmark':['-DQWEN_LINEAR_TRIAL'], 'instrumented':['-DQWEN_TEST_PAIR']}
    subprocess.run(compiler+opts[mode]+['-o', out/(mode+'.o')], check=True)
