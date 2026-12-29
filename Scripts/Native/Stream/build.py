"""Compile only simulator objects with the same ABI as the local ggml archive."""
from pathlib import Path
import shlex
import subprocess
import sys

depth, out = map(Path, sys.argv[1:3])
args = []
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
compiler = ['xcrun', 'clang++', '-I', depth, '-I', 'Scripts/Native/Stream',
            '-I', 'Scripts/Native/Depth', '-I', 'Tests', *args, '-DQWEN_EXTENDED_PAIR', '-c', out/'repack.cpp']
for target in sys.argv[3:]:
    defs = {'benchmark': ['-DQWEN_TEST_STREAM'], 'repack': [], 'instrumented': ['-DQWEN_TEST_PAIR']}
    subprocess.run(compiler + defs[target] + ['-o', out/(target+'.o')], check=True)
