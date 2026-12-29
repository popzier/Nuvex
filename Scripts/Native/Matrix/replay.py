"""Build the previous and current expert implementations into a single test binary."""
from pathlib import Path
import shlex
import subprocess
import sys

team, fold, out = map(Path, sys.argv[1:])
args = []
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
compiler = ['xcrun', 'clang', '-I', fold, '-I', team, '-I', 'Scripts/Native/Fold',
            '-I', 'Scripts/Native/Expand', '-I', 'Scripts/Native/Depth', '-I', 'Tests', *args,
            '-DQWEN_EXTENDED_PAIR', '-DQWEN_FOLD', '-c']
names = [f'iq1_{kind}_{shape}' for kind in ['s', 'm'] for shape in ['rows', 'shared', 'multi']]
names += ['iq2_rows', 'iq2_xxs_shared', 'iq2_xxs_multi', 'iq2_xs_rows', 'iq2_xs_shared', 'iq2_xs_multi']
bridge = [f'-Dqwen_{name}=test_{name}' for name in names]
subprocess.run([*compiler, *bridge, fold / 'ggml-cpu.c', '-o', out / 'worker.o'], check=True)
subprocess.run([*compiler, '-Wno-missing-prototypes', 'Tests/MatrixSwitch.c', '-o', out / 'switch.o'], check=True)
subprocess.run(['xcrun', '--sdk', 'iphonesimulator', 'clang++', '-arch', 'arm64', '-mios-simulator-version-min=17.0',
                '-O3', '-std=c++17', '-DQWEN_MATRIX_REPLAY', '-I', 'Tests', '-I', 'Vendor/include',
                'Tests/ReplayExperts.cpp', out / 'worker.o', out / 'switch.o', out / 'packed.o', fold / 'repack.o',
                'Vendor/iphonesimulator/libllama.a', '-framework', 'Accelerate', '-framework', 'Foundation',
                '-o', out / 'replay'], check=True)
