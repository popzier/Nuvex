"""Build the simulator's existing llama.cpp graph and Qwen4 model objects in isolation."""
from pathlib import Path
import shlex
import subprocess
import sys

out = Path(sys.argv[1])
source = Path('.build/llama.cpp-b13721/src')
flags = Path('.build/lib-iphonesimulator/src/CMakeFiles/llama.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'):
        args.extend(shlex.split(value))
if not any('iPhoneSimulator' in s for s in args):
    sys.exit('请先构建模拟器静态库')
original = source / 'models/qwen4exp.cpp'
filename = str(original.resolve())
units = [p for p in (flags.parent / 'Unity').glob('*_cxx.cxx') if filename in p.read_text()]
if len(units) != 1 or units[0].read_text().count(filename) != 1:
    sys.exit('需要唯一的 b13721 qwen4exp.cpp 编译单元')
out.mkdir(parents=True, exist_ok=True)
modified = out / 'qwen4exp.cpp'
modified.write_bytes(original.read_bytes())
for name in ('MoeSum.h', 'llama-graph.cpp'):
    (out / name).write_bytes((source / name).read_bytes())

folder = Path(__file__).parent
for name, strip in [('share.patch', 3), ('join.patch', 3), ('tail.patch', 2)]:
    subprocess.run(['patch', '-F0', '-f', '-d', out, f'-p{strip}'],
                   input=(folder / name).read_bytes(), check=True)
unit = out / 'model.cpp'
unit.write_text(units[0].read_text().replace(filename, str(modified.resolve())))
compiler = ['xcrun', 'clang++', *args]
subprocess.run([*compiler, '-c', out / 'llama-graph.cpp', '-o', out / 'graph.o'], check=True)
subprocess.run([*compiler, '-I', source / 'models', '-I', folder,
                '-c', unit, '-o', out / 'model.o'], check=True)
