from pathlib import Path
import shlex,subprocess
linear=Path(Path('.build/phone-mtp/sources').read_text().splitlines()[0])
_,fold,_=map(Path,(linear/'sources').read_text().splitlines())
cpu=Path('.build/phone-mtp/source/ggml/src/ggml-cpu')
out=Path('.build/phone-mtp/dense')
args=[]
for line in Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make').read_text().splitlines():
 k,_,v=line.partition(' = ')
 if k in ('C_DEFINES','C_INCLUDES','C_FLAGS'):args.extend(shlex.split(v))
cc=['xcrun','clang','-I',str(cpu),'-I','Tests','-I','Scripts/Native/Depth','-I','Scripts/Native/Team','-I','Scripts/Native/Fold','-I','Scripts/Native/Expand','-I','Scripts/Native/Paging','-I','Scripts/Native/Linear',*args,'-DQWEN_IOS_FAST','-DQWEN_EXTENDED_PAIR','-DQWEN_FOLD','-DQWEN_PAGING_DEFAULT="off"','-include','Tests/WorkerStop.h']
subprocess.run(cc+['-c',cpu/'ggml-cpu.c','-o',out/'cpu.o'],check=True)
cc=[x for x in cc if x!='-std=gnu11']
subprocess.run(cc+['-std=c++17','-DQWEN_TEST_PAIR','-c',cpu/'repack.cpp','-o',out/'repack.o'],check=True)
subprocess.run(['xcrun','--sdk','iphonesimulator','clang++','-O3','-arch','arm64','-mios-simulator-version-min=17.0','-std=c++17','-DQWEN_TEST_PAIR','-DQWEN_DEPTH','-DQWEN_STREAM','-DQWEN_IOS_FAST','-I','Tests','-I','Vendor/include','Tests/DenseRepack.cpp',out/'cpu.o',out/'repack.o',fold/'packed.o',linear/'stop/stop.o','Vendor/iphonesimulator/libllama.a','-framework','Foundation','-framework','Accelerate','-o',out/'check'],check=True)
