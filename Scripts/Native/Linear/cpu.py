"""Build the experimental graph in isolation, with optional App stop polling."""
from pathlib import Path
import shlex
import subprocess
import sys

pg, out = map(Path,sys.argv[1:3])
team, fold, _ = (pg/'sources').read_text().splitlines()
src = out/'ggml-cpu.c'
subprocess.run([sys.executable, '-B', Path(__file__).with_name('conv.py'), pg/'ggml-cpu.c', src], check=True)
args = []
for line in Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make').read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES','C_INCLUDES','C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
cc = ['xcrun', 'clang', '-I', fold, '-I', team, '-I', 'Scripts/Native/Paging',
      '-I', 'Scripts/Native/Expand', '-I', 'Scripts/Native/Depth', '-I', 'Tests',
      '-I', 'Scripts/Native/Fold', *args, '-DQWEN_EXTENDED_PAIR', '-DQWEN_FOLD',
      '-DQWEN_PAGING_DEFAULT="off"', '-c']
subprocess.run(cc+[src,'-o',out/'cpu.o'],check=True)
cc.append('-DQWEN_TEST_REPLAY_CONV')
subprocess.run(cc+[src,'-o',out/'test.o'],check=True)
# Single-caller diagnostic build. Start counts immediately before dispatch.
# The readback runs after all workers join. Exclude all non-verification graphs.
text = src.read_text()
start = '    qp_start(threadpool->pager, cgraph, cplan);'
end = '    qp_end(threadpool->pager, ret);'
if text.count(start) != 1 or text.count(end) != 1:
    sys.exit('缺少验证图入口')
trace = r"""
extern void qwen_stream_select(int policy);
extern size_t qwen_stream_seen(void);
extern size_t qwen_stream_shared(void);
static int traced_convs;
static int traced_mode = 3;
void qwen_linear_switch(int mode);
void qwen_linear_switch(int mode) { traced_mode = mode; }
void qwen_test_replay_conv(int worker);
void qwen_test_replay_conv(int worker) { if (worker == 0) ++traced_convs; }
"""
text = text.replace('#include "ReadAhead.h"', '#include "ReadAhead.h"\n' + trace)
text = text.replace(start, start + '\n    qwen_stream_select(traced_mode); traced_convs = 0;')
text = text.replace('&& qwen_replay_conv(cgraph,node_n,params)', '&& traced_mode && qwen_replay_conv(cgraph,node_n,params)')
text = text.replace(end, end + r"""
    if (threadpool->pager && threadpool->pager->rows && ret == GGML_STATUS_SUCCESS) {
        fprintf(stderr, "LINEAR|%d|%d|%zu|%zu|%d\n", traced_mode, threadpool->pager->rows,
                qwen_stream_seen(), qwen_stream_shared(), traced_convs);
    }""")
(out/'trace.c').write_text(text)
subprocess.run(cc+[out/'trace.c','-o',out/'trace.o'], check=True)
app = out/'stop'
app.mkdir(exist_ok=True)
(app/src.name).write_bytes(src.read_bytes())
with open('Scripts/Native/Fold/poll.patch','rb') as patch:
    subprocess.run(['patch','-F0','-f','-d',app,'-p1'],stdin=patch,check=True)
cc.extend(['-include','Tests/WorkerStop.h'])
for path, name in [(app/src.name,'test'),('Scripts/Native/Fold/WorkerStop.c','stop')]:
    subprocess.run(cc + [path,'-o',app/(name+'.o')],check=True)
