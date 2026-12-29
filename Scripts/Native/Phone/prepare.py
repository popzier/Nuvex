from pathlib import Path
import shutil
import sys
import subprocess
root=Path('.build/phone-mtp')
src=root/'source'
if src.exists(): shutil.rmtree(src)
shutil.copytree('.build/llama.cpp-b13721',src,ignore=shutil.ignore_patterns('.git','*.orig'))
linear=Path(sys.argv[1])
if not str(linear).startswith('.build/linear-check.') or not (linear/'depth').is_file():
 raise SystemExit('Expected a verified check-linear directory')
team,fold,sel=map(Path,(linear/'sources').read_text().splitlines())
cpu=src/'ggml/src/ggml-cpu'
for folder in [team,fold,linear]:
 for f in folder.glob('*.h'): shutil.copy(f,cpu/f.name)
shutil.copy(linear/'ggml-cpu.c',cpu/'ggml-cpu.c')
shutil.copy(linear/'repack.cpp',cpu/'repack.cpp')
for f in fold.glob('*.h'): shutil.copy(f,cpu/'arch/arm'/f.name)
shutil.copy(fold/'quants.c',cpu/'arch/arm/quants.c')
shutil.copy(sel/'qwen4exp.cpp',src/'src/models/qwen4exp.cpp')
shutil.copy(sel/'llama-graph.cpp',src/'src/llama-graph.cpp')
for f in Path('Scripts/Native/Selection').glob('*.h'):shutil.copy(f,src/'src/models'/f.name)
for base in [src/'src',src/'ggml/src']:
 for p in base.rglob('*'):
  if p.suffix in ('.h','.c','.cpp'):
   s=p.read_text()
   if 'TARGET_OS_SIMULATOR' in s:p.write_text(s.replace('TARGET_OS_SIMULATOR','(TARGET_OS_SIMULATOR || defined(QWEN_IOS_FAST))'))
shutil.copy(sel/'MoeSum.h',src/'src/MoeSum.h')
for p in (cpu/'arch/arm').glob('*.h'):
 q=cpu/p.name
 if q.exists() and q.read_bytes()==p.read_bytes():
  q.unlink(); q.symlink_to(Path('arch/arm')/p.name)
subprocess.run(['patch','-F0','-f','-d',cpu,'-p1'],input=Path('Scripts/Native/Fold/poll.patch').read_bytes(),check=True)
(root/'sources').write_text(str(linear)+'\n'+str(team)+'\n'+str(fold)+'\n'+str(sel)+'\n')
subprocess.run([sys.executable,'-B','Scripts/Native/Phone/adapt.py',str(src)],check=True)
print(src)
