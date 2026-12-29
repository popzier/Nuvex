"""Give four iPhone CPU workers the same complete work as eight Mac workers."""
from pathlib import Path
import sys
root=Path(sys.argv[1]); cpu=root/'ggml/src/ggml-cpu'
p=cpu/'repack.cpp';s=p.read_text()
# Both single-row and multi-row paths use the actual team for quantization.
s=s.replace('!params->use_ref && nth == 8 &&','!params->use_ref && (nth == 8 || nth == 4) &&')
s=s.replace('(blocks * ith + 7) / 8','(blocks * ith + nth - 1) / nth')
s=s.replace('(blocks * (ith + 1) + 7) / 8','(blocks * (ith + 1) + nth - 1) / nth')
s=s.replace('ggml_threadpool_chunk_set(params->threadpool, 8)','ggml_threadpool_chunk_set(params->threadpool, nth)')
s=s.replace('if ((qwen_linear::policy & 2) && ne10', 'if (nth == 8 && (qwen_linear::policy & 2) && ne10')
s=s.replace('if (chunks == 8) break;\n                    task = ggml_threadpool_chunk_add(params->threadpool, 1);','if (chunks == 8) { task += nth; }\n                    else task = ggml_threadpool_chunk_add(params->threadpool, 1);')
s=s.replace('const int block = i < 60 ? 512 : 320;', 'const int block = (i < 60 ? 4096 : 2560) / nth;')
s=s.replace('if (chunks == 8) {\n                        break;\n                    }\n                    task = ggml_threadpool_chunk_add(params->threadpool, 1);','if (chunks == 8) { task += nth; }\n                    else task = ggml_threadpool_chunk_add(params->threadpool, 1);')
p.write_text(s)
p=cpu/'ggml-cpu.c';s=p.read_text().replace('if (params->nth == 8 && (!cplan->abort_callback', 'if ((params->nth == 8 || params->nth == 4) && (!cplan->abort_callback');p.write_text(s)

# Keep actual verification counters available on the four-worker path.
p=cpu/'ReadAhead.h'
s=Path('Scripts/Native/Paging/ReadAhead.h').read_text()
s=s.replace('pool->n_threads != 8', '(pool->n_threads != 8 && pool->n_threads != 4)')
s=s.replace('plan->n_threads != 8', '(plan->n_threads != 8 && plan->n_threads != 4)')
p.write_text(s)
