// Long-context correctness check for the 2048-cell QSA selection budget.
// Paired executables compare every returned FP32 logit, not just argmax.
#include "llama.h"
#include "ggml-cpu.h"
#include "Depth.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void run(const char *modelPath, const char *resultPath) {
    auto cfg = llama_model_default_params();
    cfg.load_mode = LLAMA_LOAD_MODE_MMAP;
    cfg.lazy_mode = LLAMA_LAZY_MODE_ON;
    cfg.use_extra_bufts = true;
    cfg.n_gpu_layers = 0;
    cfg.load_mtp = false;
    auto *model = llama_model_load_from_file(modelPath, cfg);
    check(model, "load");
    auto *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    check(n_vocab==248320, "Qwen4 vocabulary");
    std::string input;
    for (int i=1; i<=150; ++i) {
        input += std::to_string(i) + ". 记录每天的气温和降雨，按月份统计。观测编号 ID_" +
            std::to_string(3*i+1) + "，气温 " + std::to_string(17+i%11) + " 度。\n";
    }
    std::vector<llama_token> ids(input.size()+1);
    const int size=llama_tokenize(vocab,input.c_str(),input.size(),ids.data(),ids.size(),false,false);
    check(size>2200,"short tokenization");
    auto params = llama_context_default_params();
    params.n_ctx = 3072;
    params.n_batch = params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 8;
    params.n_rs_seq = 3;
    params.n_outputs_max = params.n_outputs_max_per_seq = 4;
    params.offload_kqv = params.op_offload = false;
    auto config = ggml_threadpool_params_default(8);
    config.poll=1;
    auto *pool=ggml_threadpool_new(&config);
    auto *ctx=llama_init_from_model(model,params);
    check(pool && ctx && llama_n_rs_seq(ctx)>=3, "context");
    llama_attach_threadpool(ctx,pool,nullptr);
    auto *batch=llama_batch_ext_init(ctx);
    check(batch,"batch");
    auto *f=std::fopen(resultPath,"wb");
    check(f,"result");
    int position=0, steps=0, outputs=0;
    auto step=[&](int n) {
        check(n>=1 && n<=32 && position+n<=size,"batch length");
        const int nout = n<=4 ? n : 1;
        llama_batch_ext_clear(batch);
        for (int i=0;i<n;++i) {
            const llama_pos p = position+i;
            const llama_pos axes[] = {p,p,p,0};
            const int index=llama_batch_ext_add_token(batch,0,ids[p]);
            check(index>=0 && llama_batch_ext_set_pos(batch,index,axes),"position");
            if(i>=n-nout) check(llama_batch_ext_set_output_logits(batch,index,true),"logits request");
        }
        qwen_depth_enable(pool,n<=4);
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        llama_synchronize(ctx);
        qwen_depth_enable(pool,false);
        for (int j=-nout;j<0;++j) {
            const float *scores=llama_get_logits_ith(ctx,j);
            check(scores && std::all_of(scores,scores+n_vocab,[](float x){return std::isfinite(x);}),"missing score");
            check(std::fwrite(scores,sizeof(float),n_vocab,f)==size_t(n_vocab),"save");
        }
        position+=n; ++steps; outputs+=nout;
        std::printf("step %d end %d rows %d outputs %d\n",steps,position,n,nout);
        std::fflush(stdout);
    };
    step(8); step(9); step(15);
    while(position<2016) step(32);
    step(28); step(2);
    check(position==2046,"before boundary");
    step(4);
    check(llama_memory_seq_rm(llama_get_memory(ctx),0,position-3,-1),"rollback");
    position-=3;
    std::puts("rollback 2050 to 2047");
    // Re-execute on a different suffix and cross the selection budget again.
    auto other = std::find_if(ids.begin() + 2060, ids.begin() + size,
                              [&](llama_token token) { return token != ids[2047]; });
    check(other != ids.begin() + size, "missing distinct suffix");
    std::swap(ids[2047], *other);
    step(1); step(4); step(32); step(8); step(9);
    llama_memory_clear(llama_get_memory(ctx),true);
    position=0;
    step(8); step(9); step(4);
    check(!std::fclose(f),"finish");
    std::printf("checked %d batches %d outputs %lld logits\n",steps,outputs,1LL*outputs*n_vocab);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    ggml_threadpool_free(pool);
    llama_model_free(model);
}
int main(int argc,char **argv) {
    if(argc!=3) return 2;
    try {
        llama_backend_init();
        run(argv[1],argv[2]);
        llama_backend_free();
    } catch (const std::exception &e) {
        std::fprintf(stderr,"QSABoundary: %s\n",e.what());
        return 1;
    }
}
