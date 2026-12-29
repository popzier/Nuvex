#pragma once
// Diagnostic build only. One model / one synchronous benchmark context.
// No network, sidecar, or extra copy of the experts. Use a serial queue,
// snapshot activations, and drain all readers before the CPU graph returns.
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <unistd.h>
#include <sys/mman.h>
enum { LES_LAYERS=40, LES_WIDTH=2048, LES_EXPERTS=256, LES_PICKS=8 };
typedef struct {
    const struct ggml_tensor *router, *gate, *w[3];
    float input[LES_WIDTH], error[LES_EXPERTS], actual[LES_EXPERTS], predicted[LES_EXPERTS];
    int raw[8], corrected[8], last[8], chosen[8];
    int layer, sampled, selected, failures;
    uint64_t ready, needed, finished, pages, requested;
    _Atomic int expired;
} les_job;
static struct {
    les_job jobs[LES_LAYERS];
    dispatch_queue_t queue;
    int valid, seen, budget, touch, next, gate;
    size_t page;
} les;

static void les_top(const float *values, const float *residual, float decay, int *top) {
    float scores[8];
    for (int i=0; i<8; ++i) { scores[i]=-INFINITY; top[i]=-1; }
    for (int i=0; i<256; ++i) {
        float f=values[i];
        if (residual) f+=decay*residual[i];
        if (!(f>scores[7])) continue;
        int j=7;
        while (j && f>scores[j-1]) {
            top[j]=top[j-1]; scores[j]=scores[j-1]; --j;
        }
        top[j]=i; scores[j]=f;
    }
}

static void les_predict(void *context) {
    les_job *j=context;
    const struct ggml_tensor *w=j->router->src[0];
    cblas_sgemv(CblasRowMajor,CblasNoTrans,LES_EXPERTS,LES_WIDTH,1.0f,
                (const float *)w->data,LES_WIDTH,j->input,1,0.0f,j->predicted,1);
    les_top(j->predicted,NULL,0,j->raw);
    les_top(j->predicted,j->error,(j->layer%4==3)?0.75f:0.50f,j->corrected);
    j->ready=mach_absolute_time();
    for(int r=0; r<les.budget; ++r) {
        const int id=j->corrected[r];
        if(id<0 || id>=256) continue;
        for (int m=0; m<3; ++m) {
            if(atomic_load_explicit(&j->expired,memory_order_relaxed)) return;
            const struct ggml_tensor *bank=j->w[m];
            const uintptr_t a=(uintptr_t)bank->data + id*bank->nb[2];
            const size_t bytes=bank->nb[2];
            const uintptr_t first=a&~(les.page-1);
            // Never issue hints for pages outside the selected expert.
            const uintptr_t start=first+(first!=a ? les.page:0);
            const uintptr_t end=(a+bytes)&~(les.page-1);
            if(end<=start) continue;
            if(les.touch) {
                for(uintptr_t p=start;p<end;p+=les.page) {
                    if (atomic_load_explicit(&j->expired,memory_order_relaxed)) return;
                    (void)*(const volatile unsigned char *)p;
                    ++j->pages;
                }
            } else {
                if(madvise((void *)start,end-start,MADV_WILLNEED)) ++j->failures;
                else j->pages+=(end-start)/les.page;
            }
        }
        j->requested++;
    }
    j->finished=mach_absolute_time();
}

static void les_begin(const struct ggml_cgraph *g) {
    if (!les.queue) {
        les.queue=dispatch_queue_create("local.qwen.sim.lookahead",DISPATCH_QUEUE_SERIAL);
        les.page=(size_t)sysconf(_SC_PAGESIZE);
        const char *b=getenv("QWEN_LES_K");
        les.budget=b?atoi(b):0;
        GGML_ASSERT(les.budget>=0 && les.budget<=8);
        les.touch=getenv("QWEN_LES_TOUCH")!=NULL;
    }
    les.valid=0;
    int layer=0, step=0;
    const char *names[]={"ffn_moe_logits-","ffn_moe_gate-","ffn_moe_up-","ffn_moe_down-"};
    for (int i=0; i<g->n_nodes && layer<40; ++i) {
        const struct ggml_tensor *t=g->nodes[i];
        if(t->op!=(step?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT)) continue;
        const size_t n=strlen(names[step]);
        if (strncmp(t->name,names[step],n) || atoi(t->name+n)!=layer) continue;
        const struct ggml_tensor *w=t->src[0];
        if (!w || !ggml_is_contiguous(w) || (w->buffer && !ggml_backend_buffer_is_host(w->buffer))) break;
        les_job *j=&les.jobs[layer];
        if (!step) {
            if(w->type!=GGML_TYPE_F32 || w->ne[0]!=2048 || w->ne[1]!=256 ||
               !ggml_is_contiguous(t) || ggml_nelements(t)!=256 || t->type!=GGML_TYPE_F32 ||
               t->src[1]->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t->src[1]) ||
               ggml_nelements(t->src[1])!=2048) break;
            j->router=t;
            j->layer=layer;
        } else {
            if(w->ne[2]!=256 || w->ne[3]!=1) break;
            j->w[step-1]=w;
            if(step==1) {
                if(t->src[2]->type!=GGML_TYPE_I32 || t->src[2]->ne[0]!=8 || ggml_nrows(t->src[2])!=1) break;
                j->gate=t;
            }
        }
        if (++step==4) { step=0; ++layer; }
    }
    if(layer!=40) { les.seen=0; return; }
    les.valid=1;
    les.next=0; les.gate=0;
    for(int l=0;l<40;++l) {
        les_job *j=&les.jobs[l];
        j->sampled=j->selected=j->failures=0;
        j->ready=j->finished=j->needed=j->pages=j->requested=0;
        atomic_store(&j->expired,0);
        if(!les.seen) memset(j->error,0,sizeof j->error);
    }
}

static void les_node(const struct ggml_tensor *t) {
    if (!les.valid) return;
    if (t->op==GGML_OP_SOFT_MAX && les.next<40 && t->src[0]==les.jobs[les.next].router) {
        les_job *j=&les.jobs[les.next++];
        memcpy(j->actual,j->router->data,sizeof j->actual);
        j->sampled=1;
        if (les.next<40) {
            les_job *next=&les.jobs[les.next];
            memcpy(next->input,j->router->src[1]->data,sizeof next->input);
            dispatch_async_f(les.queue,next,les_predict);
        }
    }
    if (t->op==GGML_OP_MUL_MAT_ID && les.gate<40 && t==les.jobs[les.gate].gate) {
        les_job *j=&les.jobs[les.gate++];
        j->needed=mach_absolute_time();
        atomic_store(&j->expired,1);
        for(int i=0;i<8;++i) memcpy(j->chosen+i,(char*)t->src[2]->data+i*t->src[2]->nb[0],sizeof(int32_t));
        j->selected=1;
    }
}

static int les_hits(const int *top, const int *ids, int k) {
    int hits=0;
    for (int a=0;a<k;++a)
        for(int b=0;b<8;++b)
            hits+=top[a]>=0 && top[a]==ids[b];
    return hits;
}
static void les_drain(void *arg) { (void)arg; }
static void les_end(void) {
    if(!les.valid) return;
    dispatch_sync_f(les.queue,NULL,les_drain);
    GGML_ASSERT(les.next==40 && les.gate==40);
    int raw=0,adj=0,prev=0,onTime=0,done=0,issued=0,correct=0,failed=0,readyHits=0;
    uint64_t pages=0;
    for(int l=1;l<40;++l) {
        les_job *j=&les.jobs[l];
        GGML_ASSERT(j->selected && j->sampled && j->ready);
        raw+=les_hits(j->raw,j->chosen,8);
        adj+=les_hits(j->corrected,j->chosen,8);
        if(les.seen) prev+=les_hits(j->last,j->chosen,8);
        if(j->ready<j->needed) {
            ++onTime;
            readyHits+=les_hits(j->corrected,j->chosen,8);
        }
        done+=j->finished && j->finished<j->needed;
        issued+=j->requested;
        correct+=les_hits(j->corrected,j->chosen,j->requested);
        failed+=j->failures;
        pages+=j->pages;
        memcpy(j->last,j->chosen,sizeof j->last);
        for(int e=0;e<256;++e)j->error[e]=j->actual[e]-j->predicted[e];
    }
    fprintf(stderr,"LES|%d|%d|%d|%d|%d|%d|%d|%d|%d|%llu|%d\n",
            les.seen++,raw,adj,prev,onTime,readyHits,done,issued,correct,(unsigned long long)pages,failed);
}
