// Simulator-only replay of real per-layer expert IDs and GGUF weights.
// Synthetic hidden vectors isolate routing and expert execution. No model
// correctness or output-rate claims are based on this microbenchmark.
#include "ggml-cpu.h"
#include "gguf.h"
#include "Depth.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <string>

extern "C" void qwen_set_schedule(int);
extern "C" unsigned qwen_multis_used(void);
static void require(bool ok, const char *msg) {
    if (!ok) { fprintf(stderr, "Replay error: %s\n", msg); std::exit(1); }
}

using Route = std::array<std::array<int32_t,32>,40>;
static std::vector<Route> read_routes(const char *path, int rows, int count) {
    std::ifstream input(path);
    std::vector<Route> result;
    while (int(result.size()) < count) {
        Route route = {};
        int width = 0;
        for (int i=0; i<40; ++i) {
            std::string line;
            int layer, pos = 0;
            size_t bytes;
            require(bool(std::getline(input,line)) &&
                    sscanf(line.c_str(), "EXPERT|%d|%zu|%n", &layer, &bytes, &pos) == 2 &&
                    layer == i && pos && bytes > 0, "expert record");
            std::string ids = line.substr(pos);
            if (!i) width = int(ids.size())/2;
            require(width >= 8 && width <= 32 && width%8 == 0 && 2*width == int(ids.size()), "bad width");
            for (int j = 0; j < width; ++j) route[i][j] = std::stoi(ids.substr(2*j,2),nullptr,16);
        }
        if (width == rows*8) result.push_back(route);
    }
    return result;
}

#ifdef QWEN_EXPAND
#include "ExpandGraph.h"
#endif

int main(int argc, char **argv) {
#ifdef QWEN_EXPAND
    require(argc == 4,"model trace rows");
    const int count = 4;
    const int rows = std::atoi(argv[3]);
#else
    require(argc >= 7, "model trace rows batches mode0 mode1 ...");
    const int rows = std::atoi(argv[3]), count = std::atoi(argv[4]);
#endif
    require(rows>=2 && rows<=4 && count>=4 && count<=48,"size");
    auto routes = read_routes(argv[2], rows, count);
    ggml_cpu_init();
    ggml_context *meta = nullptr;
    gguf_context *gguf = gguf_init_from_file(argv[1], {true,&meta});
    require(gguf && meta, "gguf");
    int fd = open(argv[1], O_RDONLY);
    struct stat file;
    require(fd>=0 && !fstat(fd,&file), "main file");
    char *map = static_cast<char *>(mmap(nullptr,file.st_size,PROT_READ,MAP_PRIVATE,fd,0));
    close(fd);
    require(map!=MAP_FAILED, "map");
    auto weight = [&](int layer, const char *key) {
        std::string name = "blk."+std::to_string(layer)+".ffn_"+key+"_exps.weight";
        int64_t id = gguf_find_tensor(gguf,name.c_str());
        ggml_tensor *w = ggml_get_tensor(meta,name.c_str());
        require(id>=0 && w && w->ne[2]==256, "tensor");
        size_t offset = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf,id);
        require(offset <= size_t(file.st_size) && ggml_nbytes(w) <= size_t(file.st_size)-offset,"range");
        w->data = map + offset;
        return w;
    };
    auto cfg = ggml_threadpool_params_default(8);
    cfg.poll = 1;
    auto pool = ggml_threadpool_new(&cfg);
    require(pool,"pool");
    qwen_depth_enable(pool,true);
    auto *ctx = ggml_init({64u<<20,nullptr,false});
    auto *graph = ggml_new_graph(ctx);
    std::array<ggml_tensor*,40> ids, down;
    std::mt19937 rng(345);
    for (int layer=0;layer<40;++layer) {
        auto *in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, rows);
        for (int i=0; i<2048*rows; ++i) static_cast<float *>(in->data)[i]=(int(rng()%2047)-1023)/2048.f;
        ids[layer] = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,rows);
        auto *g = ggml_mul_mat_id(ctx,weight(layer,"gate"),in,ids[layer]);
        auto *u = ggml_mul_mat_id(ctx,weight(layer,"up"),in,ids[layer]);
        auto *z = ggml_swiglu_split(ctx,g,u);
        down[layer] = ggml_mul_mat_id(ctx,weight(layer,"down"),z,ids[layer]);
        ggml_build_forward_expand(graph,down[layer]);
    }
    auto plan = ggml_graph_plan(graph,8,pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
#ifdef QWEN_EXPAND
    check_expansion(graph, plan, pool, ids, down, rows, routes);
#else
    std::vector<int> modes;
    for (int j=5;j<argc;++j) {
        int mode = std::atoi(argv[j]);
        require(mode >= 0 && mode < 4, "mode");
        modes.push_back(mode);
    }
    require(count % modes.size() == 0, "unbalanced replay");
    std::vector<std::vector<double>> times(modes.size());
    const size_t nbytes = rows*8*2048*4;
    std::vector<uint8_t> reference(count*40*nbytes);
    // Untimed unfused reference, followed by a warm-up of all weights.
    // Matrix controls use separate lookup tables, so warm both modes.
    // Rotate the measured modes so each
    // sees all batches exactly once and starts equally often.
#ifdef QWEN_MATRIX_REPLAY
    require(modes == std::vector<int>{0, 1}, "matrix control and candidate required");
    const int ref = -3;
#else
    const int ref = -2;
#endif
    for (int r=ref;r<int(modes.size());++r) {
        plan.use_ref = r == ref;
        for (int k=0;k<count;++k) {
            const int number = r<0 ? 0 : (k+r)%modes.size();
            for (int i=0;i<40;++i) {
                memcpy(ids[i]->data,routes[k][i].data(),rows*8*sizeof(int32_t));
                memset(down[i]->data,0xff,nbytes);
            }
#ifdef QWEN_GATE_SIGNS
            qwen_set_schedule(r == ref ? 0 : r < 0 ? r : modes[number]);
#elif defined(QWEN_MATRIX_REPLAY)
            qwen_set_schedule(r == -1 ? -1 : r < 0 ? 0 : modes[number]);
#else
            qwen_set_schedule(r<0 ? 0 : modes[number]);
#endif
            auto start=std::chrono::steady_clock::now();
            require(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"compute");
            auto end=std::chrono::steady_clock::now();
            if (r>=0) times[number].push_back(std::chrono::duration<double,std::milli>(end-start).count());
            for (int i=0;i<40;++i) {
                auto *dest = &reference[(k*40+i)*nbytes];
                if (r == ref) {
                    const auto *values = static_cast<float *>(down[i]->data);
                    require(std::all_of(values, values+nbytes/4, [](float v){return std::isfinite(v);}),"nonfinite reference");
                    memcpy(dest,down[i]->data,nbytes);
                }
                else require(!memcmp(dest,down[i]->data,nbytes),"mismatch with reference");
            }
        }
    }
    const unsigned used = qwen_multis_used();
#ifdef QWEN_GATE_SIGNS
    require(used == 3u, "unexpected IQ2 single activation count or shape");
#elif defined(QWEN_MATRIX_REPLAY)
    const unsigned expected = rows == 2 ? 7 : rows == 3 ? 7 + 8 + 32 + 128 + 512 : 2047;
    require(used == expected, "unexpected paired/multi matrix dispatch");
#else
    require(used == (rows >= 3 ? 3 : 0), "unexpected multi-input path");
#endif
    printf("verified %zu FP32 values per mode, dispatched gate/down mask %u\n", reference.size()/4,used);
    for (size_t i=0;i<modes.size();++i) {
        auto &t=times[i];
#ifdef QWEN_MATRIX_REPLAY
        printf("MATRIX|%d|%d|%d", rows, count, modes[i]);
        for (double value : t) printf("|%.6f", value);
        puts("");
#endif
        std::sort(t.begin(),t.end());
        double trimmed=0;
        for (int j=count/4;j<count-count/4;++j) trimmed+=t[j];
        printf("rows=%d n=%d mode=%3d  p25 %.3f median %.3f p75 %.3f middle %.3f ms\n",
               rows,count,modes[i],t[count/4],(t[count/2]+t[(count-1)/2])/2,t[count*3/4],trimmed/(count-2*(count/4)));
    }
#endif
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    ggml_free(meta);
    gguf_free(gguf);
    munmap(map,file.st_size);
}
