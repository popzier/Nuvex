// Included only by ReplayExperts.cpp's expansion build. Use both real
// routes and controlled switches that force replacement in every layer.
#include "Expand.h"

static void check_expansion(ggml_cgraph *graph, ggml_cplan &plan, ggml_threadpool *pool,
                            const std::array<ggml_tensor*,40> &ids,
                            const std::array<ggml_tensor*,40> &down,
                            int rows, const std::vector<Route> &routes) {
    size_t values = 0;
    auto compute = [&](bool reference) {
        for (auto d : down) {
            memset(d->src[1]->data, 0xff, ggml_nbytes(d->src[1]));
            memset(d->data, 0xff, ggml_nbytes(d));
        }
        plan.use_ref = reference;
        require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "compute");
    };
    auto compare = [&](const Route &route, int repeats) {
        for (int i=0; i<40; ++i) memcpy(ids[i]->data, route[i].data(), rows*8*sizeof(int32_t));
        compute(true);
        std::vector<float> ref;
        for (auto d : down) for (auto t : {d->src[1],d}) {
            auto begin = static_cast<float *>(t->data);
            ref.insert(ref.end(),begin,begin+ggml_nelements(t));
        }
        require(std::all_of(ref.begin(),ref.end(),[](float f){return std::isfinite(f);}),"nonfinite reference");
        for (int i=0; i<repeats; ++i) {
            compute(false);
            auto ptr = ref.data();
            for (auto d : down) for (auto t : {d->src[1],d}) {
                require(!memcmp(ptr,t->data,ggml_nbytes(t)),"expanded gate or down mismatch");
                ptr += ggml_nelements(t);
            }
            values += ref.size();
        }
    };
    require(!qwen_expand_configure(pool,1,3,1) && !qwen_expand_configure(pool,2049,1,1) &&
            !qwen_expand_configure(pool,72,4,1) && !qwen_expand_configure(pool,72,1,0),"budget guard");
#ifdef QWEN_FOLD
    require(!qwen_expand_configure(pool,128,3,1) && !qwen_expand_configure(pool,128,2,1),"gate only");
    const int all = 1;
    for (int planes : {1}) {
        const int mib = 15;
        const uint64_t groups = 24;
#else
    const int all = 3;
    for (int planes : {3,2,1}) {
        const int mib = planes == 3 ? 68 : planes == 2 ? 23 : 46;
        const uint64_t groups = (planes == 3 ? 80 : 40);
#endif
        require(qwen_expand_configure(pool,mib,planes,1),"attach");
        require(!qwen_expand_configure(pool,mib,planes,1),"double attach");
        compare(routes[0],1);
        require(!qwen_expand_read(pool).lookups,"inactive");
        qwen_expand_select(pool,true);
        Route ids0{}, ids1{};
        for (int l=0; l<40; ++l) for (int i=0; i<8*rows; ++i) {
            ids0[l][i] = (l*8 + i%8)%256;
            ids1[l][i] = (ids0[l][i] + 128)%256;
        }
        compare(ids0,2);
        auto s = qwen_expand_read(pool);
#ifdef QWEN_FOLD
        // Metadata is smaller than one 608 KiB slot. At this budget each
        // layer receives one or two slots, all filled in the first batch.
        const uint64_t slots = s.bytes / (608*1024);
        require(slots >= groups && slots <= 2*groups && s.occupied == slots*608*1024,"compact size");
#else
        const uint64_t slots = groups;
#endif
        require(s.packs == slots && s.hits == slots && s.lookups == 16*groups &&
                s.batches == 2*groups && !s.evictions && !s.resets, "cold fill and hit");
        compare(ids1,5);
        s = qwen_expand_read(pool);
        require(s.evictions == slots && s.packs == 2*slots && s.hits >= 2*slots &&
                s.occupied <= s.bytes && s.bytes <= (size_t(mib)<<20), "replacement and limits");
        if (planes == all) {
            for (const auto &route : routes) compare(route,2);
            auto *weight = planes == 3 ? down[0]->src[0] : down[0]->src[1]->src[0]->src[0];
            const auto saved = std::string(weight->name);
            ggml_set_name(weight,planes == 3 ? "blk.40.ffn_down_exps.weight" : "blk.24.ffn_gate_exps.weight");
            const auto batches = qwen_expand_read(pool).batches;
            compare(ids1,1);
            require(qwen_expand_read(pool).batches == batches+groups-1,"invalid layer fallback");
            ggml_set_name(weight,saved.c_str());
        }
        qwen_expand_select(pool,false);
        const auto total = qwen_expand_read(pool).lookups;
        compare(ids1,1);
        require(qwen_expand_read(pool).lookups == total,"suspend");
        require(qwen_expand_release(pool) && !qwen_expand_read(pool).bytes &&
                qwen_expand_release(pool),"release");
        compare(ids1,1);
    }
#ifdef QWEN_FOLD
    // Match the benchmark admission threshold. Start with distinct slots
    // and a tiny arena, then drive up competitors while keeping every live
    // slot pinned by the current batch.
    require(qwen_expand_configure(pool,15,1,4), "threshold attach");
    qwen_expand_select(pool,true);
    Route cold{}, pinned{};
    for (int l=0;l<40;++l) for (int i=0;i<8*rows;++i) {
        cold[l][i]=i;
        pinned[l][i]=i<2 ? i : 32+i%8;
    }
    compare(cold,3);
    auto stats=qwen_expand_read(pool);
    require(stats.batches==72 && !stats.packs && !stats.hits && !stats.occupied,"premature conversion");
    compare(cold,2);
    stats=qwen_expand_read(pool);
    require(stats.packs==stats.bytes/(608*1024) && stats.hits==stats.packs,"fourth use not cached");
    compare(pinned,6);
    auto final=qwen_expand_read(pool);
    require(final.hits==stats.hits+6*stats.packs && final.packs==stats.packs && !final.evictions,
            "hot competitor evicted a live slot");
    qwen_expand_select(pool,false);
    require(qwen_expand_release(pool),"threshold release");
#endif
    require(qwen_expand_configure_purgeable(pool,128,all,1), "purgeable attach");
    require(qwen_expand_resume(pool) == -1, "no unsolicited resume");
    for (bool discard : {false, true}) {
        qwen_expand_select(pool,true);
        compare(routes[0],2);
        require(!qwen_expand_suspend(pool,discard), "suspend while selected");
        qwen_expand_select(pool,false);
        auto before = qwen_expand_read(pool);
        require(before.occupied && qwen_expand_suspend(pool,discard) &&
                !qwen_expand_suspend(pool,discard), "suspend state");
        qwen_expand_select(pool,true);
        compare(routes[1],1);
        require(qwen_expand_read(pool).lookups == before.lookups, "touched unpinned data");
        int restored = qwen_expand_resume(pool);
        require(restored >= 0 && (!discard || restored == 0), "resume state");
        auto after = qwen_expand_read(pool);
        require(after.occupied == (restored ? before.occupied : 0) &&
                after.resets == before.resets + !restored, "purge invalidation");
        qwen_expand_select(pool,true);
        compare(routes[0],2);
        require(qwen_expand_read(pool).hits > after.hits, "no hits after resume");
        qwen_expand_select(pool,false);
    }
    require(qwen_expand_suspend(pool,false), "suspended teardown");
    printf("Expanded experts: %d rows, %zu FP32 values bitwise verified\n",rows,values);
}
