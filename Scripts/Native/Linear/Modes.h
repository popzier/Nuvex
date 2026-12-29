#pragma once
namespace qwen_linear {
#ifdef QWEN_LINEAR_TRIAL
// Single-caller projection replay only. Configure between graphs.
static int policy;
static size_t seen, used;
extern "C" void qwen_stream_select(int mode);
extern "C" size_t qwen_stream_seen(void);
extern "C" size_t qwen_stream_shared(void);
extern "C" void qwen_stream_select(int mode) { policy=mode; seen=used=0; }
extern "C" size_t qwen_stream_seen(void) { return seen; }
extern "C" size_t qwen_stream_shared(void) { return used; }
#else
static constexpr int policy=3;
#endif

}
