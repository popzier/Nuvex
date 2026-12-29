// A separate projection on the captured data. Keep CPU workers independent
// of the Metal buffer, and apply the same scheduling to the CPU-only control.
#include "Capture.h"
#include "repack.h"
#include "MultiQ4.h"
#include <dispatch/dispatch.h>

namespace {
constexpr int columns = 248320;
constexpr int pieces = 32;
struct Work {
    const char *weights;
    const void *inputs;
    int first;
    float *out;
};

void tile(void *opaque, size_t piece) {
    const auto &job = *static_cast<const Work *>(opaque);
    const int groups = (columns - job.first) / 32;
    const int begin = job.first + int(piece * groups / pieces) * 32;
    const int end = job.first + int((piece + 1) * groups / pieces) * 32;
    if (begin < end)
        qwen_multi4::multiply(2048, job.out + begin, columns, job.weights + begin * 1152,
                              job.inputs, end - begin, 4);
}
}

extern "C" void qwen_output_tail(int first, const void *inputs, float *out) {
    Work job{static_cast<const char *>(qwen_output_data(0)), inputs, first, out};
    dispatch_apply_f(pieces, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, tile);
}
