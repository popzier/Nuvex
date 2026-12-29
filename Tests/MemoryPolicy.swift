// Standalone macOS test without a model or the iOS static library.
// swiftc -O -whole-module-optimization -Xlinker -dead_strip -I Vendor/include \
//   Backends/LlamaCpp/Apple/Engine.swift Tests/MemoryPolicy.swift -o /tmp/qwen-memory-test
import Foundation

#if os(macOS)
// Swift retains the unused Engine actor's destructor through its metadata.
// Fail immediately if the policy test ever reaches native teardown.
@_cdecl("llama_free")
func unexpectedContextFree(_ pointer: OpaquePointer?) { fatalError("Unexpected context teardown") }
@_cdecl("llama_model_free")
func unexpectedModelFree(_ pointer: OpaquePointer?) { fatalError("Unexpected model teardown") }
#endif

@main
struct MemoryPolicyTests {
    static func main() {
        let model = "qwen4.gguf"
        let base = Sampling(mode: .cache, context: 4096, maxReply: 512,
                            temperature: 0.7, threads: 4, cacheMiB: 2048)
        var policy = MemoryPolicy()
        precondition(policy.prepare(base, modelID: model) == base)
        precondition(base.batchSize(isQwen4: true) == 16)

        // Backgrounding unloads the model. A warning after that unload does
        // not imply that the previously selected model caused the pressure.
        policy.release(memoryWarning: false)
        policy.release(memoryWarning: true)
        precondition(policy.notice(for: model) == nil)
        precondition(policy.prepare(base, modelID: model) == base)

        policy.release(memoryWarning: true)
        policy.release(memoryWarning: true)
        var expected = base
        expected.cacheMiB = 768
        precondition(policy.notice(for: model) != nil)
        precondition(policy.notice(for: "small.gguf") == nil)
        precondition(policy.prepare(base, modelID: "small.gguf") == base)
        precondition(policy.prepare(base, modelID: model) == expected)
        policy.release(memoryWarning: false)
        precondition(policy.prepare(base, modelID: model) == expected)

        // Benchmarks keep their specified settings and cannot advance the
        // interactive profile when interrupted by a warning.
        precondition(policy.prepare(base, modelID: model, benchmark: true) == base)
        policy.release(memoryWarning: true)
        precondition(policy.prepare(base, modelID: model) == expected)

        policy.release(memoryWarning: true)
        expected = base
        expected.mode = .cpu
        expected.batchLimit = 16
        precondition(policy.prepare(base, modelID: model) == expected)
        for size: UInt32 in [8, 4, 2, 1, 1] {
            policy.release(memoryWarning: true)
            expected.batchLimit = size
            precondition(policy.prepare(base, modelID: model) == expected)
        }

        // New reply, temperature, thread and context settings take effect
        // immediately even while the memory ceiling is active.
        var edited = Sampling(mode: .cache, context: 512, maxReply: 64,
                              temperature: 0, threads: 1, cacheMiB: 2048)
        let effective = policy.prepare(edited, modelID: model)
        edited.mode = .cpu
        edited.batchLimit = 1
        precondition(effective == edited)
        policy = MemoryPolicy()
        precondition(policy.prepare(base, modelID: model) == base)
        precondition(policy.notice(for: model) == nil)

        for mode in ComputeMode.allCases {
            let initial = Sampling(mode: mode, cacheMiB: 768)
            policy = MemoryPolicy()
            precondition(policy.prepare(initial, modelID: model) == initial)
            policy.release(memoryWarning: true)
            let next = policy.prepare(initial, modelID: model)
            var reference = initial
            reference.mode = .cpu
            if mode == .cpu || mode == .cache { reference.batchLimit = 16 }
            precondition(next == reference)
            precondition(next.batchSize(isQwen4: true) <= initial.batchSize(isQwen4: true))
        }
        print("Memory policy passed for model changes, repeated warnings, background, benchmarks and restore.")
    }
}
