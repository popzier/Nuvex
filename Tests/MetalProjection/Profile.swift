// Independent iOS simulator probe. Both kernels project the actual captured
// Q8_K rows against every Q4_Kx8 output weight. No CPU/GPU fallback.
#if !targetEnvironment(simulator) || !QWEN_METAL_PROJECTION
#error("Build with Scripts/check-metal-projection.sh")
#endif
import Foundation
import Metal

private let columns = 248_320
private let rows = 4
private let half = columns / 2
private let group = 128
private let inputBytes = rows * 8 * 292
private let outputBytes = rows * columns * MemoryLayout<Float>.stride
private let samples = 3
private let startTime = ProcessInfo.processInfo

private func metric(_ line: String) { fputs("PROJECTION \(line)\n", stderr) }

private func stats(_ measure: [Double]) -> String {
    let t = measure.sorted()
    let values = [t[0], t[t.count / 2], t[t.count - 1]].map { String(format: "%.4f", $0) }
    return "n=\(t.count) min/median/max ms " + values.joined(separator: "/")
}

private func runGPU(_ queue: MTLCommandQueue, pipeline: MTLComputePipelineState,
                    alongside: () -> Void = {}, encode: (MTLComputeCommandEncoder) -> Void) throws {
    guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
        throw LocalFailure("Cannot allocate a Metal command buffer")
    }
    encoder.setComputePipelineState(pipeline)
    encode(encoder)
    encoder.endEncoding()
    command.commit()
    alongside()
    command.waitUntilCompleted()
    if let error = command.error { throw error }
    guard command.status == .completed else { throw LocalFailure("Incomplete Metal computation") }
}

func profileMetal() throws {
    let count = Int(qwen_output_count())
    guard count >= 32, let weights = qwen_output_data(0), let inputs = qwen_output_data(1),
          let reference = qwen_output_data(2), let cpu = qwen_output_data(3)?.assumingMemoryBound(to: Double.self),
          let path = ProcessInfo.processInfo.environment["QWEN_MSL"],
          let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
        throw LocalFailure("Missing verification samples or Metal device")
    }
    metric("CPU \(stats(Array(UnsafeBufferPointer(start: cpu, count: count))))")
    metric("\(gpu.name) maxBufferLength=\(gpu.maxBufferLength) unified=\(gpu.hasUnifiedMemory) Apple2=\(gpu.supportsFamily(.apple2)) Apple3=\(gpu.supportsFamily(.apple3))")
    let options = MTLCompileOptions()
    options.fastMathEnabled = false
    let lib = try gpu.makeLibrary(source: String(contentsOfFile: path, encoding: .utf8), options: options)
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let function = lib.makeFunction(name: name) else { throw LocalFailure("Missing kernel \(name)") }
        let state = try gpu.makeComputePipelineState(function: function)
        guard state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= group else {
            throw LocalFailure("Unsupported execution width for \(name)")
        }
        return state
    }
    let weightBytes = half * 1152
    guard gpu.maxBufferLength >= half * 1184, half % group == 0,
          let first = gpu.makeBuffer(bytes: weights, length: weightBytes, options: .storageModeShared),
          let second = gpu.makeBuffer(bytes: weights + weightBytes, length: weightBytes, options: .storageModeShared),
          let x = gpu.makeBuffer(length: inputBytes, options: .storageModeShared),
          let dst = gpu.makeBuffer(length: outputBytes, options: .storageModeShared) else {
        throw LocalFailure("Unsupported Metal buffer size")
    }
    let grid = MTLSize(width: group, height: 1, depth: 1)
    let buffers = [first, second]
    func check(_ name: String, _ w: [MTLBuffer], lanes: Int) throws {
        let kernel = try pipeline(name)
        var times = [Double]()
        for trial in 0..<(4*samples) {
            let sample = trial % samples
            memset(dst.contents(), 0xff, outputBytes)
            // Timed region includes copying activations, submission and wait.
            // The weight upload and CPU reference comparison are outside.
            let start = startTime.systemUptime
            memcpy(x.contents(), inputs + sample * inputBytes, inputBytes)
            try runGPU(queue, pipeline: kernel) { encoder in
                encoder.setBuffer(x, offset: 0, index: 1)
                encoder.setBuffer(dst, offset: 0, index: 2)
                for (i, buffer) in w.enumerated() {
                    var base = UInt32(half*i)
                    encoder.setBuffer(buffer, offset: 0, index: 0)
                    encoder.setBytes(&base, length: 4, index: 3)
                    let dims = MTLSize(width: half * lanes / group, height: 1, depth: 1)
                    encoder.dispatchThreadgroups(dims, threadsPerThreadgroup: grid)
                }
            }
            let ms = (startTime.systemUptime - start)*1000
            guard memcmp(dst.contents(), reference + sample * outputBytes, outputBytes) == 0 else {
                throw LocalFailure("\(name) disagrees with CPU, sample \(sample), trial \(trial)")
            }
            if trial >= samples { times.append(ms) }
        }
        metric("\(name) \(samples) samples x \(columns*rows) FP32 values bitwise identical, \(stats(times))")
    }
    try check("projection", buffers, lanes: 4)
    // Interleave the four work splits so each sees the same three inputs.
    // CPU and GPU never write to the same allocation concurrently.
    let direct = try pipeline("projection")
    let cpuOut = UnsafeMutablePointer<Float>.allocate(capacity: rows*columns)
    defer { cpuOut.deallocate() }
    var splitTimes = [[Double]](repeating: [], count: 4)
    for i in 0..<(4*samples) {
        let sample = i % samples
        let activation = inputs + sample * inputBytes
        for j in 0..<4 {
            let part = (i + j) % 4
            let end = part * (columns / 16)
            memset(cpuOut, 0xff, outputBytes)
            memset(dst.contents(), 0xff, outputBytes)
            let start = startTime.systemUptime
            if end == 0 {
                qwen_output_tail(0, activation, cpuOut)
            } else {
                memcpy(x.contents(), activation, inputBytes)
                try runGPU(queue, pipeline: direct, alongside: {
                    qwen_output_tail(Int32(end), activation, cpuOut)
                }) { enc in
                    var zero: UInt32 = 0
                    enc.setBuffer(first, offset: 0, index: 0)
                    enc.setBuffer(x, offset: 0, index: 1)
                    enc.setBuffer(dst, offset: 0, index: 2)
                    enc.setBytes(&zero, length: 4, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: end*4/group, height: 1, depth: 1),
                                             threadsPerThreadgroup: grid)
                }
                for row in 0..<rows {
                    memcpy(cpuOut + row*columns, dst.contents() + row*columns*4, end*4)
                }
            }
            let elapsed = (startTime.systemUptime - start)*1000
            guard memcmp(cpuOut, reference + sample * outputBytes, outputBytes) == 0 else {
                throw LocalFailure("Split projection differs from CPU at sample \(sample)")
            }
            if i >= samples { splitTimes[part].append(elapsed) }
        }
    }
    for (part, times) in splitTimes.enumerated() {
        metric("GCD CPU and Metal GPU=\(part)/16 bitwise identical, \(stats(times))")
    }
    let trans = try pipeline("transpose")
    let transposed = try buffers.map { input -> MTLBuffer in
        guard let out = gpu.makeBuffer(length: half*1184, options: .storageModeShared) else {
            throw LocalFailure("No room for transposed weights")
        }
        try runGPU(queue, pipeline: trans) { encoder in
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(out, offset: 0, index: 1)
            encoder.dispatchThreadgroups(MTLSize(width: half/group, height: 1, depth: 1), threadsPerThreadgroup: grid)
        }
        return out
    }
    try check("linear", transposed, lanes: 1)
}
