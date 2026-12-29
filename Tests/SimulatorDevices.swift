#if !os(iOS) || !targetEnvironment(simulator)
#error("The device probe runs only on the iOS simulator")
#endif
import Foundation
import Metal
import CoreML

// Enumerate devices only. No MTLBuffers, command queues, pipelines or MLModels.
func describe(_ name: String, _ devices: [MLComputeDevice]) {
    print("\(name).count=\(devices.count)")
    var engines = 0
    for (index, device) in devices.enumerated() {
        let prefix = "\(name)[\(index)]"
        switch device {
        case .cpu:
            print("\(prefix)=CPU")
        case .gpu(let gpu):
            print("\(prefix)=GPU name=\(gpu.metalDevice.name) registryID=\(gpu.metalDevice.registryID)")
        case .neuralEngine(let ane):
            engines += 1
            print("\(prefix)=NeuralEngine totalCoreCount=\(ane.totalCoreCount)")
        @unknown default:
            print("\(prefix)=\(device)")
        }
    }
    print("\(name).neuralEngineCount=\(engines)")
}

let info = ProcessInfo.processInfo
print("runtime=\(info.operatingSystemVersionString)")
print("simulator=\(info.environment["SIMULATOR_DEVICE_NAME"] ?? "unspecified")")
print("simulatorModel=\(info.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? "unspecified")")
print("processorCount=\(info.processorCount) activeProcessorCount=\(info.activeProcessorCount)")
print("physicalMemoryBytes=\(info.physicalMemory)")

if let gpu = MTLCreateSystemDefaultDevice() {
    print("MTLDevice.name=\(gpu.name)")
    print("MTLDevice.registryID=\(gpu.registryID)")
    print("MTLDevice.hasUnifiedMemory=\(gpu.hasUnifiedMemory)")
    print("MTLDevice.maxBufferLength=\(gpu.maxBufferLength)")
    print("MTLDevice.recommendedMaxWorkingSetSize=\(gpu.recommendedMaxWorkingSetSize)")
    print("MTLDevice.currentAllocatedSize=\(gpu.currentAllocatedSize)")
    print("MTLDevice.maxThreadgroupMemoryLength=\(gpu.maxThreadgroupMemoryLength)")
    let threads = gpu.maxThreadsPerThreadgroup
    print("MTLDevice.maxThreadsPerThreadgroup=\(threads.width)x\(threads.height)x\(threads.depth)")
    print("MTLDevice.supportsDynamicLibraries=\(gpu.supportsDynamicLibraries)")
    print("MTLDevice.supportsFunctionPointers=\(gpu.supportsFunctionPointers)")
    let families: [(String, MTLGPUFamily)] = [
        ("Apple1", .apple1), ("Apple2", .apple2), ("Apple3", .apple3),
        ("Apple4", .apple4), ("Apple5", .apple5), ("Apple6", .apple6),
        ("Apple7", .apple7), ("Apple8", .apple8), ("Apple9", .apple9),
        ("Common1", .common1), ("Common2", .common2), ("Common3", .common3),
        ("Mac2", .mac2), ("Metal3", .metal3)
    ]
    for (name, family) in families {
        print("MTLDevice.supportsFamily.\(name)=\(gpu.supportsFamily(family))")
    }
} else {
    print("MTLCreateSystemDefaultDevice=nil")
}
describe("MLComputeDevice.allComputeDevices", MLComputeDevice.allComputeDevices)
describe("MLModel.availableComputeDevices", MLModel.availableComputeDevices)
