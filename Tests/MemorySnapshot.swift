import Darwin

struct Snapshot: Encodable {
    let phys_footprint: UInt64
    let resident_size: UInt64

    static func read() throws -> Self {
        var info = task_vm_info_data_t()
        let size = MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: size) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { throw LocalFailure("task_info failed (\(status))") }
        return Self(phys_footprint: info.phys_footprint, resident_size: info.resident_size)
    }
}
