import Foundation

// One child per resident model. Only stdin/stdout carry prompts and answers.
private struct WorkerRequest: Codable {
    let path: String
    let architecture: String
    let mode: String
    let call: MacCall
}

private struct WorkerUpdate: Codable {
    var progress: String?
    var partial: String?
    var result: Completion?
    var error: String?

    func send() {
        do {
            var data = try JSONEncoder().encode(self)
            data.append(10)
            try FileHandle.standardOutput.write(contentsOf:data)
        } catch { _exit(1) }
    }
}

enum InferenceWorker {
    static let argument = "--inference-worker"

    static func run(backend: any InferenceBackend = LlamaCppBackend()) async {
        let engine = backend
        while let line = readLine() {
            do {
                let request = try JSONDecoder().decode(WorkerRequest.self,from:Data(line.utf8))
                guard let mode = ComputeMode(rawValue:request.mode), let question = request.call.prompt else {
                    throw LocalFailure("推理参数无效")
                }
                let history = (request.call.history ?? []).compactMap {
                    $0.count == 2 ? Exchange(question:$0[0],answer:$0[1]) : nil
                }
                let settings = Sampling(mode:mode,context:8192,maxReply:3072,temperature:0,threads:4)
                let result = try await engine.generate(url:URL(fileURLWithPath:request.path),
                    architecture:request.architecture, history:history,question:question,
                    sampling:settings,stop:StopSignal()) { event in
                    switch event {
                    case .loading: break
                    case .reading(let n,let total):
                        WorkerUpdate(progress:"处理输入 \(n) / \(total)").send()
                    case .output(let text,let n):
                        if n == 1 || n % 4 == 0 { WorkerUpdate(progress:"已生成 \(n) token",partial:text).send() }
                    }
                }
                WorkerUpdate(result:result).send()
            } catch {
                await engine.unload()
                WorkerUpdate(error:error.localizedDescription).send()
            }
        }
        await engine.unload()
    }
}

@MainActor final class InferenceProcess {
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var lastProgress = ContinuousClock.now
    private var failure: String?

    init() throws {
        guard let url = Bundle.main.executableURL else { throw LocalFailure("找不到推理程序。") }
        process.executableURL = url
        process.arguments = [InferenceWorker.argument]
        process.standardInput = input
        process.standardOutput = output
        _ = fcntl(input.fileHandleForWriting.fileDescriptor,F_SETNOSIGPIPE,1)
        try process.run()
    }

    var running: Bool { process.isRunning && failure == nil }

    func close(force: Bool = false) {
        try? input.fileHandleForWriting.close()
        if force && process.isRunning { process.terminate() }
    }

    func generate(_ model: Installed, question: String, history: [Exchange], mode: ComputeMode,
                  stop: StopSignal, progress: (String,String?) -> Void) async throws -> Completion {
        let request = WorkerRequest(path:model.url.path,architecture:model.metadata.architecture,mode:mode.rawValue,
            call:MacCall(prompt:question,history:history.map { [$0.question,$0.answer] }))
        var data = try JSONEncoder().encode(request)
        data.append(10)
        let start = ContinuousClock.now
        lastProgress = start
        let watchdog = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for:.milliseconds(200)) } catch { return }
                if stop.stopped || lastProgress.duration(to:.now) > .seconds(45) || start.duration(to:.now) > .seconds(285) {
                    failure = stop.stopped ? "已停止推理" : "Mac 推理超时，已释放模型。请缩短输入或切换模型。"
                    close(force:true)
                    return
                }
            }
        }
        defer { watchdog.cancel() }
        let writer = input.fileHandleForWriting
        try await Task.detached { try writer.write(contentsOf:data) }.value
        for try await line in output.fileHandleForReading.bytes.lines {
            let update = try JSONDecoder().decode(WorkerUpdate.self,from:Data(line.utf8))
            lastProgress = .now
            if let text = update.progress { progress(text,update.partial) }
            if let result = update.result { return result }
            if let error = update.error { throw LocalFailure(error) }
        }
        throw LocalFailure(failure ?? "推理进程意外退出，请切换推理方式或模型后重试。")
    }
}
