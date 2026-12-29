// Regenerate only the prompts used for offline copy-policy tests.
#if !targetEnvironment(simulator)
#error("Simulator vocabulary check only")
#endif
import Foundation
import llama

@main
struct ProbePrompts {
    struct Record: Decodable {
        let question: String
        let input: Int
    }
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 4 else { throw LocalFailure("Expected model and two probe logs") }
        llama_backend_init()
        defer { llama_backend_free() }
        var p = llama_model_default_params()
        p.vocab_only = true
        p.n_gpu_layers = 0
        guard let model = llama_model_load_from_file(args[1], p) else { throw LocalFailure("Cannot load vocabulary") }
        defer { llama_model_free(model) }
        guard let vocab = llama_model_get_vocab(model) else { throw LocalFailure("No vocabulary") }
        var ids: [String:[llama_token]] = [:]
        for path in args[2...] {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            for rec in try JSONDecoder().decode([Record].self, from: data) {
                let prompt = try ChatTemplate.make(vocab: vocab, qwen4: true, history: [],
                                                   question: rec.question, budget: 768)
                guard prompt.ids.count == rec.input else { throw LocalFailure("Input length mismatch") }
                ids[rec.question] = prompt.ids
            }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        FileHandle.standardOutput.write(try encoder.encode(ids) + Data([10]))
    }
}
