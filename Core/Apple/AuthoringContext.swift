import Foundation

/// User intent is independent of Pi's tool history: interrupted drafts are rolled
/// back, but the user's original request must still survive a subsequent “继续”.
struct AuthoringContext {
    let requests: [String]
    let latest: String

    init(question: String, conversationRequests: [String]? = nil, savedMessages: [[String: Any]] = []) {
        latest = question
        let prior = conversationRequests ?? savedMessages.compactMap { message -> String? in
            guard message["role"] as? String == "user" else { return nil }
            if let text = message["content"] as? String { return text }
            let blocks = message["content"] as? [[String: Any]] ?? []
            return blocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
        }
        var values = [String]()
        for text in prior + [question] {
            let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty, values.last != text { values.append(text) }
        }
        requests = values
    }

    /// User requirements must not disappear with the rolling tool transcript.
    var prompt: String {
        return """
        USER GOALS (chronological; latest explicit corrections take priority):
        \(requests.enumerated().map { "[User request \($0.offset + 1)]\n" + $0.element }.joined(separator: "\n\n"))
        A continuation such as “继续” resumes the user's earlier unmet goal, including a stopped or failed turn. Existing source and demo code describe implementation state, not a substitute goal. Earlier assistant claims are not proof that the user request was fulfilled. Stopped drafts may have been rolled back; read current files before editing.
        """
    }

    var requires3D: Bool {
        // A later explicit dimensional change overrides the original dimension.
        for request in requests.reversed() {
            if request.localizedCaseInsensitiveContains("2d") || request.contains("二维") { return false }
            if request.localizedCaseInsensitiveContains("3d") || request.contains("三维") { return true }
        }
        return false
    }
}
