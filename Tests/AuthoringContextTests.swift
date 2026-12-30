import Foundation

@main struct AuthoringContextTests {
    static func main() {
        let goal = "创建一个3d版本的俄罗斯方块游戏"
        let resumed = AuthoringContext(question: "继续", conversationRequests: [goal])
        precondition(resumed.requests == [goal, "继续"])
        precondition(resumed.prompt.contains(goal) && resumed.prompt.contains("继续"))
        precondition(resumed.requires3D)
        let many = AuthoringContext(question: "继续", conversationRequests: [goal] + (1...30).map { "调整 \($0)" })
        precondition(many.prompt.contains(goal) && many.prompt.contains("调整 30"))
        precondition(many.prompt.contains("[User request 2]\n调整 1"))
        let saved: [[String: Any]] = [["role":"user","content":goal], ["role":"assistant","content":"错误地做成星光收集"]]
        precondition(AuthoringContext(question: "继续", savedMessages: saved).requires3D)
        precondition(!AuthoringContext(question: "继续", conversationRequests: [], savedMessages: saved).prompt.contains(goal))
        precondition(!AuthoringContext(question: "改成二维版本", conversationRequests: [goal]).requires3D)
        precondition(AuthoringContext(question: "继续", conversationRequests: [goal, "继续"]).requests == resumed.requests)
        precondition(!resumed.prompt.contains("错误地做成星光收集"))
        print("PASS original goal, stopped-turn continuation, pinned history, latest dimensional correction and project context isolation")
    }
}
