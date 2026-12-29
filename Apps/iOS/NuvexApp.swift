import SwiftUI

@main
struct NuvexApp: App {
    @StateObject private var chat = LocalChat()
    var body: some Scene {
        WindowGroup {
            Group {
                #if DEBUG
                let env = ProcessInfo.processInfo.environment
                if ["QWEN_TEST_MODEL","QWEN_AGENT_OPEN","QWEN_BENCH","QWEN_SMOKE_PROMPT","QWEN_TEST_PANEL","QWEN_NATIVE_SMOKE","QWEN_PHONE_REGRESSION","QWEN_AGENT_SMOKE"].contains(where:{env[$0] != nil}) {
                    ChatView()
                } else { AppLibrary() }
                #else
                AppLibrary()
                #endif
            }.environmentObject(chat)
        }
    }
}
