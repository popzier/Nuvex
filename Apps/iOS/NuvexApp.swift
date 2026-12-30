import SwiftUI

@main
struct NuvexApp: App {
    @StateObject private var chat = LocalChat()
    @Environment(\.scenePhase) private var phase

    init() {
        let selected = TabIconPalette.selected
        let unselected = TabIconPalette.unselected
        let bar = UITabBar.appearance()
        func colors(_ appearance: UITabBarAppearance) {
            for layout in [appearance.stackedLayoutAppearance, appearance.inlineLayoutAppearance,
                           appearance.compactInlineLayoutAppearance] {
                layout.normal.iconColor = unselected
                layout.normal.titleTextAttributes[.foregroundColor] = unselected
                layout.selected.iconColor = selected
                layout.selected.titleTextAttributes[.foregroundColor] = selected
            }
        }
        let standard = bar.standardAppearance.copy()
        colors(standard)
        let edge = (bar.scrollEdgeAppearance ?? bar.standardAppearance).copy()
        colors(edge)
        bar.standardAppearance = standard
        bar.scrollEdgeAppearance = edge
        bar.tintColor = selected
        bar.unselectedItemTintColor = unselected
    }

    var body: some Scene {
        WindowGroup {
            Group {
                #if DEBUG
                let env = ProcessInfo.processInfo.environment
                if ["NUVEX_SCROLL_CHECK","QWEN_TEST_MODEL","QWEN_AGENT_OPEN","QWEN_BENCH","QWEN_SMOKE_PROMPT","QWEN_TEST_PANEL","QWEN_NATIVE_SMOKE","QWEN_PHONE_REGRESSION","QWEN_AGENT_SMOKE"].contains(where:{env[$0] != nil}) {
                    ChatView()
                } else { AppLibrary() }
                #else
                AppLibrary()
                #endif
            }.environmentObject(chat)
                .onChange(of: phase) { _, state in chat.sceneChanged(state) }
        }
    }
}
