import SwiftUI

enum Panel: String, Identifiable {
    case history, models, settings, project
    var id: String { rawValue }
}

struct ConversationKeyboardDismissal: ViewModifier {
    let focus: FocusState<Bool>.Binding

    func body(content: Content) -> some View {
        content
            .scrollDismissesKeyboard(.interactively)
            .contentShape(Rectangle())
            .onTapGesture { focus.wrappedValue = false }
    }
}

struct StudioFloatingSurface: ViewModifier {
    var interactive = false
    @Environment(\.accessibilityReduceTransparency) private var opaque

    @ViewBuilder func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 26, style: .continuous)
        if opaque {
            content.background(Color(uiColor: .secondarySystemBackground), in: shape)
        } else if #available(iOS 26.0, *) {
            content.glassEffect(interactive ? .regular.interactive() : .regular, in: shape)
        } else {
            content.background(.regularMaterial, in: shape)
        }
    }
}

struct ModelDestinationRow: View {
    let settings: () -> Void

    var body: some View {
        ModelMenu(compact: true, settings: settings)
    }
}

private struct ConversationScrollMetrics: Equatable {
    var height: CGFloat = 0
    var bottom: CGFloat = 0
}

private struct ConversationScrollPreference: PreferenceKey {
    static var defaultValue = ConversationScrollMetrics()
    static func reduce(value: inout ConversationScrollMetrics, nextValue: () -> ConversationScrollMetrics) {
        let next = nextValue()
        if next.height > 0 { value = next }
    }
}

struct ConversationScrollView<Content: View>: View {
    @EnvironmentObject private var chat: LocalChat
    @Namespace private var coordinates
    @State private var following = true
    @State private var dragging = false
    @State private var nearBottom = true
    @State private var contentHeight: CGFloat = 0
    @State private var headingToBottom = false
    @ViewBuilder let content: () -> Content

    var body: some View {
        GeometryReader { viewport in
            ScrollViewReader { reader in
                ScrollView {
                    VStack(spacing: 0) {
                        content()
                        Color.clear.frame(height: 1).id("conversation-end")
                    }
                    .background {
                        GeometryReader { geometry in
                            Color.clear.preference(key: ConversationScrollPreference.self,
                                value: ConversationScrollMetrics(height: geometry.size.height,
                                    bottom: geometry.frame(in: .named(coordinates)).maxY))
                        }
                    }
                }
                .coordinateSpace(name: coordinates)
                .simultaneousGesture(DragGesture(minimumDistance: 8)
                    .onChanged { value in
                        dragging = true; following = false
                        headingToBottom = value.translation.height < 0
                    }
                    .onEnded { _ in dragging = false; following = nearBottom && headingToBottom })
                .onPreferenceChange(ConversationScrollPreference.self) { metrics in
                    let resized = metrics.height != contentHeight
                    contentHeight = metrics.height
                    nearBottom = metrics.bottom <= viewport.size.height + 60
                    if !dragging && nearBottom && headingToBottom { following = true }
                    if following && !dragging && resized {
                        DispatchQueue.main.async {
                            if following && !dragging { reader.scrollTo("conversation-end", anchor: .bottom) }
                        }
                    }
                }
                .onChange(of: chat.conversation.messages.last?.id, initial: true) { _, _ in
                    following = true
                    DispatchQueue.main.async {
                        if following && !dragging { reader.scrollTo("conversation-end", anchor: .bottom) }
                    }
                }
                .onChange(of: chat.conversation.id) { _, _ in
                    following = true
                    DispatchQueue.main.async {
                        if following && !dragging { reader.scrollTo("conversation-end", anchor: .bottom) }
                    }
                }
                .onChange(of: viewport.size.height) { _, _ in
                    if following && !dragging { reader.scrollTo("conversation-end", anchor: .bottom) }
                }
                .overlay(alignment: .bottom) {
                    if !following && !nearBottom {
                        Button {
                            following = true
                            withAnimation(.easeOut(duration: 0.2)) { reader.scrollTo("conversation-end", anchor: .bottom) }
                        } label: {
                            Image(systemName: "arrow.down").font(.body.weight(.semibold))
                                .frame(width: 44, height: 44)
                                .background(.regularMaterial, in: Circle())
                        }
                        .buttonStyle(.plain).foregroundStyle(Color.conversationText)
                        .accessibilityLabel("回到最新消息").accessibilityIdentifier("chat.scroll.latest")
                        .padding(.bottom, 8)
                    }
                }
            }
        }
    }
}
