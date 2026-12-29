import SwiftUI

enum Panel: String, Identifiable {
    case history, models, settings, project
    var id: String { rawValue }
}

struct ConversationKeyboardDismissal: ViewModifier {
    let focus: FocusState<Bool>.Binding

    func body(content: Content) -> some View {
        content
            .scrollDismissesKeyboard(.immediately)
            .simultaneousGesture(DragGesture(minimumDistance: 12).onChanged { value in
                if abs(value.translation.height) > abs(value.translation.width) {
                    focus.wrappedValue = false
                }
            })
    }
}

struct StudioFloatingSurface: ViewModifier {
    @Environment(\.accessibilityReduceTransparency) private var opaque

    @ViewBuilder func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 26, style: .continuous)
        if opaque {
            content.background(Color(uiColor: .secondarySystemBackground), in: shape)
        } else if #available(iOS 26.0, *) {
            content.glassEffect(.regular, in: shape)
        } else {
            content.background(.regularMaterial, in: shape)
        }
    }
}

struct ModelDestinationRow: View {
    @EnvironmentObject private var chat: LocalChat
    let settings: () -> Void

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                ModelMenu(compact: true, settings: settings)
                Text(chat.destination).font(.caption).foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 0) {
                ModelMenu(compact: true, settings: settings)
                Text(chat.destination).font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}
