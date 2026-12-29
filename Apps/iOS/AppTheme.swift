import SwiftUI

extension Color {
    static let nuvex = Color("AccentColor")
    static let nuvexContrast = Color(uiColor: .systemBackground)
}

struct Mark: View {
    @Environment(\.colorScheme) private var scheme
    var size: CGFloat = 30
    var body: some View {
        Canvas { context, rect in
            context.withCGContext { drawMark($0, size: rect.width, dark: scheme == .dark) }
        }.frame(width: size, height: size).accessibilityHidden(true)
    }
}
