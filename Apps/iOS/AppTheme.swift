import SwiftUI

extension Color {
    static let nuvex = Color("AccentColor")
    static let nuvexContrast = Color(uiColor: .systemBackground)

    // Neutral controls, a pale cyan user bubble, and teal links keep the conversation light.
    private static func conversational(_ light: (CGFloat, CGFloat, CGFloat), _ dark: (CGFloat, CGFloat, CGFloat)) -> Color {
        Color(uiColor: UIColor { traits in
            let rgb = traits.userInterfaceStyle == .dark ? dark : light
            return UIColor(red:rgb.0,green:rgb.1,blue:rgb.2,alpha:1)
        })
    }
    static let conversationAccent = conversational((0.24,0.24,0.26),(0.84,0.84,0.86))
    static let conversationOnAccent = Color(uiColor: .systemBackground)
    static let conversationText = conversational((0.17,0.18,0.19),(0.88,0.89,0.90))
    static let pageBackground = conversational((0.98,0.98,0.98),(0.09,0.10,0.11))
    static let conversationSurface = conversational((1,1,1),(0.15,0.16,0.17))
    static let conversationBubble = conversational((0.91,0.97,0.99),(0.12,0.23,0.27))
    static let conversationBubbleText = conversational((0.12,0.43,0.54),(0.69,0.88,0.94))
    static let conversationSend = conversational((0,0.66,0.91),(0.10,0.70,0.95))
    static let conversationLink = conversational((0.08,0.40,0.50),(0.43,0.78,0.88))
}

extension View {
    func pageListBackground() -> some View {
        scrollContentBackground(.hidden)
            .background(Color.pageBackground)
    }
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

enum TabIconPalette {
    static let selected = UIColor { traits in
        UIColor(white: traits.userInterfaceStyle == .dark ? 0.94 : 0.24, alpha: 1)
    }
    static let unselected = UIColor { traits in
        UIColor(white: traits.userInterfaceStyle == .dark ? 0.60 : 0.72, alpha: 1)
    }
    private static var icons = [String: UIImage]()

    static func image(_ symbol: String) -> UIImage {
        if let cached = icons[symbol] { return cached }
        let format = UIGraphicsImageRendererFormat()
        format.opaque = false
        let configuration = UIImage.SymbolConfiguration(pointSize: 28, weight: .regular)
        let image = UIGraphicsImageRenderer(size: CGSize(width: 32, height: 32), format: format).image { _ in
            guard let glyph = UIImage(systemName: symbol, withConfiguration: configuration) else { return }
            let scale = min(28 / glyph.size.width, 28 / glyph.size.height)
            let width = glyph.size.width * scale, height = glyph.size.height * scale
            glyph.draw(in: CGRect(x: (32-width)/2, y: (32-height)/2, width: width, height: height))
        }.withRenderingMode(.alwaysTemplate)
        icons[symbol] = image
        return image
    }
}
