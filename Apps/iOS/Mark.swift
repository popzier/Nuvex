import CoreGraphics

// The same folded N as the app icon, in the 18-point menu bar coordinate space.
func drawMark(_ ctx: CGContext, size: CGFloat, dark: Bool = false) {
    ctx.saveGState()
    defer { ctx.restoreGState() }
    ctx.scaleBy(x: size / 18, y: size / 18)
    ctx.setFillColor(gray: dark ? 0.95 : 0.1, alpha: 1)
    ctx.move(to: CGPoint(x: 1, y: 3.5))
    ctx.addCurve(to: CGPoint(x: 2.5, y: 2), control1: CGPoint(x: 1, y: 2.5), control2: CGPoint(x: 1.5, y: 2))
    ctx.addLine(to: CGPoint(x: 5.5, y: 2))
    ctx.addLine(to: CGPoint(x: 17, y: 13.5))
    ctx.addLine(to: CGPoint(x: 17, y: 14.5))
    ctx.addCurve(to: CGPoint(x: 15.5, y: 16), control1: CGPoint(x: 17, y: 15.5), control2: CGPoint(x: 16.5, y: 16))
    ctx.addLine(to: CGPoint(x: 12.5, y: 16))
    ctx.addLine(to: CGPoint(x: 1, y: 4.5))
    ctx.closePath()
    ctx.addLines(between: [CGPoint(x: 1, y: 6.5), CGPoint(x: 5.5, y: 11),
                           CGPoint(x: 5.5, y: 15), CGPoint(x: 1, y: 17)])
    ctx.closePath()
    ctx.addLines(between: [CGPoint(x: 17, y: 11.5), CGPoint(x: 12.5, y: 7),
                           CGPoint(x: 12.5, y: 3), CGPoint(x: 17, y: 1)])
    ctx.closePath()
    ctx.fillPath()
}
