import CoreGraphics
import Foundation

// Use monochrome shading to match the current Nuvex icon in both appearances.
func drawMark(_ ctx: CGContext, size: CGFloat, dark: Bool = false) {
    let shades: [CGFloat] = dark ? [1, 0.85, 0.95, 0.8, 0.9, 1] : [0.08, 0.22, 0.14, 0.3, 0.18, 0.1]
    ctx.saveGState()
    defer { ctx.restoreGState() }
    ctx.scaleBy(x: size / 100, y: size / 100)
    ctx.translateBy(x: 50, y: 50)
    for i in 0..<6 {
        ctx.saveGState()
        ctx.rotate(by: CGFloat(i) * .pi / 3)
        ctx.move(to: CGPoint(x: 0, y: -11))
        ctx.addCurve(to: CGPoint(x: -4, y: -47), control1: CGPoint(x: -18, y: -17),
                     control2: CGPoint(x: -19, y: -38))
        ctx.addCurve(to: CGPoint(x: 18, y: -30), control1: CGPoint(x: 10, y: -54),
                     control2: CGPoint(x: 21, y: -45))
        ctx.addCurve(to: CGPoint(x: 9.53, y: -5.5), control1: CGPoint(x: 12, y: -23),
                     control2: CGPoint(x: 9.53, y: -13))
        ctx.closePath()
        ctx.clip()
        let shade = shades[i]
        let c1 = CGColor(gray: shade, alpha: 1)
        let c2 = CGColor(gray: shade * 0.58, alpha: 1)
        let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: [c1,c2] as CFArray, locations: [0,1])!
        ctx.drawLinearGradient(gradient, start: CGPoint(x: 8, y: -38), end: CGPoint(x: -9, y: -9),
                               options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
        ctx.restoreGState()
    }
}
