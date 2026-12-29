import AppKit

// swiftc Apps/macOS/MenuBarMark.swift Scripts/RenderPhoneIcon.swift -o .build/RenderPhoneIcon
@main struct RenderPhoneIcon {
    static func main() throws {
        let size = 1024
        let ctx = CGContext(data:nil,width:size,height:size,bitsPerComponent:8,bytesPerRow:0,
            space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.setFillColor(CGColor.white)
        ctx.fill(CGRect(x:0,y:0,width:size,height:size))
        ctx.translateBy(x:512,y:512)
        ctx.scaleBy(x:40,y:-40)
        ctx.translateBy(x:-9,y:-9)
        ctx.setFillColor(CGColor.black)
        ctx.addPath(MenuBarMark.ribbonPath().cgPath)
        ctx.fillPath()
        let bitmap = NSBitmapImageRep(cgImage:ctx.makeImage()!)
        let png = bitmap.representation(using:.png,properties:[:])!
        for file in ["Apps/iOS/Assets.xcassets/AppIcon.appiconset/AppIcon.png", "Apps/macOS/AppIcon.png"] {
            try png.write(to:URL(fileURLWithPath:file),options:.atomic)
        }
    }
}
