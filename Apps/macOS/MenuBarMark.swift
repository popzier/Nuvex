import AppKit

enum MenuBarMark {
    // The gaps at the two folds keep the ribbon legible at menu-bar size.
    static let image: NSImage = {
        let mark = NSImage(size:NSSize(width:18,height:18),flipped:true) { _ in
            let path = ribbonPath()
            NSColor.white.setFill()
            path.fill()
            return true
        }
        mark.isTemplate = false
        return mark
    }()

    static func ribbonPath() -> NSBezierPath {
        let path = NSBezierPath()
        path.move(to:NSPoint(x:1,y:3.5))
        path.curve(to:NSPoint(x:2.5,y:2), controlPoint1:NSPoint(x:1,y:2.5), controlPoint2:NSPoint(x:1.5,y:2))
        path.line(to:NSPoint(x:5.5,y:2))
        path.line(to:NSPoint(x:17,y:13.5))
        path.line(to:NSPoint(x:17,y:14.5))
        path.curve(to:NSPoint(x:15.5,y:16), controlPoint1:NSPoint(x:17,y:15.5), controlPoint2:NSPoint(x:16.5,y:16))
        path.line(to:NSPoint(x:12.5,y:16))
        path.line(to:NSPoint(x:1,y:4.5))
        path.close()

        path.move(to:NSPoint(x:1,y:6.5))
        path.line(to:NSPoint(x:5.5,y:11))
        path.line(to:NSPoint(x:5.5,y:15))
        path.line(to:NSPoint(x:1,y:17))
        path.close()

        path.move(to:NSPoint(x:17,y:11.5))
        path.line(to:NSPoint(x:12.5,y:7))
        path.line(to:NSPoint(x:12.5,y:3))
        path.line(to:NSPoint(x:17,y:1))
        path.close()
        return path
    }
}
