import SwiftUI

// The manifest keeps user overrides. A generated app can describe an icon in
// its first source line without executing its script when the desktop opens.
extension IconDesign {

    static func parse(_ line: Substring) -> IconDesign? {
        let words = line.split(whereSeparator: { $0.isWhitespace })
        guard words.count == 4, words[0] == "//", words[1] == "@icon",
              words[2].count <= 64, UIImage(systemName: String(words[2])) != nil,
              ["aqua","orange","violet","mint","rose","indigo","sky"].contains(words[3]) else { return nil }
        return IconDesign(symbol: String(words[2]), palette: String(words[3]))
    }

    static func automatic(for app: MiniApp, hint: String = "") -> IconDesign {
        let meaning = app.name + " " + String(hint.prefix(512))
        let rules: [([String],String,String)] = [
            (["饮水","喝水","水杯"],"drop.fill","aqua"),
            (["计数","次数"],"number","orange"),
            (["点我","按钮","点击"],"cursorarrow.click","violet"),
            (["记账","预算","开销"],"wallet.pass.fill","mint"),
            (["待办","清单","任务"],"checkmark.circle.fill","sky"),
            (["番茄","计时","时钟"],"timer","rose"),
            (["跑步","运动","健身"],"figure.run","orange"),
            (["日历","日程","打卡"],"calendar","rose"),
            (["照片","相册"],"photo.on.rectangle.angled","sky"),
            (["阅读","读书"],"book.fill","indigo"),
            (["天气"],"cloud.sun.fill","sky"),
            (["笔记","日记"],"pencil.and.list.clipboard","mint")
        ]
        if app.icon == "💧" { return IconDesign(symbol:"drop.fill", palette:"aqua") }
        if app.icon == "🔢" { return IconDesign(symbol:"number", palette:"orange") }
        for (words, symbol, palette) in rules where words.contains(where: { meaning.contains($0) }) {
            return IconDesign(symbol: symbol, palette: palette)
        }
        if let match = hint.firstMatch(of: #/Icon\(["']([A-Za-z0-9.]+)["']/#),
           UIImage(systemName: String(match.1)) != nil {
            return IconDesign(symbol: String(match.1), palette: "indigo")
        }
        let palettes = ["aqua","orange","violet","mint","rose","indigo","sky"]
        return IconDesign(symbol: app.native ? "square.3.layers.3d" : "globe",
                          palette: palettes[Int(app.id.uuid.0) % palettes.count])
    }

    // Resolve collisions oldest-first. Keep the assigned design when a neighbour is deleted.
    func distinct(from used: Set<String>, seed: UInt8) -> IconDesign {
        guard used.contains(key) else { return self }
        let variants: [String]
        switch symbol {
        case "number", "number.circle", "number.circle.fill", "plus.forwardslash.minus":
            variants = ["plusminus", "circle.grid.3x3.fill", "number"]
        case "plusminus", "circle.grid.3x3.fill":
            variants = ["circle.grid.3x3.fill", "number", "plusminus"]
        default: variants = [symbol]
        }
        let options = ["orange", "indigo", "rose", "sky", "mint", "violet", "aqua"]
        for offset in 0..<(options.count * variants.count) {
            let choice = options[(Int(seed) + offset) % options.count]
            let candidate = IconDesign(symbol: variants[offset % variants.count], palette: choice)
            if choice != palette && !used.contains(candidate.key)
                && !used.contains(where: { $0.hasPrefix(variants[offset % variants.count] + ".") }) {
                return candidate
            }
        }
        for choice in options where choice != palette {
            let candidate = IconDesign(symbol: symbol, palette: choice)
            if !used.contains(candidate.key) { return candidate }
        }
        return self
    }

    var key: String {
        let family: String
        switch symbol {
        case "number", "number.circle", "number.circle.fill", "plus.forwardslash.minus": family = "number"
        case "drop", "drop.fill", "drop.circle.fill": family = "drop"
        case "cursorarrow.click", "cursorarrow", "hand.tap.fill", "hand.tap": family = "tap"
        default: family = symbol
        }
        return family + "." + palette
    }

    var background: Color {
        let rgb: Int
        switch palette {
        case "aqua": rgb = 0x087DE5
        case "orange": rgb = 0xF35D27
        case "violet": rgb = 0x8645E4
        case "mint": rgb = 0x008C72
        case "rose": rgb = 0xDD3260
        case "sky": rgb = 0x1464CA
        default: rgb = 0x4845BC
        }
        return Color(red: Double(rgb >> 16)/255, green: Double((rgb >> 8) & 255)/255, blue: Double(rgb & 255)/255)
    }
}

extension MiniApp {
    var usesCustomIcon: Bool {
        customIcon ?? (!icon.isEmpty && !["✨","🌐","💧","🔢"].contains(icon))
    }
}

struct HomeIcon: View {
    let app: MiniApp
    var size: CGFloat = 62

    private var design: IconDesign {
        if let saved = app.suggestedIcon, UIImage(systemName: saved.symbol) != nil { return saved }
        return .automatic(for: app)
    }

    var body: some View {
        let icon = design
        ZStack {
            RoundedRectangle(cornerRadius: 15, style: .continuous).fill(icon.background)
            if app.usesCustomIcon {
                Text(app.icon).font(.system(size: 36))
            } else {
                glyph(icon).foregroundStyle(.white)
            }
        }
        .frame(width: 62, height: 62)
        .scaleEffect(size / 62).frame(width: size, height: size)
        .accessibilityHidden(true)
    }

    @ViewBuilder private func glyph(_ icon: IconDesign) -> some View {
        switch icon.symbol {
        case "drop", "drop.fill", "drop.circle.fill":
            water(icon.background)
        case "number", "number.circle", "number.circle.fill", "plus.forwardslash.minus":
            HStack(spacing: 3) {
                ForEach(["0","1"],id: \.self) { digit in
                    Text(digit).font(.system(size: 23,weight:.heavy,design:.rounded))
                        .foregroundStyle(icon.background)
                        .frame(width:20,height:30)
                        .background(.white,in:RoundedRectangle(cornerRadius:4))
                }
            }
        case "cursorarrow.click", "cursorarrow", "hand.tap.fill", "hand.tap":
            tap(icon.background)
        case "plusminus":
            VStack(spacing: 4) {
                Image(systemName:"plus")
                Image(systemName:"minus")
            }.font(.system(size:18,weight:.heavy,design:.rounded))
        case "circle.grid.3x3.fill":
            VStack(spacing: 4) {
                ForEach(0..<3) { row in
                    HStack(spacing: 4) {
                        ForEach(0..<3) { column in
                            Circle().fill(row == 0 && column == 2 ? Color.yellow : .white)
                                .frame(width:9,height:9)
                        }
                    }
                }
            }
        default:
            Image(systemName: icon.symbol).resizable().scaledToFit()
                .symbolRenderingMode(.monochrome).frame(width: 34,height: 34)
        }
    }

    private func water(_ color: Color) -> some View {
        ZStack {
            Path { path in
                path.move(to: CGPoint(x:29,y:10))
                path.addQuadCurve(to: CGPoint(x:33,y:10), control: CGPoint(x:31,y:7))
                path.addCurve(to: CGPoint(x:48,y:36),control1: CGPoint(x:40,y:19),control2: CGPoint(x:48,y:27))
                path.addCurve(to: CGPoint(x:14,y:36),control1: CGPoint(x:48,y:58),control2: CGPoint(x:14,y:58))
                path.addCurve(to: CGPoint(x:29,y:10),control1: CGPoint(x:14,y:27),control2: CGPoint(x:22,y:19))
                path.closeSubpath()
            }.fill(.white)
            Path { path in
                path.move(to:CGPoint(x:20,y:36))
                path.addCurve(to:CGPoint(x:42,y:36),control1:CGPoint(x:28,y:29),control2:CGPoint(x:34,y:43))
                path.addCurve(to:CGPoint(x:20,y:36),control1:CGPoint(x:42,y:50),control2:CGPoint(x:20,y:50))
            }.fill(color)
        }.frame(width:62,height:62)
    }

    private func tap(_ color: Color) -> some View {
        ZStack {
            Circle().stroke(.white,lineWidth:3).frame(width:27,height:27).offset(x:-7,y:-7)
            let pointer = Path { path in
                path.move(to: CGPoint(x:23,y:23))
                for (x,y) in [(51,33),(40,37),(49,46),(44,51),(35,42),(32,52)] {
                    path.addLine(to: CGPoint(x:x,y:y))
                }
                path.closeSubpath()
            }
            pointer.stroke(color,style:StrokeStyle(lineWidth:6,lineJoin:.round))
            pointer.fill(.white)
        }.frame(width:62,height:62)
    }
}
