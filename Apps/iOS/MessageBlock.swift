import SwiftUI

struct MessageBlock: View {
    @EnvironmentObject var chat: LocalChat
    let message: Message
    let progress: String?
    @State private var copied = false
    @State private var showUsage = false
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Spacer(minLength: 30)
                VStack(alignment: .trailing, spacing: 6) {
                    if let ids = message.imageIDs, !ids.isEmpty {
                        let folder = CodingWorkspace.library.appendingPathComponent(chat.conversation.id.uuidString)
                            .appendingPathComponent("chat-photos")
                        let size: CGFloat = ids.count == 1 ? 184 : 100
                        LazyVGrid(columns: Array(repeating: GridItem(.fixed(size), spacing: 5), count: min(ids.count, 2)),
                                  alignment: .trailing, spacing: 5) {
                            ForEach(ids, id: \.self) { id in
                                SavedChatPhoto(url: folder.appendingPathComponent(id.uuidString + ".jpg"), id: id, size: size)
                            }
                        }
                    }
                    if !message.question.isEmpty {
                        Text(message.question).textSelection(.enabled).padding(.vertical, 12).padding(.horizontal, 16)
                            .foregroundStyle(Color.conversationBubbleText).background(Color.conversationBubble, in: RoundedRectangle(cornerRadius: 20))
                    }
                }
            }
            HStack(spacing: 8) {
                Mark(size: 18)
                Text(message.model).font(.caption.bold()).foregroundStyle(.secondary)
            }
            if let activity = message.activity {
                TurnProgress(activity:activity, live:progress, started:chat.startedAt)
            }
            if !message.answer.isEmpty {
                MarkdownMessage(message.answer).foregroundStyle(Color.conversationText)
            }
            let stopped = message.activity?.outcome == .stopped && message.note == "已停止"
            if progress == nil && ((!stopped && !message.note.isEmpty) || !message.answer.isEmpty) {
                HStack {
                    if let usage = message.usage {
                        Button { showUsage = true } label: {
                            HStack(spacing: 6) {
                                Image(systemName: "chart.bar")
                                Text(message.note).multilineTextAlignment(.leading)
                            }.padding(.vertical, 6)
                        }
                        .buttonStyle(.plain)
                        .sheet(isPresented: $showUsage) { TokenSheet(usage: usage) }
                    } else if !stopped {
                        Text(message.note)
                    }
                    Spacer()
                    if !message.answer.isEmpty {
                        Button {
                            UIPasteboard.general.setItems([["public.utf8-plain-text": message.answer]], options: [.localOnly: true])
                            copied = true
                            Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                        } label: { Image(systemName: copied ? "checkmark" : "doc.on.doc").padding(6) }
                            .accessibilityLabel("复制回复")
                    }
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

private struct TurnProgress: View {
    let activity: TurnActivity
    let live: String?
    let started: Date
    @State private var expanded = false

    private var summary: String {
        switch activity.outcome {
        case .completed: return "已完成"
        case .stopped: return "已停止"
        case .failed: return "未完成"
        case nil: return "上次已中断"
        }
    }

    private func elapsed(_ seconds: TimeInterval) -> String {
        if seconds < 1 { return "不到 1 秒" }
        let total = Int(seconds)
        return total < 60 ? "\(total) 秒" : "\(total / 60) 分 \(total % 60) 秒"
    }

    private var visibleSteps: Range<Int> {
        if expanded { return activity.steps.indices }
        guard live != nil else { return 0..<0 }
        let end = max(0,activity.steps.count - 1)
        return max(0,end - 2)..<end
    }

    var body: some View {
        VStack(alignment:.leading,spacing:6) {
            Button { expanded.toggle() } label: {
                HStack(spacing:8) {
                    if let live {
                        ProgressView().controlSize(.small).tint(.conversationAccent)
                        Text(expanded ? "进行中 · \(activity.steps.count) 步" : live).foregroundStyle(Color.conversationText).lineLimit(3)
                        Spacer(minLength:0)
                        Text(started,style:.timer).monospacedDigit().fixedSize().foregroundStyle(.secondary)
                    } else {
                        Image(systemName:activity.outcome == .completed ? "checkmark.circle" :
                                activity.outcome == .failed ? "exclamationmark.circle" : "stop.circle")
                        Text(summary)
                        if let duration = activity.duration { Text("· " + elapsed(duration)) }
                        Text("· \(activity.steps.count) 步")
                    }
                    Image(systemName:"chevron.right").font(.caption2.bold())
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                }
                .font(.footnote.weight(.medium)).foregroundStyle(.secondary)
                .multilineTextAlignment(.leading).frame(minHeight:32).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .onChange(of: activity.outcome) { _, _ in expanded = false }
            .accessibilityIdentifier("chat.activity")
            .accessibilityHint(expanded ? "收起操作记录" : "展开操作记录")

            ForEach(visibleSteps,id:\.self) { i in
                let step = activity.steps[i]
                let current = live != nil && i == activity.steps.indices.last
                HStack(alignment:.firstTextBaseline,spacing:10) {
                    Image(systemName:"circle.fill").font(.system(size:5))
                        .frame(width:12).offset(y:-2).accessibilityHidden(true)
                    Text(current ? live ?? step.title : step.title).fixedSize(horizontal:false,vertical:true)
                    Spacer(minLength:4)
                    Text(String(format:"%d:%02d",Int(step.offset)/60,Int(step.offset)%60))
                        .monospacedDigit().accessibilityLabel("开始后" + elapsed(step.offset))
                }.font(.caption).foregroundStyle(.secondary).padding(.vertical,2)
            }
        }
    }
}
