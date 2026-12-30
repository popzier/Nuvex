import SwiftUI
import PhotosUI
import AVFoundation
import Vision
import ImageIO

struct ChatPhoto: Identifiable, Sendable {
    static let maximumCount = 4
    let id: UUID
    let jpeg: Data

    // Decode directly to a bounded, upright bitmap, then re-encode without EXIF/GPS.
    static func prepare(_ data: Data) async throws -> ChatPhoto {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 1600
        ]
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              let jpeg = UIImage(cgImage: image).jpegData(compressionQuality: 0.84) else {
            throw LocalFailure("无法读取图片，请换一张重试。")
        }
        return ChatPhoto(id: UUID(), jpeg: jpeg)
    }

    static func text(in photos: [ChatPhoto]) async throws -> String {
        var blocks = [String]()
        for photo in photos {
            try Task.checkCancellation()
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.recognitionLanguages = ["zh-Hans", "en-US"]
            try VNImageRequestHandler(data: photo.jpeg).perform([request])
            let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
            guard !lines.isEmpty else {
                throw LocalFailure("有图片未识别到文字，请换用支持图片的视觉模型。")
            }
            blocks.append(lines.joined(separator: "\n"))
        }
        return blocks.joined(separator: "\n\n")
    }
}

extension CodingWorkspace {
    var chatPhotos: URL { root.appendingPathComponent("chat-photos", isDirectory: true) }

    func saveChatPhotos(_ photos: [ChatPhoto]) throws {
        guard !photos.isEmpty else { return }
        let fm = FileManager.default
        try fm.createDirectory(at: chatPhotos, withIntermediateDirectories: true)
        var saved = [URL]()
        do {
            for photo in photos {
                let url = chatPhotos.appendingPathComponent(photo.id.uuidString + ".jpg")
                try photo.jpeg.write(to: url, options: [.atomic, .completeFileProtection])
                saved.append(url)
            }
        } catch {
            for url in saved { try? fm.removeItem(at: url) }
            throw error
        }
    }
}

struct ChatPhotoPicker: View {
    @Binding var images: [ChatPhoto]
    @EnvironmentObject private var chat: LocalChat
    @Binding var loading: Bool
    let dismissKeyboard: () -> Void
    @State private var selections = [PhotosPickerItem]()
    @State private var library = false
    @State private var camera = false

    var body: some View {
        Menu {
            Button("从相册选择", systemImage: "photo.on.rectangle") {
                dismissKeyboard()
                library = true
            }
            if UIImagePickerController.isSourceTypeAvailable(.camera) {
                Button("拍照", systemImage: "camera") {
                    dismissKeyboard()
                    Task {
                        if await AVCaptureDevice.requestAccess(for: .video) { camera = true }
                        else { chat.error = "请在系统设置中允许 Nuvex 使用相机。" }
                    }
                }
            }
        } label: {
            Image(systemName: "plus").font(.title3).frame(width: 44, height: 44)
        }
        .accessibilityLabel("添加图片").accessibilityIdentifier("chat.attach")
        .disabled(loading || chat.phase != nil || images.count >= ChatPhoto.maximumCount)
        .photosPicker(isPresented: $library, selection: $selections,
                      maxSelectionCount: max(1, ChatPhoto.maximumCount - images.count),
                      selectionBehavior: .ordered, matching: .images)
        .onChange(of: selections) { _, items in
            guard !items.isEmpty else { return }
            selections = []
            load {
                var photos = [ChatPhoto]()
                for item in items {
                    guard let data = try await item.loadTransferable(type: Data.self) else {
                        throw LocalFailure("无法加载照片，请检查照片是否已下载。")
                    }
                    photos.append(try await ChatPhoto.prepare(data))
                }
                return photos
            }
        }
        .fullScreenCover(isPresented: $camera) {
            DevicePhotoPicker(camera: true) { image in
                camera = false
                guard let image else { return }
                load {
                    guard let small = await image.byPreparingThumbnail(ofSize: CGSize(width: 1600, height: 1600)),
                          let data = small.jpegData(compressionQuality: 0.84) else {
                        throw LocalFailure("无法读取拍摄的照片。")
                    }
                    return [ChatPhoto(id: UUID(), jpeg: data)]
                }
            }.ignoresSafeArea()
        }
    }

    private func load(_ work: @escaping () async throws -> [ChatPhoto]) {
        let thread = chat.conversation.id
        loading = true
        Task { @MainActor in
            defer { loading = false }
            do {
                let photos = try await work()
                guard chat.conversation.id == thread else { return }
                images.append(contentsOf: photos)
            } catch {
                if chat.conversation.id == thread { chat.error = error.localizedDescription }
            }
        }
    }
}

struct DraftPhotoStrip: View {
    @Binding var images: [ChatPhoto]
    @Binding var text: String
    @EnvironmentObject private var chat: LocalChat
    @Binding var loading: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(images) { photo in
                        ChatPhotoTile(photo: photo, size: 68)
                            .padding(7)
                            .overlay(alignment: .topTrailing) {
                                Button {
                                    images.removeAll { $0.id == photo.id }
                                } label: {
                                    Image(systemName: "xmark.circle.fill").font(.title3)
                                        .symbolRenderingMode(.palette).foregroundStyle(.white, .black.opacity(0.8))
                                        .frame(width: 32, height: 32)
                                }.accessibilityLabel("移除图片")
                            }
                    }
                }
            }
            HStack {
                Text(chat.acceptsImages ? "图片仅随本条消息发往 " + chat.destination :
                        "直接发图需选择视觉接口").foregroundStyle(.secondary)
                Spacer(minLength: 4)
                Button("提取文字", systemImage: "text.viewfinder", action: extract)
                    .foregroundStyle(Color.conversationLink).fixedSize()
            }.font(.caption).padding(.horizontal, 8)
        }.disabled(loading)
    }

    private func extract() {
        let thread = chat.conversation.id
        let photos = images
        loading = true
        Task { @MainActor in
            defer { loading = false }
            do {
                let extracted = try await ChatPhoto.text(in: photos)
                guard thread == chat.conversation.id, images.map(\.id) == photos.map(\.id) else { return }
                text += (text.isEmpty ? "" : "\n\n") + extracted
                images = []
            } catch {
                if thread == chat.conversation.id { chat.error = error.localizedDescription }
            }
        }
    }
}

struct ChatPhotoTile: View {
    let photo: ChatPhoto
    let size: CGFloat
    @State private var expanded = false

    var body: some View {
        Button { expanded = true } label: {
            if let image = UIImage(data: photo.jpeg) {
                Image(uiImage: image).resizable().scaledToFill()
                    .frame(width: size, height: size)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
        }
        .buttonStyle(.plain).accessibilityLabel("预览图片")
        .fullScreenCover(isPresented: $expanded) {
            ZStack(alignment: .topTrailing) {
                Color.black.ignoresSafeArea()
                if let image = UIImage(data: photo.jpeg) {
                    Image(uiImage: image).resizable().scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                Button { expanded = false } label: {
                    Image(systemName: "xmark.circle.fill").font(.title)
                        .symbolRenderingMode(.palette).foregroundStyle(.white, .black.opacity(0.6))
                        .frame(width: 48, height: 48)
                }.accessibilityLabel("关闭预览").padding(8)
            }
        }
    }
}

struct SavedChatPhoto: View {
    let url: URL
    let id: UUID
    let size: CGFloat
    @State private var photo: ChatPhoto?
    @State private var failed = false

    var body: some View {
        Group {
            if let photo { ChatPhotoTile(photo: photo, size: size) }
            else if failed { Label("图片不可用", systemImage: "photo").font(.caption) }
            else { ProgressView() }
        }
        .frame(width: size, height: size)
        .task(id: url) {
            let data = await Task.detached { try? Data(contentsOf: url, options: .mappedIfSafe) }.value
            guard !Task.isCancelled else { return }
            if let data { photo = ChatPhoto(id: id, jpeg: data) }
            else { failed = true }
        }
    }
}
