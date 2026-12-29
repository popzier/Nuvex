import SwiftUI
import UserNotifications
import CoreLocation
import MapKit
import PhotosUI
import AVFoundation

struct LocalReminder: Decodable {
    let id, title: String
    let body: String?
    let seconds, hour, minute: Int?

    static func parse(_ text: String) throws -> Self {
        guard text.utf8.count <= 4096,
              let reminder = try? JSONDecoder().decode(Self.self, from: Data(text.utf8)),
              !reminder.title.isEmpty, reminder.title.count <= 80, (reminder.body?.count ?? 0) <= 300,
              validID(reminder.id) else { throw LocalFailure("提醒需要 id、标题和有效时间") }
        if let seconds = reminder.seconds {
            guard (1...31536000).contains(seconds), reminder.hour == nil, reminder.minute == nil else {
                throw LocalFailure("请指定 1 到 31536000 秒，或单独设置每日时间")
            }
        } else if !(0...23).contains(reminder.hour ?? -1) || !(0...59).contains(reminder.minute ?? -1) {
            throw LocalFailure("每日提醒需要 hour（0–23）和 minute（0–59）")
        }
        return reminder
    }

    static func validID(_ id: String) -> Bool {
        !id.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && id.utf8.count <= 80
    }

    var timing: String {
        if let seconds { return "\(seconds) 秒后" }
        return String(format: "每天 %02d:%02d",hour ?? 0,minute ?? 0)
    }

    static func prefix(_ project: CodingWorkspace) -> String { "mini." + project.root.lastPathComponent + "." }

    func schedule(in project: CodingWorkspace) async throws -> String {
        let center = UNUserNotificationCenter.current()
        guard try await center.requestAuthorization(options:[.alert,.sound]) else {
            throw LocalFailure("系统通知权限未开启")
        }
        let scope = Self.prefix(project)
        let key = scope + id
        let others = await center.pendingNotificationRequests().filter { $0.identifier.hasPrefix(scope) && $0.identifier != key }
        guard others.count < 12 else { throw LocalFailure("每个应用最多 12 个待发送提醒") }
        let content = UNMutableNotificationContent()
        content.title = try project.app().name + " · " + title
        content.body = body ?? ""
        content.sound = .default
        let trigger: UNNotificationTrigger
        if let seconds {
            trigger = UNTimeIntervalNotificationTrigger(timeInterval:Double(seconds),repeats:false)
        } else {
            trigger = UNCalendarNotificationTrigger(dateMatching:DateComponents(hour:hour, minute:minute), repeats:true)
        }
        try Task.checkCancellation()
        try await center.add(UNNotificationRequest(identifier:key,content:content,trigger:trigger))
        return id
    }

    static func cancel(_ id: String, in project: CodingWorkspace) -> String {
        let center = UNUserNotificationCenter.current()
        let key = prefix(project) + id
        center.removePendingNotificationRequests(withIdentifiers:[key])
        center.removeDeliveredNotifications(withIdentifiers:[key])
        return id
    }

    static func clear(_ project: CodingWorkspace) {
        let scope = prefix(project)
        let center = UNUserNotificationCenter.current()
        center.getPendingNotificationRequests { items in
            center.removePendingNotificationRequests(withIdentifiers:items.map(\.identifier).filter { $0.hasPrefix(scope) })
        }
        center.getDeliveredNotifications { items in
            center.removeDeliveredNotifications(withIdentifiers:items.map(\.request.identifier).filter { $0.hasPrefix(scope) })
        }
    }
}

struct PlacePoint: Codable {
    let latitude, longitude: Double
    var name: String?
    var coordinate: CLLocationCoordinate2D { .init(latitude:latitude,longitude:longitude) }

    static func parse(_ text: String) throws -> Self {
        guard text.utf8.count < 4096,
              let point = try? JSONDecoder().decode(Self.self, from:Data(text.utf8)),
              CLLocationCoordinate2DIsValid(point.coordinate) else { throw LocalFailure("请提供有效的经纬度") }
        return point
    }

    @MainActor func nearby(_ query: String) async throws -> String {
        let request = MKLocalSearch.Request()
        request.naturalLanguageQuery = query
        request.region = MKCoordinateRegion(center:coordinate,latitudinalMeters:5000,longitudinalMeters:5000)
        let search = MKLocalSearch(request:request)
        let response = try await withTaskCancellationHandler {
            try await search.start()
        } onCancel: { Task { @MainActor in search.cancel() } }
        let results = response.mapItems.prefix(15).map { item in
            let c: CLLocationCoordinate2D
            if #available(iOS 26, *) { c = item.location.coordinate }
            else { c = item.placemark.coordinate }
            return PlacePoint(latitude:c.latitude,longitude:c.longitude,name:item.name ?? query)
        }
        return String(decoding:try JSONEncoder().encode(results),as:UTF8.self)
    }
}

@MainActor final class OneShotPosition: NSObject, @preconcurrency CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var continuation: CheckedContinuation<PlacePoint,Error>?
    private var timeout: Task<Void,Never>?
    private var requested = false

    func current() async throws -> String {
        defer { timeout?.cancel(); manager.delegate = nil; manager.stopUpdatingLocation() }
        let point = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<PlacePoint,Error>) in
                continuation = c
                manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
                manager.delegate = self
                timeout = Task { [weak self] in
                    do { try await Task.sleep(for:.seconds(30)) } catch { return }
                    self?.finish(.failure(LocalFailure("定位超时")))
                }
                if manager.authorizationStatus == .notDetermined { manager.requestWhenInUseAuthorization() }
                else { locationManagerDidChangeAuthorization(manager) }
            }
        } onCancel: { Task { @MainActor in self.finish(.failure(CancellationError())) } }
        return String(decoding:try JSONEncoder().encode(point),as:UTF8.self)
    }

    private func finish(_ result: Result<PlacePoint,Error>) {
        continuation?.resume(with:result)
        continuation = nil
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        switch manager.authorizationStatus {
        case .authorizedAlways, .authorizedWhenInUse:
            if !requested { requested = true; manager.requestLocation() }
        case .notDetermined: break
        default: finish(.failure(LocalFailure("系统定位权限未开启")))
        }
    }
    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) { finish(.failure(error)) }
    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let last = locations.last, last.horizontalAccuracy >= 0 else {
            finish(.failure(LocalFailure("未获得有效位置"))); return
        }
        finish(.success(PlacePoint(latitude:last.coordinate.latitude,longitude:last.coordinate.longitude)))
    }
}

enum ProjectPhoto {
    static func file(_ id: String, in project: CodingWorkspace) -> URL? {
        guard let uuid = UUID(uuidString:id) else { return nil }
        return project.root.appendingPathComponent("photos").appendingPathComponent(uuid.uuidString + ".jpg")
    }

    static func save(_ image: UIImage, in project: CodingWorkspace) async throws -> String {
        guard let thumbnail = await image.byPreparingThumbnail(ofSize:CGSize(width:1440,height:1440)),
              let jpeg = thumbnail.jpegData(compressionQuality:0.82) else { throw LocalFailure("无法读取照片") }
        try Task.checkCancellation()
        let id = UUID().uuidString
        guard let url = file(id,in:project) else { throw LocalFailure("照片标识无效") }
        let folder = url.deletingLastPathComponent()
        let fm = FileManager.default
        try fm.createDirectory(at:folder,withIntermediateDirectories:true)
        let files = try fm.contentsOfDirectory(at:folder,includingPropertiesForKeys:[.fileSizeKey])
        let total = try files.reduce(jpeg.count) { $0 + (try $1.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0) }
        guard total <= 100_000_000 else { throw LocalFailure("应用照片已达 100 MB 上限") }
        try jpeg.write(to:url,options:[.atomic,.completeFileProtection])
        return id
    }
}

struct ProjectPhotoView: View {
    let url: URL?
    @State private var image: UIImage?
    var body: some View {
        Group {
            if let image { Image(uiImage:image).resizable().scaledToFit() }
            else { Label("暂无图片",systemImage:"photo").foregroundStyle(.secondary) }
        }.frame(maxHeight:320).clipShape(RoundedRectangle(cornerRadius:14))
            .task(id:url) {
                image = nil
                guard let url else { return }
                let loaded = await Task.detached { UIImage(contentsOfFile:url.path) }.value
                if !Task.isCancelled { image = loaded }
            }
    }
}

struct DevicePhotoPicker: UIViewControllerRepresentable {
    let camera: Bool
    let finish: (UIImage?) -> Void
    func makeCoordinator() -> Coordinator { Coordinator(finish) }
    func makeUIViewController(context: Context) -> UIViewController {
        if camera {
            let picker = UIImagePickerController()
            picker.sourceType = .camera
            picker.delegate = context.coordinator
            return picker
        }
        var config = PHPickerConfiguration()
        config.filter = .images
        config.selectionLimit = 1
        let picker = PHPickerViewController(configuration:config)
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ controller: UIViewController, context: Context) {}

    final class Coordinator: NSObject, PHPickerViewControllerDelegate, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let finish: (UIImage?) -> Void
        init(_ finish: @escaping (UIImage?) -> Void) { self.finish = finish }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { finish(nil) }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey:Any]) {
            finish(info[.originalImage] as? UIImage)
        }
        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            guard let provider = results.first?.itemProvider else { finish(nil); return }
            provider.loadObject(ofClass:UIImage.self) { [weak self] object,_ in
                DispatchQueue.main.async { self?.finish(object as? UIImage) }
            }
        }
    }
}
