// Run from the repository root with: swift Scripts/check-screenshots.swift
// OCR and barcode results never include recognized text or barcode payloads.
import Foundation
import Vision
import ImageIO

let fm = FileManager.default
let root = URL(fileURLWithPath: fm.currentDirectoryPath)
let extensions = Set(["png", "jpg", "jpeg", "heic", "webp", "gif"])
let expressions: [(String, String)] = [
    ("email", #"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"#),
    ("phone", #"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"#),
    ("home_path", #"/(?:Users|home)/[^\s/]+"#),
    ("physical_device", #"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b"#),
    ("API_key", #"\bsk-[A-Za-z0-9_\-]{20,}"#),
    ("local_IP", #"\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b"#)
]
var output = [[String: Any]]()
let directory = root.appendingPathComponent("Docs")
let enumerator = fm.enumerator(at: directory, includingPropertiesForKeys: nil)!
for case let url as URL in enumerator where extensions.contains(url.pathExtension.lowercased()) {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { continue }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    let barcodes = VNDetectBarcodesRequest()
    try VNImageRequestHandler(cgImage: image).perform([request, barcodes])
    var findings = [[String: Any]]()
    for observation in request.results ?? [] {
        guard let text = observation.topCandidates(1).first?.string else { continue }
        for (category, expression) in expressions where text.range(of: expression, options: .regularExpression) != nil {
            let box = observation.boundingBox
            findings.append(["category": category, "bounds": [box.minX, box.minY, box.width, box.height]])
        }
    }
    let metadata = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any] ?? [:]
    output.append([
        "path": String(url.path.dropFirst(root.path.count + 1)),
        "width": image.width, "height": image.height,
        "recognized_lines": request.results?.count ?? 0,
        "findings": findings,
        "barcode_count": barcodes.results?.count ?? 0,
        "metadata_keys": metadata.keys.sorted()
    ])
}
try fm.createDirectory(at: root.appendingPathComponent(".build/privacy-review"), withIntermediateDirectories: true)
let data = try JSONSerialization.data(withJSONObject: output, options: [.prettyPrinted, .sortedKeys])
try data.write(to: root.appendingPathComponent(".build/privacy-review/media-findings.json"))
for record in output {
    print(record["path"]!, "lines:", record["recognized_lines"]!, "findings:", (record["findings"] as! [[String: Any]]).count, "barcodes:", record["barcode_count"]!, "metadata:", record["metadata_keys"]!)
}
if output.contains(where: {
    !($0["findings"] as! [[String: Any]]).isEmpty || ($0["barcode_count"] as! Int) > 0
}) {
    throw NSError(domain: "NuvexPrivacyReview", code: 1,
                  userInfo: [NSLocalizedDescriptionKey: "Screenshot candidates require review; recognized contents are withheld."])
}
