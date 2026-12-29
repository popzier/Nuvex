// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "NuvexInference",
    platforms: [.macOS(.v13), .iOS(.v17)],
    products: [.library(name: "NuvexInference", targets: ["NuvexInference"])],
    targets: [
        .target(name: "NuvexInference"),
        .testTarget(name: "NuvexInferenceTests", dependencies: ["NuvexInference"])
    ]
)
