// swift-tools-version: 5.9
import PackageDescription

let package = Package(name: "ScanForgeCapturePolicies", products: [], targets: [
    .target(name: "CapturePolicies", path: "ScanForge/Lab", sources: ["CapturePolicy.swift", "CalibratedDistance.swift"]),
    .testTarget(name: "CapturePolicyTests", dependencies: ["CapturePolicies"], path: "Tests/CapturePolicyTests")
])
