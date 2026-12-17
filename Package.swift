// swift-tools-version: 5.9
import PackageDescription

let package = Package(name: "ScanForgeCapturePolicies", products: [], targets: [
    .target(name: "CapturePolicies", path: "ScanForge/Lab", sources: ["CapturePolicy.swift", "CaptureLight.swift", "AdaptiveCapture.swift", "CaptureSeedPrompt.swift", "CoverageFrameJoin.swift", "CaptureRecoveryMetadata.swift", "CalibratedDistance.swift", "SurfaceCoveragePolicy.swift", "SurfaceMeshFusion.swift", "VisualFeatureTracking.swift", "RGBDWindowOptimizer.swift", "MetricRigidAlignment.swift", "MetricPoseGraph.swift", "ObjectCoverageGraph.swift", "ObjectPlaneTracking.swift", "ObjectVisualTracker.swift", "StationaryVisualTracker.swift", "StationaryImageDepth.swift", "MultiTapSelection.swift", "SurfaceSelection.swift", "PartSelection.swift"]),
    .testTarget(name: "CapturePolicyTests", dependencies: ["CapturePolicies"], path: "Tests/CapturePolicyTests")
])
