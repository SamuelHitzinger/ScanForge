import ARKit
import AVFoundation
import UIKit

/// Sensor Lab (handheld Phase 0, docs/HANDHELD-PLAN.md §6): what this phone's depth cameras
/// can deliver. Written into every recording and shown in the app.
enum LabCapabilities {
    static func report() -> [String: Any] {
        var report: [String: Any] = [
            "device": deviceInfo(),
            "generated": ISO8601DateFormatter().string(from: Date()),
        ]
        var cameras: [[String: Any]] = []
        for mode in [LabMode.rearLiDAR, .frontTrueDepth] {
            guard let device = mode.captureDevice() else {
                cameras.append(["mode": mode.rawValue, "available": false])
                continue
            }
            cameras.append([
                "mode": mode.rawValue,
                "available": true,
                "deviceType": device.deviceType.rawValue,
                "unique_id": device.uniqueID,
                "localized_name": device.localizedName,
                "minimumFocusDistance_mm": device.minimumFocusDistance,
                "focus_point_supported": device.isFocusPointOfInterestSupported,
                "exposure_point_supported": device.isExposurePointOfInterestSupported,
                "continuous_af_supported": device.isFocusModeSupported(.continuousAutoFocus),
                "continuous_ae_supported": device.isExposureModeSupported(.continuousAutoExposure),
                "focus_lock_supported": device.isFocusModeSupported(.locked),
                "exposure_lock_supported": device.isExposureModeSupported(.locked),
                "wb_lock_supported": device.isWhiteBalanceModeSupported(.locked),
                "face_driven_af_enabled": device.isFaceDrivenAutoFocusEnabled,
                "face_driven_ae_enabled": device.isFaceDrivenAutoExposureEnabled,
                "constituents": device.constituentDevices.map(\.deviceType.rawValue),
                "depthFormats": LabFormat.avFormats(for: device).map(\.json),
                "rgb_depth_pairs": device.formats.enumerated().flatMap { i, rgb in
                    rgb.supportedDepthDataFormats.enumerated().map { j, depth in
                        ["rgb": LabFormat.describe(rgb, index: i),
                         "depth": LabFormat.describe(depth, index: j)]
                    }
                },
            ])
        }
        if let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) {
            cameras.append(["mode": "rear-wide (no depth)", "available": true,
                            "minimumFocusDistance_mm": wide.minimumFocusDistance])
        }
        report["avfoundation"] = cameras
        // Inventory only. A listed combination still needs a real session cost,
        // calibration, sustained delivery and thermal checks at the requested sizes.
        let rear = AVCaptureDevice.DiscoverySession(deviceTypes: [
            .builtInLiDARDepthCamera, .builtInWideAngleCamera, .builtInUltraWideCamera, .builtInTelephotoCamera
        ], mediaType: .video, position: .back)
        let devices: [[String: Any]] = rear.devices.map { camera in
            let formats: [[String: Any]] = camera.formats.enumerated().map { index, format in
                let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                return ["index": index, "width": size.width, "height": size.height,
                        "subtype": LabFormat.fourCC(CMFormatDescriptionGetMediaSubType(format.formatDescription)),
                        "multi_cam": format.isMultiCamSupported,
                        "supports_30": format.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 30 && $0.maxFrameRate >= 30 },
                        "depth_formats": format.supportedDepthDataFormats.count]
            }
            let photos = camera.formats.flatMap(\.supportedMaxPhotoDimensions)
            let largest = photos.max { Int64($0.width) * Int64($0.height) < Int64($1.width) * Int64($1.height) }
            return ["device_type": camera.deviceType.rawValue, "minimum_focus_mm": camera.minimumFocusDistance,
                    "max_photo": largest.map { [$0.width, $0.height] } ?? [], "formats": formats]
        }
        report["rear_multi_cam"] = [
            "supported": AVCaptureMultiCamSession.isMultiCamSupported, "devices": devices,
            "device_sets": rear.supportedMultiCamDeviceSets.map { $0.map(\.deviceType.rawValue).sorted() },
            "scope": "discovery_only_no_session_cost_or_delivery_test"
        ] as [String: Any]
        var arkit: [String: Any] = [
            "worldTracking": ARWorldTrackingConfiguration.isSupported,
            "sceneDepth": ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth),
            "smoothedSceneDepth": ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth),
            "videoFormats": LabFormat.arFormats().map(\.json),
        ]
        if let f = ARWorldTrackingConfiguration.recommendedVideoFormatFor4KResolution {
            arkit["recommended4K"] = LabFormat.describe(arFormat: f)
        }
        report["arkit"] = arkit
        return report
    }

    static func deviceInfo() -> [String: Any] {
        var sys = utsname()
        uname(&sys)
        let model = withUnsafeBytes(of: &sys.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        let info = Bundle.main.infoDictionary ?? [:]
        return [
            "model": model,
            "system": "\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)",
            "appVersion": info["CFBundleShortVersionString"] as? String ?? "?",
            "appBuild": info["CFBundleVersion"] as? String ?? "?",
        ]
    }

    static func text(_ report: [String: Any]) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        return String(decoding: data, as: UTF8.self)
    }
}

/// Which camera + API a recording uses.
enum LabMode: String, CaseIterable, Identifiable {
    case rearLiDAR = "avf-lidar"
    case arkitSceneDepth = "arkit-scenedepth"
    case frontTrueDepth = "avf-truedepth"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .rearLiDAR: return "Rear LiDAR (AVFoundation)"
        case .arkitSceneDepth: return "Rear LiDAR (ARKit sceneDepth)"
        case .frontTrueDepth: return "Front TrueDepth (AVFoundation)"
        }
    }

    var isFront: Bool { self == .frontTrueDepth }

    func captureDevice() -> AVCaptureDevice? {
        switch self {
        case .rearLiDAR: return AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        case .frontTrueDepth: return AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front)
        case .arkitSceneDepth: return nil
        }
    }
}

/// One selectable colour format plus the depth format that goes with it.
struct LabFormat: Identifiable, Hashable {
    let id: Int
    let width: Int
    let height: Int
    let fps: Double
    let depthWidth: Int
    let depthHeight: Int
    let depthPixelFormat: String
    // AVFoundation
    let avFormat: AVCaptureDevice.Format?
    let avDepthFormat: AVCaptureDevice.Format?
    // ARKit
    let arFormat: ARConfiguration.VideoFormat?

    var label: String {
        let depth = depthWidth > 0 ? "depth \(depthWidth)×\(depthHeight) \(depthPixelFormat)" : "depth (ARKit)"
        return "\(width)×\(height) @\(String(format: "%.3f", fps)) · \(depth)"
    }

    var json: [String: Any] {
        var out: [String: Any] = ["format_index": id, "width": width, "height": height,
         "maxFps": avFormat?.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? fps,
         "selectedFps": fps, "depthWidth": depthWidth,
         "depthHeight": depthHeight, "depthPixelFormat": depthPixelFormat]
        if let avFormat { out["rgb"] = Self.describe(avFormat, index: id) }
        if let arFormat { out["captureDevice"] = arFormat.captureDeviceType.rawValue }
        if let avDepthFormat { out["depth"] = Self.describe(avDepthFormat) }
        if let duration = avFrameDuration { out["selected_paired_fps"] = 1 / duration.seconds }
        return out
    }

    static func ranges(_ f: AVCaptureDevice.Format) -> [CapturePolicy.RateRange] {
        f.videoSupportedFrameRateRanges.map { .init(minimum: $0.minFrameRate, maximum: $0.maxFrameRate) }
    }

    var avFrameDuration: CMTime? {
        guard let rgb = avFormat, let depth = avDepthFormat,
              let rate = CapturePolicy.pairedRate(rgb: Self.ranges(rgb), depth: Self.ranges(depth), allowUnreportedDepthRanges: true) else { return nil }
        // Use the exact framework duration at a range boundary, including NTSC rates.
        for range in rgb.videoSupportedFrameRateRanges + depth.videoSupportedFrameRateRanges {
            if abs(rate - range.maxFrameRate) < 1e-9 { return range.minFrameDuration }
            if abs(rate - range.minFrameRate) < 1e-9 { return range.maxFrameDuration }
        }
        return CMTime(seconds: 1 / rate, preferredTimescale: 1_000_000_000)
    }

    static func describe(_ f: AVCaptureDevice.Format, index: Int? = nil) -> [String: Any] {
        func finite(_ value: Double) -> Any {
            if value.isFinite { return value }
            return NSNull()
        }
        let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        var out: [String: Any] = ["width": dims.width, "height": dims.height,
            "subtype": fourCC(CMFormatDescriptionGetMediaSubType(f.formatDescription)),
            "frame_rate_ranges": f.videoSupportedFrameRateRanges.map {
                ["min_fps": finite($0.minFrameRate), "max_fps": finite($0.maxFrameRate),
                 "min_duration_s": finite($0.minFrameDuration.seconds), "max_duration_s": finite($0.maxFrameDuration.seconds)]
            }, "video_binned": f.isVideoBinned, "min_exposure_s": finite(f.minExposureDuration.seconds),
            "max_exposure_s": finite(f.maxExposureDuration.seconds), "min_iso": finite(Double(f.minISO)), "max_iso": finite(Double(f.maxISO)),
            "supported_max_photo_dimensions": f.supportedMaxPhotoDimensions.map { ["width": $0.width, "height": $0.height] },
            "supported_color_spaces": f.supportedColorSpaces.map(\.rawValue),
            "auto_focus_system": f.autoFocusSystem.rawValue]
        if let index { out["index"] = index }
        return out
    }

    static func == (a: LabFormat, b: LabFormat) -> Bool { a.id == b.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    /// Colour formats that support depth, each with its best depth format
    /// (largest; Float32 depth preferred over Float16, depth preferred over disparity).
    static func avFormats(for device: AVCaptureDevice) -> [LabFormat] {
        var result: [LabFormat] = []
        for (i, format) in device.formats.enumerated() {
            let depths = format.supportedDepthDataFormats
            guard !depths.isEmpty else { continue }
            let compatible = depths.enumerated().compactMap { j, d -> (Int, AVCaptureDevice.Format, Double)? in
                guard let rate = CapturePolicy.pairedRate(rgb: ranges(format), depth: ranges(d), allowUnreportedDepthRanges: true) else { return nil }
                return (j, d, rate)
            }.sorted { a, b in
                if abs(a.2 - 30) != abs(b.2 - 30) { return abs(a.2 - 30) < abs(b.2 - 30) }
                if rank(a.1) != rank(b.1) { return rank(a.1) > rank(b.1) }
                return a.0 < b.0
            }
            guard let selected = compatible.first else { continue }
            let best = selected.1
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let ddims = CMVideoFormatDescriptionGetDimensions(best.formatDescription)
            let fps = selected.2
            result.append(LabFormat(id: i, width: Int(dims.width), height: Int(dims.height), fps: fps,
                                    depthWidth: Int(ddims.width), depthHeight: Int(ddims.height),
                                    depthPixelFormat: fourCC(CMFormatDescriptionGetMediaSubType(best.formatDescription)),
                                    avFormat: format, avDepthFormat: best, arFormat: nil))
        }
        return result
    }

    static func arFormats() -> [LabFormat] {
        ARWorldTrackingConfiguration.supportedVideoFormats.enumerated().map { i, f in
            LabFormat(id: i, width: Int(f.imageResolution.width), height: Int(f.imageResolution.height),
                      fps: Double(f.framesPerSecond), depthWidth: 0, depthHeight: 0, depthPixelFormat: "",
                      avFormat: nil, avDepthFormat: nil, arFormat: f)
        }
    }

    static func describe(arFormat f: ARConfiguration.VideoFormat) -> [String: Any] {
        ["width": Int(f.imageResolution.width), "height": Int(f.imageResolution.height),
         "fps": f.framesPerSecond, "captureDevice": f.captureDeviceType.rawValue]
    }

    private static func rank(_ f: AVCaptureDevice.Format) -> Int {
        let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let type = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        let typeScore: Int
        switch type {
        case kCVPixelFormatType_DepthFloat32: typeScore = 3
        case kCVPixelFormatType_DepthFloat16: typeScore = 2
        default: typeScore = 1
        }
        return Int(d.width) * Int(d.height) * 4 + typeScore
    }

    static func fourCC(_ code: FourCharCode) -> String {
        let bytes = [24, 16, 8, 0].map { UInt8((code >> $0) & 0xFF) }
        return String(bytes: bytes, encoding: .ascii)?.trimmingCharacters(in: .whitespaces) ?? "\(code)"
    }
}
