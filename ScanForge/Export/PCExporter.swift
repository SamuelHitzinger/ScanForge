import CoreImage
import CryptoKit
import CoreMotion
import Foundation
import ImageIO
import RealityKit
import UniformTypeIdentifiers
import Vision

/// Builds a zip for desktop reconstruction (RealityScan on Windows, or any photogrammetry tool):
///
///   <name>_PC/
///     README.txt
///     manifest.json            approximate camera metadata, in ORIGINAL HEIC pixel coordinates
///     pass_0/IMG_0001.jpg      full resolution, orientation baked in, EXIF kept
///     pass_0/IMG_0001.jpg.mask.png   (optional) white = object, RealityScan auto-imports these
///     pass_1/...               after a flip (separate pass)
///     originals/*.HEIC         untouched Object Capture images (outside the import folders)
enum PCExporter {
    struct Options {
        var includeMasks = false
        var includeOriginals = true
    }

    struct ImageRecord: Codable {
        var file: String
        var original: String
        var pass: Int
        var sessionID: String?
        var exifOrientation: Int
        var originalWidth: Int
        var originalHeight: Int
        /// 3x3 intrinsics, row-major, in original (un-rotated) HEIC pixels. Approximate.
        var intrinsics: [Float]?
        /// 4x4 camera-to-world transform, row-major, Object Capture session space. Approximate.
        var cameraToWorld: [Float]?
        var gravity: [Double]?
        /// 4x4 transform of a unit cube to the object bounding box, row-major. Approximate.
        var boundingBox: [Float]?
        var mask: String?
        var originalSHA256: String?
        var fileSHA256: String?
    }

    struct Manifest: Codable {
        var app = "ScanForge"
        var version = 1
        var projectName: String
        var prompt: String?
        var createdAt: Date
        var note = "Camera metadata comes from ARKit/Object Capture tracking. Treat it as approximate priors, never as fixed ground truth. Intrinsics/poses refer to the ORIGINAL HEIC pixel grid (see exifOrientation), not to the rotated JPEGs. Passes after a flip are different object poses: align each pass separately or rely on masks."
        var images: [ImageRecord] = []
        var reference: [String: String]?
    }

    static func export(project: ScanProject, paths: ProjectPaths, options: Options,
                       progress: @escaping @Sendable (Double, String) async -> Void) async throws -> URL {
        let fm = FileManager.default
        let safeName = project.name.replacingOccurrences(of: "[^A-Za-z0-9_-]+", with: "_", options: .regularExpression)
        let stagingParent = fm.temporaryDirectory.appendingPathComponent("ScanForgeExport-\(project.id.uuidString)", isDirectory: true)
        let staging = stagingParent.appendingPathComponent("\(safeName)_PC", isDirectory: true)
        try? fm.removeItem(at: stagingParent)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: stagingParent) }

        let images = paths.capturedImages()
        guard !images.isEmpty else { throw PCExportError.noImages }

        var manifest = Manifest(projectName: project.name, prompt: project.prompt, createdAt: project.createdAt)
        if let reference = project.reference {
            manifest.reference = reference.identity(captureID: project.id).mapValues { String(describing: $0) }
        }
        let ciContext = CIContext()

        for (i, url) in images.enumerated() {
            try Task.checkCancellation()
            await progress(Double(i) / Double(images.count), "Image \(i + 1) of \(images.count)")

            // Metadata from the Object Capture HEIC (pass, pose, intrinsics …), when present.
            var pass = 0
            var record = ImageRecord(file: "", original: url.lastPathComponent, pass: 0,
                                     exifOrientation: 1, originalWidth: 0, originalHeight: 0)
            if let sample = try? await PhotogrammetrySample(contentsOf: url) {
                pass = sample.scanPassID ?? 0
                record.sessionID = sample.sessionID?.uuidString
                if let camera = sample.camera {
                    record.intrinsics = rowMajor(camera.intrinsics)
                    record.cameraToWorld = rowMajor(camera.transform)
                }
                if let g = sample.gravity { record.gravity = [g.x, g.y, g.z] }
                if let box = sample.boundingBox { record.boundingBox = rowMajor(box) }
            }
            record.pass = pass

            let passFolder = staging.appendingPathComponent("pass_\(pass)", isDirectory: true)
            try fm.createDirectory(at: passFolder, withIntermediateDirectories: true)
            let jpegName = url.deletingPathExtension().lastPathComponent + ".jpg"
            let jpegURL = passFolder.appendingPathComponent(jpegName)

            let (oriented, orientation, width, height) = try writeOrientedJPEG(from: url, to: jpegURL)
            record.file = "pass_\(pass)/\(jpegName)"
            record.exifOrientation = orientation
            record.originalWidth = width
            record.originalHeight = height

            if options.includeMasks, let mask = try? foregroundMask(for: oriented, context: ciContext) {
                let maskURL = passFolder.appendingPathComponent(jpegName + ".mask.png")
                try writePNG(mask, to: maskURL)
                record.mask = "pass_\(pass)/\(jpegName).mask.png"
            }

            if options.includeOriginals {
                let originals = staging.appendingPathComponent("originals", isDirectory: true)
                try fm.createDirectory(at: originals, withIntermediateDirectories: true)
                try fm.copyItem(at: url, to: originals.appendingPathComponent(url.lastPathComponent))
            }
            if project.reference != nil {
                record.originalSHA256 = try sha256(url)
                record.fileSHA256 = try sha256(jpegURL)
            }
            manifest.images.append(record)
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(manifest).write(to: staging.appendingPathComponent("manifest.json"))
        let passes = Set(manifest.images.map(\.pass)).sorted()
        try readme(project: project, passes: passes, masks: options.includeMasks)
            .write(to: staging.appendingPathComponent("README.txt"), atomically: true, encoding: .utf8)

        await progress(0.98, "Compressing…")
        try fm.createDirectory(at: paths.exports, withIntermediateDirectories: true)
        let zipURL = paths.exports.appendingPathComponent("\(safeName)_PC.zip")
        let pending = paths.exports.appendingPathComponent("\(project.id.uuidString).pending.zip")
        defer { try? fm.removeItem(at: pending) }
        try zip(folder: staging, to: pending)
        // A killed export can leave only a pending archive, never a resumable partial final zip.
        if fm.fileExists(atPath: zipURL.path) {
            _ = try fm.replaceItemAt(zipURL, withItemAt: pending)
        } else {
            try fm.moveItem(at: pending, to: zipURL)
        }
        await progress(1, "Done")
        return zipURL
    }

    // MARK: - Images

    static func archiveDigest(_ url: URL) async throws -> String {
        let digest = try await Task.detached(priority: .utility) { try sha256(url) }.value
        try Task.checkCancellation()
        return digest
    }

    static func sha256(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let block = try handle.read(upToCount: 1 << 20), !block.isEmpty {
            hash.update(data: block)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Full-resolution JPEG with the EXIF orientation applied to the pixels (orientation = 1),
    /// keeping the rest of the EXIF (focal length etc.) so desktop tools can seed calibration.
    private static func writeOrientedJPEG(from source: URL, to destination: URL) throws -> (CGImage, Int, Int, Int) {
        guard let src = CGImageSourceCreateWithURL(source as CFURL, nil),
              var props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] else {
            throw PCExportError.unreadable(source.lastPathComponent)
        }
        let width = props[kCGImagePropertyPixelWidth] as? Int ?? 0
        let height = props[kCGImagePropertyPixelHeight] as? Int ?? 0
        let orientation = props[kCGImagePropertyOrientation] as? Int ?? 1
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(width, height, 1),
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else {
            throw PCExportError.unreadable(source.lastPathComponent)
        }
        props[kCGImagePropertyOrientation] = 1
        if var tiff = props[kCGImagePropertyTIFFDictionary] as? [CFString: Any] {
            tiff[kCGImagePropertyTIFFOrientation] = 1
            props[kCGImagePropertyTIFFDictionary] = tiff
        }
        props[kCGImagePropertyPixelWidth] = image.width
        props[kCGImagePropertyPixelHeight] = image.height
        props[kCGImageDestinationLossyCompressionQuality] = 0.95

        guard let dest = CGImageDestinationCreateWithURL(destination as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw PCExportError.writeFailed(destination.lastPathComponent)
        }
        CGImageDestinationAddImage(dest, image, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { throw PCExportError.writeFailed(destination.lastPathComponent) }
        return (image, orientation, width, height)
    }

    /// Binary foreground mask (white = object) for the instance that best fits "large and near the
    /// centre" — Object Capture keeps the object centred. Heuristic: review masks before use.
    private static func foregroundMask(for image: CGImage, context: CIContext) throws -> CGImage? {
        let handler = VNImageRequestHandler(cgImage: image, orientation: .up)
        let request = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([request])
        guard let observation = request.results?.first, !observation.allInstances.isEmpty else { return nil }

        // Score instances on the low-res instance map.
        let buffer = observation.instanceMask
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var area = [Int: Int](), distance = [Int: Double]()
        if let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) {
            for y in 0..<h {
                for x in 0..<w {
                    let id = Int(base[y * rowBytes + x])
                    guard id != 0 else { continue }
                    area[id, default: 0] += 1
                    let dx = Double(x) / Double(w) - 0.5, dy = Double(y) / Double(h) - 0.5
                    distance[id, default: 0] += (dx * dx + dy * dy).squareRoot()
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        let best = area.max { a, b in
            score(area: a.value, meanDistance: distance[a.key, default: 1] / Double(a.value))
                < score(area: b.value, meanDistance: distance[b.key, default: 1] / Double(b.value))
        }
        guard let best else { return nil }

        let scaled = try observation.generateScaledMaskForImage(forInstances: IndexSet(integer: best.key), from: handler)
        var mask = CIImage(cvPixelBuffer: scaled)
        if let threshold = CIFilter(name: "CIColorThreshold", parameters: [kCIInputImageKey: mask, "inputThreshold": 0.5]),
           let output = threshold.outputImage {
            mask = output
        }
        return context.createCGImage(mask, from: mask.extent, format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
    }

    private static func score(area: Int, meanDistance: Double) -> Double {
        Double(area) * max(0.05, 1 - meanDistance / 0.6)
    }

    private static func writePNG(_ image: CGImage, to url: URL) throws {
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw PCExportError.writeFailed(url.lastPathComponent)
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw PCExportError.writeFailed(url.lastPathComponent) }
    }

    // MARK: - Helpers

    private static func rowMajor(_ m: simd_float3x3) -> [Float] {
        (0..<3).flatMap { r in (0..<3).map { c in m[c][r] } }
    }

    private static func rowMajor(_ m: simd_float4x4) -> [Float] {
        (0..<4).flatMap { r in (0..<4).map { c in m[c][r] } }
    }

    /// Zips a folder using the system's built-in archiver (NSFileCoordinator .forUploading).
    static func zip(folder: URL, to destination: URL) throws {
        var coordinatorError: NSError?
        var copyError: Error?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: [.forUploading], error: &coordinatorError) { tempZip in
            do {
                try? FileManager.default.removeItem(at: destination)
                try FileManager.default.copyItem(at: tempZip, to: destination)
            } catch {
                copyError = error
            }
        }
        if let error = coordinatorError ?? copyError { throw error }
    }

    private static func readme(project: ScanProject, passes: [Int], masks: Bool) -> String {
        let maskStep = masks
            ? [
                "2. The *.jpg.mask.png files are imported automatically as masks (white = object).",
                "   CHECK THEM in the 2D view first: they are automatic and can cut off handles or",
                "   thin parts. Delete bad ones. Enable masks for ALIGNMENT (Alignment settings ->",
                "   'Use masks' / image layers), not only for meshing.",
            ].joined(separator: "\n")
            : [
                "2. No masks included. If you flipped the object (pass_1+), the table will confuse",
                "   alignment: re-export with masks, or mask the images in RealityScan (AI masking).",
            ].joined(separator: "\n")
        let passList = passes.map { "pass_\($0)" }.joined(separator: ", ")
        return """
        ScanForge capture: \(project.name)
        Images: pass folders \(passList)

        HIGHEST-ACCURACY RECONSTRUCTION ON A WINDOWS PC (RealityScan, free from Epic Games)
        -------------------------------------------------------------------------------
        1. Unzip. Import ONLY the pass_* folders (Inputs / Folder). Do NOT import "originals".
        \(maskStep)
        3. Alignment -> Align Images. You should get ONE component containing all passes.
           If passes stay separate, add control points on the object or use masks.
        4. Set the reconstruction region tightly around the object.
        5. SCALE: photos alone have no metric scale. Put a ruler or a known-size object next
           to the item when you scan, then in RealityScan define a distance (Scene 3D ->
           Tools -> Define distance) between two points of known spacing.
           Check at least TWO OTHER independent dimensions with calipers afterwards.
        6. Calculate model (High detail) -> Simplify if needed -> Texture -> Export (OBJ/FBX/
           GLB/STL). Use millimetres for 3D printing.

        manifest.json holds approximate ARKit camera metadata (intrinsics, poses, gravity,
        Object Capture bounding box). Use as priors at most ("approximate"), never "fixed".
        Intrinsics and poses refer to the original HEIC pixel grid, not the rotated JPEGs.

        Tips: diffuse light, no hard shadows; 60-80% overlap between neighbouring photos;
        several heights; avoid shiny/transparent/featureless objects (or use matte scan spray).
        """
    }

    enum PCExportError: LocalizedError {
        case noImages
        case unreadable(String)
        case writeFailed(String)
        var errorDescription: String? {
            switch self {
            case .noImages: return "This project has no captured images."
            case .unreadable(let name): return "Couldn't read \(name)."
            case .writeFailed(let name): return "Couldn't write \(name)."
            }
        }
    }
}
