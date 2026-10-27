import CoreImage
import CoreVideo
import Vision

/// A foreground object found in one camera frame. Geometry is normalised to the upright
/// (portrait) image: x right, y down, both 0...1.
struct SegmentedInstance: Sendable {
    let index: Int
    let boundingBox: CGRect
    let centroid: CGPoint
    /// Fraction of the image covered by the instance.
    let area: Double
    /// Top classification labels for the instance crop (only when requested).
    var labels: [(label: String, confidence: Float)] = []
    /// Average colour of the instance pixels (r, g, b in 0...1), when requested.
    var meanColor: (r: Double, g: Double, b: Double)?
}

/// Runs Apple's class-agnostic foreground instance segmentation (iOS 17+) on camera frames.
/// The sensor buffer is rotated to portrait first so every coordinate is unambiguous.
final class ObjectSegmenter {
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    /// Long side of the analysed image; enough for segmentation, cheap enough for ~2 Hz.
    private let analysisLongSide: CGFloat = 768

    struct Result {
        let instances: [SegmentedInstance]
        /// Upright analysed image size in pixels.
        let imageSize: CGSize
        /// Per-pixel instance ids (0 = background), row-major, `maskWidth * maskHeight`.
        let maskIDs: [UInt8]
        let maskWidth: Int
        let maskHeight: Int

        /// Instance id under a normalised upright point, 0 if background.
        func instanceID(at point: CGPoint) -> Int {
            let x = min(max(Int(point.x * CGFloat(maskWidth)), 0), maskWidth - 1)
            let y = min(max(Int(point.y * CGFloat(maskHeight)), 0), maskHeight - 1)
            return Int(maskIDs[y * maskWidth + x])
        }
    }

    /// - Parameters:
    ///   - pixelBuffer: ARFrame.capturedImage (landscape sensor orientation).
    ///   - classify: also run image classification + colour on each instance (prompt mode).
    func analyze(pixelBuffer: CVPixelBuffer, classify: Bool) throws -> Result {
        // Rotate sensor (landscape-right) to portrait-up and downscale.
        var image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        let scale = analysisLongSide / max(image.extent.width, image.extent.height)
        image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        image = image.transformed(by: CGAffineTransform(translationX: -image.extent.origin.x,
                                                        y: -image.extent.origin.y))
        guard let cgImage = ciContext.createCGImage(image, from: image.extent) else {
            throw SegmenterError.renderFailed
        }
        let imageSize = CGSize(width: cgImage.width, height: cgImage.height)

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up)
        let request = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([request])
        guard let observation = request.results?.first else {
            return Result(instances: [], imageSize: imageSize, maskIDs: [0], maskWidth: 1, maskHeight: 1)
        }

        let (ids, width, height) = Self.copyMask(observation.instanceMask)
        var instances = Self.measure(ids: ids, width: width, height: height,
                                     allInstances: observation.allInstances)

        if classify {
            for i in instances.indices {
                let index = instances[i].index
                guard let crop = try? observation.generateMaskedImage(
                    ofInstances: IndexSet(integer: index), from: handler,
                    croppedToInstancesExtent: true) else { continue }
                instances[i].labels = Self.classify(crop)
                instances[i].meanColor = meanColor(of: crop)
            }
        }
        return Result(instances: instances, imageSize: imageSize,
                      maskIDs: ids, maskWidth: width, maskHeight: height)
    }

    // MARK: - Helpers

    private static func copyMask(_ buffer: CVPixelBuffer) -> ([UInt8], Int, Int) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return ([0], 1, 1) }
        var ids = [UInt8](repeating: 0, count: width * height)
        let src = base.assumingMemoryBound(to: UInt8.self)
        for y in 0..<height {
            for x in 0..<width {
                ids[y * width + x] = src[y * rowBytes + x]
            }
        }
        return (ids, width, height)
    }

    private static func measure(ids: [UInt8], width: Int, height: Int,
                                allInstances: IndexSet) -> [SegmentedInstance] {
        struct Acc { var minX = Int.max, minY = Int.max, maxX = -1, maxY = -1
                     var sumX = 0, sumY = 0, count = 0 }
        var acc = [Int: Acc]()
        for y in 0..<height {
            for x in 0..<width {
                let id = Int(ids[y * width + x])
                guard id != 0, allInstances.contains(id) else { continue }
                var a = acc[id] ?? Acc()
                a.minX = min(a.minX, x); a.maxX = max(a.maxX, x)
                a.minY = min(a.minY, y); a.maxY = max(a.maxY, y)
                a.sumX += x; a.sumY += y; a.count += 1
                acc[id] = a
            }
        }
        let w = Double(width), h = Double(height), total = w * h
        return acc.compactMap { entry -> SegmentedInstance? in
            let id = entry.key, a = entry.value
            guard a.count > 0 else { return nil }
            let box = CGRect(x: Double(a.minX) / w, y: Double(a.minY) / h,
                             width: Double(a.maxX - a.minX + 1) / w,
                             height: Double(a.maxY - a.minY + 1) / h)
            let centroid = CGPoint(x: Double(a.sumX) / Double(a.count) / w,
                                   y: Double(a.sumY) / Double(a.count) / h)
            return SegmentedInstance(index: id, boundingBox: box, centroid: centroid,
                                     area: Double(a.count) / total)
        }
        .filter { $0.area > 0.002 } // ignore specks
        .sorted { $0.index < $1.index }
    }

    private static func classify(_ crop: CVPixelBuffer) -> [(label: String, confidence: Float)] {
        let request = VNClassifyImageRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: crop, orientation: .up)
        guard (try? handler.perform([request])) != nil,
              let results = request.results else { return [] }
        return results
            .filter { $0.confidence > 0.02 }
            .prefix(12)
            .map { (label: $0.identifier, confidence: $0.confidence) }
    }

    /// Average colour over the instance. The masked crop has transparent background, so the
    /// premultiplied average is divided by its alpha to recover the object colour.
    private func meanColor(of crop: CVPixelBuffer) -> (r: Double, g: Double, b: Double)? {
        let image = CIImage(cvPixelBuffer: crop)
        guard let filter = CIFilter(name: "CIAreaAverage", parameters: [
            kCIInputImageKey: image,
            kCIInputExtentKey: CIVector(cgRect: image.extent),
        ]), let output = filter.outputImage else { return nil }
        var pixel = [Float](repeating: 0, count: 4)
        ciContext.render(output, toBitmap: &pixel, rowBytes: 16,
                         bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                         format: .RGBAf, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        let alpha = Double(pixel[3])
        guard alpha > 0.01 else { return nil }
        return (Double(pixel[0]) / alpha, Double(pixel[1]) / alpha, Double(pixel[2]) / alpha)
    }

    enum SegmenterError: Error { case renderFailed }
}
