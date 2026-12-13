import CoreVideo
import Foundation

/// Small, fixed amount of work at either resolution. No image or depth retained.
/// The centre stays comparable across box drift, target loss, and scene scans.
struct FramePhotometry {
    let reading: CaptureLight.Reading
    let sharpness: Double
    let noise: Double?

    var metadata: [String: Any] {
        let c = reading.centre
        var values: [String: Any] = ["version": 1, "mean": c.mean, "p95": c.p95,
            "dark": c.dark, "bright": c.bright, "laplacian_variance": sharpness,
            "subject_mean": reading.subject.mean, "subject_p95": reading.subject.p95,
            "subject_bright": reading.subject.bright, "subject_dark": reading.subject.dark]
        if let noise { values["flat_noise_rms"] = noise }
        return values
    }

    static func sample(_ buffer: CVPixelBuffer, subject: CGRect) -> FramePhotometry? {
        guard !subject.isNull, !subject.isEmpty,
              [subject.minX, subject.minY, subject.maxX, subject.maxY].allSatisfy({ $0.isFinite && (0...1).contains($0) }),
              CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
              CVPixelBufferGetPlaneCount(buffer) >= 2,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let y = base.assumingMemoryBound(to: UInt8.self)
        let w = CVPixelBufferGetWidthOfPlane(buffer, 0), h = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let row = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        guard w >= 8, h >= 8, row >= w else { return nil }
        var sum = 0.0, squares = 0.0, noiseEnergy = 0.0, flat = 0
        func measure(_ region: CGRect, detail: Bool) -> CaptureLight {
            let columns = detail ? 48 : 24, rows = detail ? 36 : 18
            let n = columns * rows
            var histogram = [Int](repeating: 0, count: 256)
            var total = 0, dark = 0, bright = 0
            for j in 0..<rows {
                let v = region.minY + region.height * (CGFloat(j) + 0.5) / CGFloat(rows)
                let offset = min(h - 2, max(1, Int(v * CGFloat(h)))) * row
                for i in 0..<columns {
                    let u = region.minX + region.width * (CGFloat(i) + 0.5) / CGFloat(columns)
                    let p = offset + min(w - 2, max(1, Int(u * CGFloat(w))))
                    let a = Int(y[p])
                    total += a
                    histogram[a] += 1
                    if a <= 5 { dark += 1 }
                    if a >= 250 { bright += 1 }
                    if detail {
                        let b = Int(y[p+1]), c = Int(y[p+row])
                        let left = Int(y[p-1]), up = Int(y[p-row])
                        let lap = Double(4*a - left - up - b - c)
                        sum += lap
                        squares += lap * lap
                        // Diagonal high-pass cancels a ramp. Avoid strong edges.
                        if abs(left-b) + abs(up-c) <= 8 {
                            let residual = Double(a - b - c + Int(y[p+row+1])) / 2
                            noiseEnergy += residual * residual
                            flat += 1
                        }
                    }
                }
            }
            var count = 0, p95 = 0
            for code in histogram.indices {
                count += histogram[code]
                if count * 20 >= n * 19 { p95 = code; break }
            }
            return CaptureLight(mean: Double(total)/Double(n), dark: Double(dark)/Double(n),
                                bright: Double(bright)/Double(n), p95: p95)
        }
        let centre = measure(CGRect(x: 1.0/3, y: 1.0/3, width: 1.0/3, height: 1.0/3), detail: true)
        let target = measure(subject, detail: false)
        let n = 48.0 * 36
        return FramePhotometry(reading: .init(centre: centre, subject: target),
            sharpness: max(0, squares/n - (sum/n)*(sum/n)),
            noise: flat >= 64 ? sqrt(noiseEnergy/Double(flat)) : nil)
    }
}
