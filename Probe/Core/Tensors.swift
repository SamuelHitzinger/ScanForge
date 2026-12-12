import CoreML
import CoreVideo
import Foundation

/// MLMultiArray helpers. Float16 is native on arm64 (iPhone, Apple-silicon Mac); the
/// command-line target is built for arm64 only.
enum Tensor {
    static func elementBytes(_ t: MLMultiArrayDataType) -> Int? {
        switch t {
        case .float16: return 2
        case .float32: return 4
        case .double: return 8
        case .int32: return 4
        default: return nil
        }
    }

    /// A new, zero-filled array (or filled with `fill` for float16).
    static func make(_ shape: [Int], _ type: MLMultiArrayDataType = .float16, fill: Float = 0) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        if type == .float16 {
            a.dataPointer.assumingMemoryBound(to: Float16.self).update(repeating: Float16(fill), count: a.count)
        } else if fill == 0, let b = elementBytes(type) {
            memset(a.dataPointer, 0, a.count * b)
        } else {
            for i in 0..<a.count { a[i] = NSNumber(value: fill) }
        }
        return a
    }

    static func isContiguous(_ a: MLMultiArray) -> Bool {
        var stride = 1
        for d in a.shape.indices.reversed() {
            if a.shape[d].intValue > 1 && a.strides[d].intValue != stride { return false }
            stride *= a.shape[d].intValue
        }
        return true
    }

    /// The array's values in logical (row-major) order as Float16; handles padded strides.
    static func halves(_ a: MLMultiArray) -> [Float16] {
        let n = a.count
        if a.dataType == .float16 {
            let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
            if isContiguous(a) { return Array(UnsafeBufferPointer(start: p, count: n)) }
            let shape = a.shape.map { $0.intValue }, strides = a.strides.map { $0.intValue }
            var out = [Float16](repeating: 0, count: n)
            var k = 0
            func walk(_ d: Int, _ base: Int) {
                if d == shape.count - 1 {
                    let s = strides[d]
                    for i in 0..<shape[d] { out[k] = p[base + i * s]; k += 1 }
                    return
                }
                for i in 0..<shape[d] { walk(d + 1, base + i * strides[d]) }
            }
            if shape.isEmpty { return [p[0]] }
            walk(0, 0)
            return out
        }
        if a.dataType == .float32 && isContiguous(a) {
            let p = a.dataPointer.assumingMemoryBound(to: Float.self)
            return (0..<n).map { Float16(p[$0]) }
        }
        return (0..<n).map { Float16(a[$0].floatValue) }
    }

    /// The array's values in logical (row-major) order as Float32 (exact for float16 and
    /// float32 arrays); handles padded strides.
    static func floats(_ a: MLMultiArray) -> [Float] {
        let n = a.count
        let shape = a.shape.map { $0.intValue }, strides = a.strides.map { $0.intValue }
        func gather<T>(_ p: UnsafePointer<T>, _ conv: (T) -> Float) -> [Float] {
            if isContiguous(a) { return (0..<n).map { conv(p[$0]) } }
            if shape.isEmpty { return [conv(p[0])] }
            var out = [Float](repeating: 0, count: n)
            var k = 0
            func walk(_ d: Int, _ base: Int) {
                if d == shape.count - 1 {
                    for i in 0..<shape[d] { out[k] = conv(p[base + i * strides[d]]); k += 1 }
                    return
                }
                for i in 0..<shape[d] { walk(d + 1, base + i * strides[d]) }
            }
            walk(0, 0)
            return out
        }
        switch a.dataType {
        case .float16: return gather(UnsafePointer(a.dataPointer.assumingMemoryBound(to: Float16.self))) { Float($0) }
        case .float32: return gather(UnsafePointer(a.dataPointer.assumingMemoryBound(to: Float.self))) { $0 }
        default: return (0..<n).map { a[$0].floatValue }
        }
    }

    /// Copies `src` into a float16 array that this code made (contiguous).
    static func put(_ src: [Float16], into dst: MLMultiArray, at offset: Int) {
        let p = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        src.withUnsafeBufferPointer { s in
            (p + offset).update(from: s.baseAddress!, count: s.count)
        }
    }

    static func set(_ dst: MLMultiArray, _ index: Int, _ value: Float16) {
        dst.dataPointer.assumingMemoryBound(to: Float16.self)[index] = value
    }

    static func scalar(_ a: MLMultiArray, _ index: Int = 0) -> Float {
        guard index >= 0, index < a.count else { return .nan }
        return a[index].floatValue
    }

    static func shapeString(_ a: MLMultiArray) -> String {
        a.shape.map { "\($0)" }.joined(separator: "x")
    }
}

enum PixelBuffers {
    /// An IOSurface-backed buffer filled with a smooth synthetic pattern (BGRA or one-channel
    /// 8 bit); other formats are zero-filled when they are not planar.
    static func make(width: Int, height: Int, format: OSType = kCVPixelFormatType_32BGRA) throws -> CVPixelBuffer {
        var out: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        let r = CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attrs as CFDictionary, &out)
        guard r == kCVReturnSuccess, let buf = out else {
            throw ProbeError("CVPixelBufferCreate \(width)x\(height) format \(format) failed: \(r)")
        }
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        guard !CVPixelBufferIsPlanar(buf), let base = CVPixelBufferGetBaseAddress(buf) else {
            throw ProbeError("synthetic image: planar format \(format) not supported")
        }
        let rowBytes = CVPixelBufferGetBytesPerRow(buf)
        let p = base.assumingMemoryBound(to: UInt8.self)
        // A lit ellipse ("object", 40 % of the frame) on a graded background, with some texture.
        let cx = Double(width) / 2, cy = Double(height) / 2
        let ax = Double(width) * 0.36, ay = Double(height) * 0.36
        for y in 0..<height {
            let row = p + y * rowBytes
            for x in 0..<width {
                let dx = (Double(x) - cx) / ax, dy = (Double(y) - cy) / ay
                let inside = dx * dx + dy * dy < 1
                let tex = UInt8(truncatingIfNeeded: (x * 7 + y * 13) ^ (x >> 3) ^ (y >> 2)) & 31
                let lum = inside ? UInt8(170) : UInt8(40 + (y * 60) / max(1, height))
                let v = lum &+ tex
                if format == kCVPixelFormatType_32BGRA || format == kCVPixelFormatType_32ARGB {
                    row[x * 4 + 0] = inside ? v / 2 : v
                    row[x * 4 + 1] = v
                    row[x * 4 + 2] = inside ? v : v / 2
                    row[x * 4 + 3] = 255
                } else if format == kCVPixelFormatType_OneComponent8 {
                    row[x] = v
                }
            }
            if format != kCVPixelFormatType_32BGRA && format != kCVPixelFormatType_32ARGB
                && format != kCVPixelFormatType_OneComponent8 {
                memset(row, 0, rowBytes)
            }
        }
        return buf
    }
}

/// Inputs of the right names, shapes and types for any model, from its description: zeros
/// for arrays (the default shape of a flexible input), the synthetic pattern for images.
/// Enough for timing a graph without data-dependent control flow; says nothing of quality.
enum SyntheticInputs {
    static func make(for d: MLModelDescription, shapes: [String: [Int]] = [:]) throws -> MLFeatureProvider {
        var f: [String: MLFeatureValue] = [:]
        for (name, desc) in d.inputDescriptionsByName {
            switch desc.type {
            case .multiArray:
                guard let c = desc.multiArrayConstraint else { throw ProbeError("input \(name): no array constraint") }
                var shape = shapes[name] ?? c.shape.map { $0.intValue }
                if shape.isEmpty {
                    let sc = c.shapeConstraint
                    if let e = sc.enumeratedShapes.first { shape = e.map { $0.intValue } }
                    else { shape = sc.sizeRangeForDimension.map { $0.rangeValue.location } }
                }
                f[name] = MLFeatureValue(multiArray: try Tensor.make(shape, c.dataType))
            case .image:
                guard let c = desc.imageConstraint else { throw ProbeError("input \(name): no image constraint") }
                f[name] = MLFeatureValue(pixelBuffer: try PixelBuffers.make(width: c.pixelsWide, height: c.pixelsHigh, format: c.pixelFormatType))
            case .int64:
                f[name] = MLFeatureValue(int64: 0)
            case .double:
                f[name] = MLFeatureValue(double: 0)
            default:
                throw ProbeError("input \(name): feature type \(desc.type.rawValue) not supported by the synthetic inputs")
            }
        }
        return try MLDictionaryFeatureProvider(dictionary: f)
    }

    /// name: shape for the log.
    static func describe(_ d: MLModelDescription) -> [String: String] {
        var r: [String: String] = [:]
        for (name, desc) in d.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                r[name] = "array " + c.shape.map { "\($0)" }.joined(separator: "x") + " type \(c.dataType.rawValue)"
            } else if let c = desc.imageConstraint {
                r[name] = "image \(c.pixelsWide)x\(c.pixelsHigh) format \(c.pixelFormatType)"
            } else {
                r[name] = "type \(desc.type.rawValue)"
            }
        }
        return r
    }
}

/// Summary figures of a list of durations given in seconds; reported in milliseconds.
enum Stats {
    static func ms(_ seconds: [Double]) -> [String: Any] {
        guard !seconds.isEmpty else { return ["n": 0] }
        let v = seconds.map { $0 * 1000 }.sorted()
        func pct(_ q: Double) -> Double {
            let pos = q * Double(v.count - 1)
            let lo = Int(pos.rounded(.down)), hi = min(v.count - 1, lo + 1)
            return v[lo] + (v[hi] - v[lo]) * (pos - Double(lo))
        }
        return ["n": v.count, "median": pct(0.5), "p90": pct(0.9), "max": v.last!, "min": v.first!,
                "mean": v.reduce(0, +) / Double(v.count)]
    }

    static func median(_ seconds: [Double]) -> Double {
        guard !seconds.isEmpty else { return .nan }
        let v = seconds.sorted()
        return v.count % 2 == 1 ? v[v.count / 2] : (v[v.count / 2 - 1] + v[v.count / 2]) / 2
    }
}
