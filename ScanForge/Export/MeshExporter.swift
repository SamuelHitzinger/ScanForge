import Foundation
import ModelIO
import simd

/// Writes the reconstructed geometry as binary STL or PLY ourselves (instead of relying on
/// ModelIO exporters) so units and orientation are explicit:
///   * millimetres (USD from Object Capture is metres)
///   * Z-up (slicers / CAD expect Z-up; USD is Y-up)
/// Geometry only: textures and colours are not included. Every file is re-read and checked.
enum MeshExporter {
    enum Format: String, CaseIterable, Identifiable {
        case stl, ply
        var id: String { rawValue }
        var title: String { self == .stl ? "STL (mm, for 3D printing / CAD)" : "PLY (mm, mesh)" }
    }

    struct Triangles {
        var vertices: [SIMD3<Float>] = []   // millimetres, Z-up
        var indices: [UInt32] = []          // 3 per triangle

        var triangleCount: Int { indices.count / 3 }

        var bounds: (min: SIMD3<Float>, max: SIMD3<Float>) {
            var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
            var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            for v in vertices { lo = simd_min(lo, v); hi = simd_max(hi, v) }
            return (lo, hi)
        }
    }

    enum ExportError: LocalizedError {
        case noGeometry
        case verificationFailed(String)
        var errorDescription: String? {
            switch self {
            case .noGeometry: return "The model contains no triangle geometry."
            case .verificationFailed(let why): return "Export check failed: \(why)"
            }
        }
    }

    /// Exports and verifies. Returns the file URL and the size of the result in millimetres.
    static func export(usdz: URL, format: Format, to folder: URL, baseName: String) throws -> (URL, SIMD3<Float>) {
        let mesh = try loadTriangles(usdz: usdz)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("\(baseName).\(format.rawValue)")
        switch format {
        case .stl: try writeSTL(mesh, to: url)
        case .ply: try writePLY(mesh, to: url)
        }
        let size = try verify(url: url, format: format, expected: mesh)
        return (url, size)
    }

    // MARK: - Loading

    static func loadTriangles(usdz: URL) throws -> Triangles {
        let asset = MDLAsset(url: usdz)
        var result = Triangles()
        for case let mesh as MDLMesh in asset.childObjects(of: MDLMesh.self) {
            let world = MDLTransform.globalTransform(with: mesh, atTime: 0)
            guard let positions = mesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributePosition,
                                                           as: .float3) else { continue }
            let base = UInt32(result.vertices.count)
            let stride = positions.stride
            let start = positions.dataStart
            result.vertices.reserveCapacity(result.vertices.count + mesh.vertexCount)
            for i in 0..<mesh.vertexCount {
                let p = start.advanced(by: i * stride).assumingMemoryBound(to: Float.self)
                let local = SIMD4<Float>(p[0], p[1], p[2], 1)
                let w = world * local
                // Y-up metres -> Z-up millimetres: (x, y, z) -> (x, -z, y)
                result.vertices.append(SIMD3<Float>(w.x, -w.z, w.y) * 1000)
            }
            for submesh in (mesh.submeshes as? [MDLSubmesh]) ?? [] {
                guard submesh.geometryType == .triangles else { continue }
                let buffer = submesh.indexBuffer(asIndexType: .uInt32)
                let map = buffer.map()
                let pointer = map.bytes.assumingMemoryBound(to: UInt32.self)
                result.indices.reserveCapacity(result.indices.count + submesh.indexCount)
                for i in 0..<submesh.indexCount {
                    result.indices.append(pointer[i] + base)
                }
            }
        }
        guard result.triangleCount > 0, !result.vertices.isEmpty else { throw ExportError.noGeometry }
        return result
    }

    // MARK: - Writers

    private static func writeSTL(_ mesh: Triangles, to url: URL) throws {
        var data = Data(capacity: 84 + mesh.triangleCount * 50)
        var header = Array("ScanForge binary STL, units: millimetres, Z up".utf8)
        header += [UInt8](repeating: 0, count: 80 - header.count)
        data.append(contentsOf: header)
        data.appendLE(UInt32(mesh.triangleCount))
        for t in 0..<mesh.triangleCount {
            let a = mesh.vertices[Int(mesh.indices[t * 3])]
            let b = mesh.vertices[Int(mesh.indices[t * 3 + 1])]
            let c = mesh.vertices[Int(mesh.indices[t * 3 + 2])]
            let cross = simd_cross(b - a, c - a)
            let len = simd_length(cross)
            let normal = len > 0 ? cross / len : SIMD3<Float>(0, 0, 0)
            for v in [normal, a, b, c] {
                data.appendLE(v.x); data.appendLE(v.y); data.appendLE(v.z)
            }
            data.appendLE(UInt16(0))
        }
        try data.write(to: url, options: .atomic)
    }

    private static func writePLY(_ mesh: Triangles, to url: URL) throws {
        let header = """
        ply
        format binary_little_endian 1.0
        comment ScanForge export, units: millimetres, Z up
        element vertex \(mesh.vertices.count)
        property float x
        property float y
        property float z
        element face \(mesh.triangleCount)
        property list uchar int vertex_indices
        end_header\n
        """
        var data = Data(header.utf8)
        data.reserveCapacity(data.count + mesh.vertices.count * 12 + mesh.triangleCount * 13)
        for v in mesh.vertices {
            data.appendLE(v.x); data.appendLE(v.y); data.appendLE(v.z)
        }
        for t in 0..<mesh.triangleCount {
            data.append(3)
            for k in 0..<3 { data.appendLE(Int32(bitPattern: mesh.indices[t * 3 + k])) }
        }
        try data.write(to: url, options: .atomic)
    }

    // MARK: - Verification (re-read what we wrote)

    private static func verify(url: URL, format: Format, expected: Triangles) throws -> SIMD3<Float> {
        let data = try Data(contentsOf: url)
        let (lo, hi) = expected.bounds
        var readLo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var readHi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        switch format {
        case .stl:
            guard data.count >= 84 else { throw ExportError.verificationFailed("file too short") }
            let count = Int(data.readLE(UInt32.self, at: 80))
            guard count == expected.triangleCount, count > 0 else {
                throw ExportError.verificationFailed("triangle count \(count) ≠ \(expected.triangleCount)")
            }
            guard data.count == 84 + count * 50 else { throw ExportError.verificationFailed("unexpected file size") }
            for t in 0..<count {
                for k in 1...3 {
                    let offset = 84 + t * 50 + k * 12
                    let v = SIMD3<Float>(data.readLE(Float.self, at: offset),
                                         data.readLE(Float.self, at: offset + 4),
                                         data.readLE(Float.self, at: offset + 8))
                    readLo = simd_min(readLo, v); readHi = simd_max(readHi, v)
                }
            }
        case .ply:
            guard let range = data.range(of: Data("end_header\n".utf8)) else {
                throw ExportError.verificationFailed("missing PLY header")
            }
            let start = range.upperBound
            let expectedSize = start + expected.vertices.count * 12 + expected.triangleCount * 13
            guard data.count == expectedSize else { throw ExportError.verificationFailed("unexpected file size") }
            for i in 0..<expected.vertices.count {
                let offset = start + i * 12
                let v = SIMD3<Float>(data.readLE(Float.self, at: offset),
                                     data.readLE(Float.self, at: offset + 4),
                                     data.readLE(Float.self, at: offset + 8))
                readLo = simd_min(readLo, v); readHi = simd_max(readHi, v)
            }
        }

        let size = readHi - readLo
        let expectedSize = hi - lo
        let tolerance = max(simd_reduce_max(expectedSize) * 0.001, 0.01)
        guard simd_reduce_max(simd_abs(size - expectedSize)) <= tolerance, simd_reduce_min(size) > 0 else {
            throw ExportError.verificationFailed("dimensions changed while writing")
        }
        return size
    }
}

private extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        var v = value.littleEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }

    mutating func appendLE(_ value: Float) {
        appendLE(value.bitPattern)
    }

    func readLE<T: FixedWidthInteger>(_ type: T.Type, at offset: Int) -> T {
        var value: T = 0
        Swift.withUnsafeMutableBytes(of: &value) { dest in
            _ = self.copyBytes(to: dest, from: (startIndex + offset)..<(startIndex + offset + MemoryLayout<T>.size))
        }
        return T(littleEndian: value)
    }

    func readLE(_ type: Float.Type, at offset: Int) -> Float {
        Float(bitPattern: readLE(UInt32.self, at: offset))
    }
}
