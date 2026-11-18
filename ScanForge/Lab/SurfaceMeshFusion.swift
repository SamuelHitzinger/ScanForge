import Foundation

/// Indexed triangles reconstructed from measured, truncated signed distances.
/// Unknown space is never assigned a distance and cannot acquire triangles.
struct SurfaceTriangleMesh {
    var vertices: [SIMD3<Float>] = []
    var normals: [SIMD3<Float>] = []
    var states: [SurfaceCoverageState] = []
    var indices: [UInt32] = []
    var revision: Int = 0
    var triangleCount: Int { indices.count / 3 }
}

/// Worker-owned sparse TSDF. Inputs are in one verified map frame, in metres.
/// The owner must retain observations and rebuild this volume after pose corrections.
final class SurfaceMeshFusion {
    typealias V3 = SIMD3<Float>

    struct Configuration {
        var voxelM: Float = 0.003
        var truncationVoxels: Int = 3
        var maximumVoxels = 600_000
        var maximumTriangles = 180_000
        var minimumObservations: UInt16 = 2
        var maximumSamples = 80_000
        var viewMarginDegrees = 8.0
        var incidenceMarginDegrees = 10.0
    }

    struct Sample {
        let point: V3
        let normal: V3
        let qualified: Bool
    }

    private struct Key: Hashable, Comparable {
        let x: Int32, y: Int32, z: Int32
        init(_ p: V3, inverse: Float) {
            x = Int32(floor(p.x * inverse)); y = Int32(floor(p.y * inverse)); z = Int32(floor(p.z * inverse))
        }
        init(_ x: Int32, _ y: Int32, _ z: Int32) { self.x = x; self.y = y; self.z = z }
        func adding(_ d: SIMD3<Int32>) -> Key { Key(x + d.x, y + d.y, z + d.z) }
        func position(_ size: Float) -> V3 { (V3(Float(x), Float(y), Float(z)) + V3(repeating: 0.5)) * size }
        static func < (a: Key, b: Key) -> Bool {
            a.z != b.z ? a.z < b.z : (a.y != b.y ? a.y < b.y : a.x < b.x)
        }
    }

    private struct Voxel {
        var distance: Float
        var weight: Float
        var observations: UInt16
    }

    private struct Sum { var distance: Float = 0; var weight: Float = 0 }
    private struct Evidence {
        let point: V3
        let normal: V3
        var history = SurfaceCoveragePolicy.ViewHistory()
    }
    private struct Edge: Hashable {
        let a: Key, b: Key
        init(_ a: Key, _ b: Key) { self.a = min(a, b); self.b = max(a, b) }
    }

    let configuration: Configuration
    private var voxels: [Key: Voxel] = [:]
    private var evidence: [Key: [Evidence]] = [:]
    private var lastTime = -Double.infinity
    private(set) var frames = 0
    private(set) var capacityOmissions = 0
    private(set) var rejectedSamples = 0
    var voxelCount: Int { voxels.count }

    struct Alignment {
        let cameraToMap: RGBDWindowOptimizer.Pose
        let inliers: Int
        let residualM: Double
    }

    /// Offline research comparator; not enabled by CaptureSurfaceMesh. It improved
    /// one real trajectory but worsened the known-pose fixture, so it is not a
    /// qualified replacement for visual tracking.
    /// Local frame-to-model correction, initialized by the visual pose increment.
    /// It cannot relocalize a lost object or close a large loop. Reject rank-poor
    /// geometry rather than letting a flat patch invent tangential motion.
    func align(_ samples: [Sample], cameraToMap initial: RGBDWindowOptimizer.Pose) -> Alignment? {
        typealias G = ObjectPlaneTracking
        typealias D3 = SIMD3<Double>
        guard frames >= 2, samples.count >= 90 else { return nil }
        let strideSize = max(1, (samples.count + 699) / 700)
        let selected = stride(from: 0, to: samples.count, by: strideSize).map { samples[$0] }
        let radius = configuration.voxelM * 3
        var pose = initial
        var finalCount = 0, finalResidual = 0.0
        for iteration in 0..<5 {
            var h = [Double](repeating: 0, count: 36), rhs = [Double](repeating: 0, count: 6)
            var count = 0, squaredError = 0.0
            for sample in selected {
                let local = D3(Double(sample.point.x),Double(sample.point.y),Double(sample.point.z))
                let p = pose.transform(local)
                let nLocal = D3(Double(sample.normal.x),Double(sample.normal.y),Double(sample.normal.z))
                let n = pose.transform(nLocal) - pose.translation
                let point = V3(Float(p.x),Float(p.y),Float(p.z)), normal = V3(Float(n.x),Float(n.y),Float(n.z))
                guard Self.finite(point), Self.maximumAbs(point) < 100,
                      let patch = nearestEvidence(point, normal: normal, radius: radius) else { continue }
                let target = D3(Double(patch.point.x),Double(patch.point.y),Double(patch.point.z))
                let plane = D3(Double(patch.normal.x),Double(patch.normal.y),Double(patch.normal.z))
                let residual = G.dot(p-target,plane)
                guard abs(residual) <= Double(radius) else { continue }
                let rotation = G.cross(p-pose.translation,plane)
                // Normalize rotation columns to metres at a 30 cm working distance.
                let j = [rotation.x/0.3,rotation.y/0.3,rotation.z/0.3,plane.x,plane.y,plane.z]
                let weight = min(1,0.003/max(abs(residual),1e-9))
                for row in 0..<6 {
                    rhs[row] -= weight*j[row]*residual
                    for col in 0...row { h[row*6+col] += weight*j[row]*j[col] }
                }
                squaredError += residual*residual; count += 1
            }
            guard count >= 90, count * 3 >= selected.count else { return nil }
            // Cholesky pivot ratio rejects all six unconstrained motion axes.
            var l = [Double](repeating: 0, count: 36), pivots: [Double] = []
            var delta = rhs
            for row in 0..<6 {
                for col in 0...row {
                    var value = h[row*6+col]
                    for k in 0..<col { value -= l[row*6+k]*l[col*6+k] }
                    if row == col {
                        guard value.isFinite, value > 1e-8 else { return nil }
                        pivots.append(value); l[row*6+col] = sqrt(value)
                    } else { l[row*6+col] = value/l[col*6+col]; delta[row] -= l[row*6+col]*delta[col] }
                }
                delta[row] /= l[row*6+row]
            }
            guard pivots.min()! / pivots.max()! > 0.0005 else { return nil }
            for row in stride(from: 5, through: 0, by: -1) {
                for k in (row+1)..<6 { delta[row] -= l[k*6+row]*delta[k] }
                delta[row] /= l[row*6+row]
            }
            finalCount = count; finalResidual = sqrt(squaredError/Double(count))
            if iteration == 4 { break }
            let turn = D3(delta[0],delta[1],delta[2])/0.3, shift = D3(delta[3],delta[4],delta[5])
            let angle = G.length(turn)
            guard angle < 0.06, G.length(shift) < 0.01 else { return nil }
            let rotation = Self.rotationVector(turn)
            let rotated = G.compose(.init(rotation: rotation, translation: .zero), .init(rotation: pose.rotation, translation: .zero))
            pose = .init(rotation: rotated.rotation, translation: pose.translation+shift)
        }
        guard finalResidual < Double(configuration.voxelM)*1.5,
              G.length(pose.translation-initial.translation) < 0.02 else { return nil }
        return Alignment(cameraToMap: pose, inliers: finalCount, residualM: finalResidual)
    }

    private func nearestEvidence(_ point: V3, normal: V3, radius: Float) -> Evidence? {
        let key = Key(point, inverse: 1/configuration.voxelM)
        var nearest: Evidence?, best = radius*radius
        for z: Int32 in -3...3 { for y: Int32 in -3...3 { for x: Int32 in -3...3 {
            for patch in evidence[key.adding(SIMD3(x,y,z))] ?? [] {
                guard Self.dot(normal,patch.normal) > 0.8 else { continue }
                let d = point-patch.point, distance = Self.dot(d,d)
                if distance < best { nearest = patch; best = distance }
            }
        } } }
        return nearest
    }

    private static func rotationVector(_ v: SIMD3<Double>) -> [Double] {
        let a = sqrt(v.x*v.x+v.y*v.y+v.z*v.z)
        if a < 1e-12 { return [1,0,0,0,1,0,0,0,1] }
        let x = v.x/a, y = v.y/a, z = v.z/a, c = cos(a), s = sin(a), d = 1-c
        return [c+x*x*d,x*y*d-z*s,x*z*d+y*s, y*x*d+z*s,c+y*y*d,y*z*d-x*s,
                z*x*d-y*s,z*y*d+x*s,c+z*z*d]
    }

    init(configuration: Configuration = Configuration()) {
        precondition(configuration.voxelM.isFinite && (0.001...0.1).contains(configuration.voxelM))
        precondition((1...6).contains(configuration.truncationVoxels))
        precondition(configuration.maximumVoxels > 0 && configuration.maximumTriangles > 0)
        precondition(configuration.minimumObservations > 0 && configuration.maximumSamples > 0)
        self.configuration = configuration
    }

    /// Multiple rays in one frame are averaged before fusion. They count as one
    /// observation, so dense pixels cannot masquerade as independent measurements.
    @discardableResult
    func integrate(_ samples: [Sample], camera: V3, time: Double) -> Bool {
        guard time.isFinite, time > lastTime, Self.finite(camera),
              samples.count <= configuration.maximumSamples else { return false }
        lastTime = time
        let size = configuration.voxelM, inverse = 1 / size
        let truncation = size * Float(configuration.truncationVoxels)
        var sums: [Key: Sum] = [:]
        var surface: [Key: Sample] = [:]
        sums.reserveCapacity(min(configuration.maximumVoxels, samples.count * 4))
        for sample in samples {
            let delta = sample.point - camera
            let length = Self.length(delta), normalLength = Self.length(sample.normal)
            guard Self.finite(sample.point), Self.finite(sample.normal),
                  length > 0.05, length < 8, normalLength > 0.5, normalLength < 1.5,
                  Self.maximumAbs(sample.point) < 100 else { rejectedSamples += 1; continue }
            let ray = delta / length, normal = sample.normal / normalLength
            let incidence = -Self.dot(ray, normal)
            guard incidence > 0.25 else { rejectedSamples += 1; continue }
            let weight = incidence * incidence
            var visited = Set<Key>()
            for step in -configuration.truncationVoxels...configuration.truncationVoxels {
                let key = Key(sample.point + ray * (Float(step) * size), inverse: inverse)
                guard visited.insert(key).inserted else { continue }
                // A local plane avoids an orientation-dependent surface offset.
                let distance = Self.dot(key.position(size) - sample.point, normal)
                // Only one cell behind the measured surface has occupied support.
                // A symmetric wide band lets the opposite face of a thin object
                // erase this face with a contradictory negative distance.
                guard distance >= -size, distance <= truncation else { continue }
                if sums[key] == nil && sums.count == configuration.maximumVoxels {
                    capacityOmissions += 1
                    continue
                }
                var sum = sums[key] ?? Sum()
                sum.distance += distance * weight; sum.weight += weight
                sums[key] = sum
            }
            let key = Key(sample.point, inverse: inverse)
            if surface[key] == nil || sample.qualified && surface[key]?.qualified == false {
                surface[key] = Sample(point: sample.point, normal: normal, qualified: sample.qualified)
            }
        }
        guard !sums.isEmpty else { return false }
        for (key, sum) in sums {
            let value = sum.distance / sum.weight
            // Clamp each frame's contribution: pixel density is not confidence.
            let weight = min(1, sum.weight)
            if var old = voxels[key] {
                old.distance = (old.distance * old.weight + value * weight) / (old.weight + weight)
                old.weight = min(32, old.weight + weight)
                if old.observations < .max { old.observations += 1 }
                voxels[key] = old
            } else if voxels.count < configuration.maximumVoxels {
                voxels[key] = Voxel(distance: value, weight: weight, observations: 1)
            } else { capacityOmissions += 1 }
        }
        for (key, sample) in surface where voxels[key] != nil {
            var layers = evidence[key] ?? []
            let matched = layers.firstIndex {
                Self.dot($0.normal, sample.normal) > 0.8
                    && abs(Self.dot(sample.point - $0.point, $0.normal)) < size
            }
            let index: Int
            if let matched { index = matched }
            else {
                guard layers.count < 2 else { continue }
                index = layers.count
                layers.append(Evidence(point: sample.point, normal: sample.normal))
            }
            let ray = camera - sample.point
            let limit = Float(cos((70 - configuration.incidenceMarginDegrees) * .pi / 180))
            if sample.qualified && Self.dot(sample.normal, ray) > limit * Self.length(ray) {
                layers[index].history.observe(centre: camera, anchor: layers[index].point,
                    viewMarginDegrees: configuration.viewMarginDegrees)
            }
            evidence[key] = layers
        }
        frames += 1
        return true
    }

    /// Shared edge vertices produce connected triangles across voxel boundaries.
    /// All eight corners must have measured support. No hole filling, hull or prior.
    func mesh() -> SurfaceTriangleMesh {
        let size = configuration.voxelM
        var result = SurfaceTriangleMesh(revision: frames)
        var vertexByEdge: [Edge: UInt32] = [:]
        let corners = Self.corners, tetrahedra = Self.tetrahedra
        func vertex(_ a: Int, _ b: Int, _ keys: [Key], _ values: [Float]) -> UInt32 {
            let edge = Edge(keys[a], keys[b])
            if let existing = vertexByEdge[edge] { return existing }
            let fraction = values[a] / (values[a] - values[b])
            let p = keys[a].position(size), q = keys[b].position(size)
            let index = UInt32(result.vertices.count)
            result.vertices.append(p + (q - p) * fraction)
            result.normals.append(.zero)
            vertexByEdge[edge] = index
            return index
        }
        func triangle(_ a: UInt32, _ b: UInt32, _ c: UInt32, outward: V3) {
            guard result.triangleCount < configuration.maximumTriangles else { return }
            var b = b, c = c
            let p = result.vertices[Int(a)], q = result.vertices[Int(b)], r = result.vertices[Int(c)]
            var normal = Self.cross(q - p, r - p)
            guard Self.dot(normal, normal) > size * size * size * size * 1e-10 else { return }
            if Self.dot(normal, outward) < 0 { swap(&b, &c); normal = -normal }
            result.indices.append(contentsOf: [a, b, c])
            for i in [a, b, c] { result.normals[Int(i)] += normal }
        }
        for origin in voxels.keys.sorted() {
            if result.triangleCount >= configuration.maximumTriangles { break }
            let keys = corners.map { origin.adding($0) }
            let measurements = keys.compactMap { voxels[$0] }
            guard measurements.count == 8,
                  measurements.allSatisfy({ $0.observations >= configuration.minimumObservations }) else { continue }
            let values = measurements.map(\.distance)
            guard values.contains(where: { $0 < 0 }), values.contains(where: { $0 >= 0 }) else { continue }
            for tetrahedron in tetrahedra {
                let inside = tetrahedron.filter { values[$0] < 0 }
                let outside = tetrahedron.filter { values[$0] >= 0 }
                guard !inside.isEmpty, !outside.isEmpty else { continue }
                let positiveCentre: V3 = outside.reduce(V3.zero) { $0 + keys[$1].position(size) } / Float(outside.count)
                let negativeCentre: V3 = inside.reduce(V3.zero) { $0 + keys[$1].position(size) } / Float(inside.count)
                let outward = positiveCentre - negativeCentre
                if inside.count == 1 {
                    let v = outside.map { vertex(inside[0], $0, keys, values) }
                    triangle(v[0], v[1], v[2], outward: outward)
                } else if outside.count == 1 {
                    let v = inside.map { vertex(outside[0], $0, keys, values) }
                    triangle(v[0], v[1], v[2], outward: outward)
                } else {
                    let a = vertex(inside[0], outside[0], keys, values)
                    let b = vertex(inside[0], outside[1], keys, values)
                    let c = vertex(inside[1], outside[0], keys, values)
                    let d = vertex(inside[1], outside[1], keys, values)
                    triangle(a, b, c, outward: outward)
                    triangle(b, d, c, outward: outward)
                }
            }
        }
        for i in result.normals.indices {
            let length = Self.length(result.normals[i])
            if length > 1e-12 { result.normals[i] /= length }
        }
        result.states = zip(result.vertices, result.normals).map { state(at: $0, normal: $1) }
        return result
    }

    private func state(at point: V3, normal: V3) -> SurfaceCoverageState {
        let key = Key(point, inverse: 1 / configuration.voxelM)
        var nearest: (Float, SurfaceCoverageState)?
        let limit = configuration.voxelM * configuration.voxelM * 4
        for z: Int32 in -1...1 { for y: Int32 in -1...1 { for x: Int32 in -1...1 {
            for patch in evidence[key.adding(SIMD3(x, y, z))] ?? [] {
                guard Self.dot(normal, patch.normal) > 0.7 else { continue }
                let delta = patch.point - point, distance = Self.dot(delta, delta)
                if distance < limit && distance < (nearest?.0 ?? .infinity) {
                    nearest = (distance, patch.history.state)
                }
            }
        } } }
        return nearest?.1 ?? .unknown
    }

    private static let corners: [SIMD3<Int32>] = [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(1,1,0), SIMD3(0,1,0),
        SIMD3(0,0,1), SIMD3(1,0,1), SIMD3(1,1,1), SIMD3(0,1,1)]
    private static let tetrahedra = [[0,5,1,6], [0,1,2,6], [0,2,3,6], [0,3,7,6], [0,7,4,6], [0,4,5,6]]
    private static func finite(_ p: V3) -> Bool { p.x.isFinite && p.y.isFinite && p.z.isFinite }
    private static func maximumAbs(_ p: V3) -> Float { max(abs(p.x), abs(p.y), abs(p.z)) }
    private static func dot(_ a: V3, _ b: V3) -> Float { a.x*b.x + a.y*b.y + a.z*b.z }
    private static func length(_ a: V3) -> Float { sqrt(dot(a, a)) }
    private static func cross(_ a: V3, _ b: V3) -> V3 {
        V3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x)
    }
}
