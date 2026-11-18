import Foundation
import simd

/// All geometry uses native optical axes (x right, y down, z forward) and metres.
struct CoveragePose {
    let rotation: simd_float3x3
    let centre: SIMD3<Float>

    init(rotation: simd_float3x3, centre: SIMD3<Float>) {
        self.rotation = rotation
        self.centre = centre
    }

    init(mapToCamera: RGBDWindowOptimizer.Pose) {
        let r = mapToCamera.rotation, t = mapToCamera.translation
        let inverse = simd_float3x3(columns: (
            SIMD3(Float(r[0]), Float(r[1]), Float(r[2])),
            SIMD3(Float(r[3]), Float(r[4]), Float(r[5])),
            SIMD3(Float(r[6]), Float(r[7]), Float(r[8]))))
        self.init(rotation: inverse, centre: -(inverse * SIMD3(Float(t.x), Float(t.y), Float(t.z))))
    }

    init?(_ matrix: simd_float4x4) {
        let a = matrix.columns.0, b = matrix.columns.1, c = matrix.columns.2, d = matrix.columns.3
        let r = simd_float3x3(columns: (SIMD3(a.x, a.y, a.z), SIMD3(b.x, b.y, b.z), SIMD3(c.x, c.y, c.z)))
        let gram = r.transpose * r
        for i in 0..<3 {
            for j in 0..<3 {
                guard abs(gram[i][j] - (i == j ? 1 : 0)) <= 1e-4 else { return nil }
            }
        }
        let t = SIMD3(d.x, d.y, d.z)
        guard abs(a.w) <= 1e-6, abs(b.w) <= 1e-6, abs(c.w) <= 1e-6, abs(d.w - 1) <= 1e-6,
              simd_determinant(r) > 0, simd_length_squared(t) < 1_000_000 else { return nil }
        self.init(rotation: r, centre: t)
    }

    func transform(_ p: SIMD3<Float>) -> SIMD3<Float> { rotation * p + centre }

    var rowMajor: [Float] {
        let a = rotation.columns.0, b = rotation.columns.1, c = rotation.columns.2
        return [a.x, b.x, c.x, centre.x, a.y, b.y, c.y, centre.y,
                a.z, b.z, c.z, centre.z, 0, 0, 0, 1]
    }
}

struct CoverageDepthSample {
    let point: SIMD3<Float>
    let normal: SIMD3<Float>
    let native: SIMD2<Float>
    let gridX: Int
    let gridY: Int
    let target: Bool
}

struct SurfaceCoverageSnapshot {
    struct Tint {
        let native: SIMD2<Float>
        let state: SurfaceCoverageState
    }
    struct Point {
        let position: SIMD3<Float>
        let state: SurfaceCoverageState
        let target: Bool
    }

    var time: Double?
    var tracking = false
    var prompt = "Waiting for coverage depth"
    var tint: [Tint] = []
    var points: [Point] = []
    var mesh = SurfaceTriangleMesh()
    var meshTime: Double?
    var meshLimited = false
    var gridSize = SIMD2<Int>(80, 60)
    var imageSize = SIMD2<Int>(4, 3)
    var pose: CoveragePose?
    var seenShares: [String: Double] = [:]
    var frameMetadata: [String: Any] = [:]
}

struct SurfaceCoverageGeometry {
    private struct Voxel: Hashable {
        let x: Int32, y: Int32, z: Int32

        init(x: Int32, y: Int32, z: Int32) {
            self.x = x; self.y = y; self.z = z
        }

        init(_ point: SIMD3<Float>, inverseSize: Float) {
            x = Int32(floor(point.x * inverseSize))
            y = Int32(floor(point.y * inverseSize))
            z = Int32(floor(point.z * inverseSize))
        }
    }

    // An anchor never moves. Its first two accepted centres suffice to test a third view.
    private struct Surfel {
        let point: SIMD3<Float>
        let normal: SIMD3<Float>
        var history = SurfaceCoveragePolicy.ViewHistory()
        var target = false
        var state: SurfaceCoverageState { history.state }
    }

    private struct Candidate {
        let key: Voxel
        let point: SIMD3<Float>
        let normal: SIMD3<Float>
        let target: Bool
        let good: Bool
    }

    let voxelM: Float
    private let inverseVoxelM: Float
    private let indexTracking: Bool
    private let conservativeObject: Bool
    private static let searchBucketM: Float = 0.04
    private static let inverseSearchBucketM: Float = 1 / searchBucketM
    // A thin object can expose opposite-facing surfaces in the same spatial cell.
    // Keep their histories separate; never let the first side suppress the second.
    private static let maximumLayers = 4
    private var cells: [Voxel: [Int]] = [:]
    private var buckets: [Voxel: [Int]] = [:]
    private var surfels: [Surfel] = []
    private(set) var counts = [0, 0, 0, 0]
    private(set) var targetCounts = [0, 0, 0, 0]
    private(set) var capacityOmissions = 0
    private(set) var framesWithQuality = 0
    private(set) var ambiguousSamples = 0

    init(voxelM: Float, indexTracking: Bool, conservativeObject: Bool = false) {
        self.voxelM = voxelM
        inverseVoxelM = 1 / voxelM
        self.indexTracking = indexTracking
        self.conservativeObject = conservativeObject
    }

    var isEmpty: Bool { surfels.isEmpty }
    var count: Int { surfels.count }

    var seenShares: [String: Double] { Self.shares(targetCounts) }
    var allShares: [String: Double] { Self.shares(counts) }

    private static func shares(_ counts: [Int]) -> [String: Double] {
        let total = counts.reduce(0, +)
        guard total > 0 else { return [:] }
        return Dictionary(uniqueKeysWithValues: SurfaceCoverageState.allCases.map { ($0.key, Double(counts[$0.rawValue]) / Double(total)) })
    }

    private func qualifies(_ point: SIMD3<Float>, normal: SIMD3<Float>, from pose: CoveragePose,
                           sharp: ClosedRange<Float>?) -> Bool {
        SurfaceCoveragePolicy.qualifies(point: point, normal: normal, camera: pose.centre,
                                        forward: pose.rotation.columns.2, sharp: sharp,
                                        normalMarginDegrees: conservativeObject ? 10 : 0)
    }

    private func matches(_ sample: Candidate, surfel: Surfel) -> Bool {
        aligned(sample.point, sample.normal, surfel.point, surfel.normal)
    }

    private func aligned(_ point: SIMD3<Float>, _ normal: SIMD3<Float>, _ anchor: SIMD3<Float>, _ anchorNormal: SIMD3<Float>) -> Bool {
        simd_dot(normal, anchorNormal) >= (conservativeObject ? Float(cos(25 * Double.pi / 180)) : 0.5)
            && abs(simd_dot(point - anchor, anchorNormal)) <= (conservativeObject ? 0.004 : voxelM * 0.5)
    }

    private enum Association { case matched(Int), missing, ambiguous }

    private func association(_ sample: Candidate) -> Association {
        if !conservativeObject {
            let closest = cells[sample.key, default: []].filter { matches(sample, surfel: surfels[$0]) }.min {
                simd_length_squared(sample.point - surfels[$0].point) < simd_length_squared(sample.point - surfels[$1].point)
            }
            return closest.map { .matched($0) } ?? .missing
        }
        let tangent: Float = 0.013, normalLimit: Float = 0.004
        let radius2 = tangent * tangent + normalLimit * normalLimit
        let cosine = Float(cos(25 * Double.pi / 180))
        var neighbours: [(distance: Float, index: Int, adjacent: Bool)] = []
        for z in -2...2 { for y in -2...2 { for x in -2...2 {
            let key = Voxel(x: sample.key.x + Int32(x), y: sample.key.y + Int32(y), z: sample.key.z + Int32(z))
            for i in cells[key, default: []] {
                let d = simd_length_squared(sample.point - surfels[i].point)
                if d <= radius2 { neighbours.append((d, i, max(abs(x), abs(y), abs(z)) <= 1)) }
            }
        } } }
        neighbours.sort { $0.distance < $1.distance }
        var plausible: [(cost: Float, index: Int)] = []
        for entry in neighbours.prefix(12) where entry.adjacent {
            let surfel = surfels[entry.index]
            let signed = simd_dot(sample.point - surfel.point, surfel.normal)
            let dot = simd_dot(sample.normal, surfel.normal)
            let tangential2 = max(0, entry.distance - signed * signed)
            guard dot >= cosine, abs(signed) <= normalLimit, tangential2 <= tangent * tangent else { continue }
            let cost = tangential2 / (tangent * tangent) + signed * signed / (normalLimit * normalLimit) + (1 - dot) / (1 - cosine)
            plausible.append((cost, entry.index))
        }
        plausible.sort { $0.cost < $1.cost }
        guard let best = plausible.first else { return .missing }
        if plausible.count > 1 {
            let rival = plausible[1]
            let a = surfels[best.index], b = surfels[rival.index]
            let sameLayer = simd_dot(a.normal, b.normal) >= Float(cos(16 * Double.pi / 180))
                && abs(simd_dot(a.point - b.point, a.normal)) <= 0.003
            if rival.cost <= best.cost + 0.22, !sameLayer { return .ambiguous }
        }
        return .matched(best.index)
    }

    mutating func integrate(_ samples: [CoverageDepthSample], pose: CoveragePose, sharp: ClosedRange<Float>?) {
        var preferred: [Voxel: [Int]] = [:]
        var candidates: [Candidate] = []
        candidates.reserveCapacity(samples.count)
        for sample in samples {
            let p = pose.transform(sample.point), normal = pose.rotation * sample.normal
            let key = Voxel(p, inverseSize: inverseVoxelM)
            let good = qualifies(p, normal: normal, from: pose, sharp: sharp)
            let candidate = Candidate(key: key, point: p, normal: normal, target: sample.target, good: good)
            let existing = preferred[key, default: []]
            if let i = existing.first(where: {
                aligned(p, normal, candidates[$0].point, candidates[$0].normal)
            }) {
                if good && !candidates[i].good { candidates[i] = candidate }
            } else if existing.count < Self.maximumLayers {
                preferred[key, default: []].append(candidates.count)
                candidates.append(candidate)
            }
        }
        var anyQuality = false
        let associations = candidates.map { association($0) }
        var observed = Set<Int>()
        for (sample, association) in zip(candidates, associations) {
            let i: Int
            let layers = cells[sample.key, default: []]
            if case .ambiguous = association { ambiguousSamples += 1; continue }
            if case .matched(let existing) = association {
                i = existing
            } else if let existing = layers.first(where: { matches(sample, surfel: surfels[$0]) }) {
                i = existing
            } else {
                guard surfels.count < (conservativeObject ? 30_000 : SurfaceCoveragePolicy.capacity), layers.count < Self.maximumLayers
                else { capacityOmissions += 1; continue }
                i = surfels.count
                cells[sample.key, default: []].append(i)
                surfels.append(Surfel(point: sample.point, normal: sample.normal))
                counts[SurfaceCoverageState.unknown.rawValue] += 1
                if indexTracking {
                    let bucket = Voxel(sample.point, inverseSize: Self.inverseSearchBucketM)
                    buckets[bucket, default: []].append(i)
                }
            }
            guard matches(sample, surfel: surfels[i]) else { continue }
            let oldState = surfels[i].state.rawValue
            if sample.target, !surfels[i].target {
                surfels[i].target = true
                targetCounts[oldState] += 1
            }
            if !observed.contains(i), sample.good && qualifies(surfels[i].point, normal: surfels[i].normal, from: pose, sharp: sharp) {
                let anchor = surfels[i].point
                surfels[i].history.observe(centre: pose.centre, anchor: anchor, viewMarginDegrees: conservativeObject ? 8 : 0)
                observed.insert(i)
                anyQuality = true
            }
            let newState = surfels[i].state.rawValue
            if oldState != newState {
                counts[oldState] -= 1
                counts[newState] += 1
                if surfels[i].target {
                    targetCounts[oldState] -= 1
                    targetCounts[newState] += 1
                }
            }
        }
        if anyQuality { framesWithQuality += 1 }
    }

    func tint(_ samples: [CoverageDepthSample], pose: CoveragePose) -> [SurfaceCoverageSnapshot.Tint] {
        samples.compactMap { sample in
            let p = pose.transform(sample.point), n = pose.rotation * sample.normal
            let key = Voxel(p, inverseSize: inverseVoxelM)
            let candidate = Candidate(key: key, point: p, normal: n, target: sample.target, good: false)
            guard case .matched(let i) = association(candidate), surfels[i].state != .unknown else { return nil }
            return .init(native: sample.native, state: surfels[i].state)
        }
    }

    /// Deterministic decimation of the whole observed surface map. Keep the target-area
    /// flag for directions without silently excluding any observed scene surfaces.
    func overview(limit: Int = 1_500) -> [SurfaceCoverageSnapshot.Point] {
        let n = surfels.count
        let step = max(1, (n + limit - 1) / limit)
        return stride(from: 0, to: n, by: step).map { j in
            let surfel = surfels[j]
            return .init(position: surfel.point, state: surfel.state, target: surfel.target)
        }
    }

    /// Short deterministic spatial search over a fixed grid. The distance and oriented-normal
    /// gates are applied before expensive point-to-plane calculations.
    func nearest(to p: SIMD3<Float>, normal: SIMD3<Float>, within radius: Float) -> (SIMD3<Float>, SIMD3<Float>)? {
        let radiusVector = SIMD3<Float>(repeating: radius)
        let lo = Voxel(p - radiusVector, inverseSize: Self.inverseSearchBucketM)
        let hi = Voxel(p + radiusVector, inverseSize: Self.inverseSearchBucketM)
        var best: Int?
        var distance = radius * radius
        for z in lo.z...hi.z {
            for y in lo.y...hi.y {
                for x in lo.x...hi.x {
                    guard let indices = buckets[Voxel(x: x, y: y, z: z)] else { continue }
                    for i in indices {
                        let s = surfels[i]
                        let squared = simd_length_squared(p - s.point)
                        guard squared < distance, simd_dot(normal, s.normal) > 0.7 else { continue }
                        best = i
                        distance = squared
                    }
                }
            }
        }
        guard let best else { return nil }
        return (surfels[best].point, surfels[best].normal)
    }
}
