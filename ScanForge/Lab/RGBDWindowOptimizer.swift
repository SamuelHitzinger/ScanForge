import Foundation

/// Small metric bundle-adjustment window. Image observations refine both camera poses
/// and landmarks; axial LiDAR samples are uncertain priors, not fixed 3-D truth.
/// Coordinates are metres and native optical x-right/y-down/z-forward.
enum RGBDWindowOptimizer {
    typealias V3 = SIMD3<Double>

    struct Camera {
        let fx: Double, fy: Double, cx: Double, cy: Double
        var skew = 0.0
        var valid: Bool { [fx, fy, cx, cy, skew].allSatisfy(\.isFinite) && fx > 0 && fy > 0 }
    }

    struct Pose {
        /// Row-major rotation and translation, map -> camera.
        var rotation: [Double]
        var translation: V3
        static let identity = Pose(rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: .zero)

        func rotate(_ p: V3) -> V3 {
            V3(rotation[0] * p.x + rotation[1] * p.y + rotation[2] * p.z,
               rotation[3] * p.x + rotation[4] * p.y + rotation[5] * p.z,
               rotation[6] * p.x + rotation[7] * p.y + rotation[8] * p.z)
        }
        func transform(_ p: V3) -> V3 { rotate(p) + translation }
        var valid: Bool {
            guard rotation.count == 9, rotation.allSatisfy(\.isFinite),
                  translation.x.isFinite, translation.y.isFinite, translation.z.isFinite else { return false }
            for i in 0..<3 {
                for j in 0..<3 {
                    var value = 0.0
                    for k in 0..<3 { value += rotation[3 * k + i] * rotation[3 * k + j] }
                    if abs(value - (i == j ? 1 : 0)) > 1e-5 { return false }
                }
            }
            let r = rotation
            return r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6])
                + r[2] * (r[3] * r[7] - r[4] * r[6]) > 0.999
        }

        func updated(_ delta: ArraySlice<Double>) -> Pose {
            let d = Array(delta), x = d[0], y = d[1], z = d[2]
            let angle2 = x * x + y * y + z * z, angle = sqrt(angle2)
            let a = angle > 1e-5 ? sin(angle) / angle : 1 - angle2 / 6
            let b = angle > 1e-5 ? (1 - cos(angle)) / angle2 : 0.5 - angle2 / 24
            let R = [1 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y,
                     b * x * y + a * z, 1 - b * (x * x + z * z), b * y * z - a * x,
                     b * x * z - a * y, b * y * z + a * x, 1 - b * (x * x + y * y)]
            var combined = [Double](repeating: 0, count: 9)
            for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { combined[3 * i + j] += R[3 * i + k] * rotation[3 * k + j] } } }
            let change = Pose(rotation: R, translation: V3(d[3], d[4], d[5]))
            return Pose(rotation: combined, translation: change.transform(translation))
        }
    }

    struct Observation {
        let camera: Int
        let landmark: Int
        let pixel: SIMD2<Double>
        let depth: Double?
        var depthSigma = 0.007
        var pixelSigma: Double?
    }

    struct Baseline {
        let first: Int
        let second: Int
        let metres: Double
    }

    struct Configuration {
        var pixelSigma = 1.0
        var robustSigma = 2.5
        var minimumZ = 0.05
        var damping = 0.003
        var iterations = 6
    }

    struct Result {
        let poses: [Pose]
        let landmarks: [V3]
        let initialCost: Double
        let cost: Double
        let acceptedSteps: Int
        let attemptedSteps: Int
    }

    private struct PointBlock {
        var h = [Double](repeating: 0, count: 9)
        var g = V3.zero
        var cross: [Double] // 3 x cameraParameterCount
        init(_ count: Int) { cross = .init(repeating: 0, count: 3 * count) }
    }

    private struct System {
        var h: [Double]
        var g: [Double]
        var points: [PointBlock]
        let count: Int
        init(parameters: Int, points: Int) {
            count = parameters
            h = .init(repeating: 0, count: parameters * parameters)
            g = .init(repeating: 0, count: parameters)
            self.points = .init(repeating: PointBlock(parameters), count: points)
        }
    }

    static func optimize(poses inputPoses: [Pose], landmarks inputPoints: [V3], observations: [Observation],
                         cameras: [Camera], fixedCameras: Set<Int> = [0], fixedLandmarks: Set<Int> = [],
                         baseline: Baseline? = nil,
                         configuration config: Configuration = Configuration()) -> Result? {
        // Explicit budgets are part of the on-device contract. A larger batch must be split.
        guard (1...8).contains(inputPoses.count), (1...500).contains(inputPoints.count),
              observations.count <= 4_000, !observations.isEmpty, cameras.count == inputPoses.count,
              inputPoses.allSatisfy(\.valid), cameras.allSatisfy(\.valid),
              inputPoints.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
              !fixedCameras.isEmpty, fixedCameras.allSatisfy({ inputPoses.indices.contains($0) }),
              fixedLandmarks.allSatisfy({ inputPoints.indices.contains($0) }),
              [config.pixelSigma, config.robustSigma, config.minimumZ, config.damping].allSatisfy({ $0.isFinite && $0 > 0 }),
              (1...12).contains(config.iterations) else { return nil }
        if let baseline {
            guard baseline.first >= 0, baseline.second > baseline.first, baseline.second < inputPoses.count,
                  baseline.metres.isFinite, baseline.metres > 0, fixedCameras.count == 1,
                  fixedLandmarks.isEmpty, observations.allSatisfy({ $0.depth == nil }) else { return nil }
        }
        var cameraSeen = Set<Int>(), pointSeen = Set<Int>(), metric = !fixedLandmarks.isEmpty || baseline != nil
        for o in observations {
            guard inputPoses.indices.contains(o.camera), inputPoints.indices.contains(o.landmark),
                  o.pixel.x.isFinite, o.pixel.y.isFinite, o.depthSigma.isFinite, o.depthSigma > 0,
                  (o.pixelSigma ?? config.pixelSigma).isFinite, (o.pixelSigma ?? config.pixelSigma) > 0,
                  o.depth == nil || (o.depth!.isFinite && o.depth! > config.minimumZ) else { return nil }
            cameraSeen.insert(o.camera); pointSeen.insert(o.landmark); metric = metric || o.depth != nil
        }
        guard cameraSeen.count == inputPoses.count, pointSeen.count == inputPoints.count, metric else { return nil }
        // Every component must connect to a fixed camera; damping must not hide a free gauge.
        var connectedCameras = fixedCameras, connectedPoints = fixedLandmarks
        for _ in 0..<(inputPoses.count + 1) {
            for o in observations where connectedCameras.contains(o.camera) { connectedPoints.insert(o.landmark) }
            for o in observations where connectedPoints.contains(o.landmark) { connectedCameras.insert(o.camera) }
        }
        guard connectedCameras.count == inputPoses.count, connectedPoints.count == inputPoints.count else { return nil }
        var offsets = [Int](repeating: -1, count: inputPoses.count), parameterCount = 0
        for i in inputPoses.indices where !fixedCameras.contains(i) { offsets[i] = parameterCount; parameterCount += 6 }
        var poses = inputPoses, points = inputPoints
        if let baseline {
            guard let normalized = rescaled(poses: poses, landmarks: points, anchor: fixedCameras.first!, baseline: baseline)
            else { return nil }
            poses = normalized.poses; points = normalized.landmarks
        }
        guard let initialCost = cost(poses, points, observations, cameras, config) else { return nil }
        var currentCost = initialCost, damping = config.damping, accepted = 0, attempted = 0
        while accepted < config.iterations && attempted < config.iterations * 3 {
            guard let system = build(poses, points, observations, cameras, offsets, parameterCount, fixedLandmarks, config) else { return nil }
            var improved = false
            for _ in 0..<3 {
                attempted += 1
                guard let step = solve(system, damping: damping, fixedLandmarks: fixedLandmarks) else {
                    damping *= 10; continue
                }
                var proposed = poses
                for i in poses.indices where offsets[i] >= 0 {
                    proposed[i] = poses[i].updated(step.0[offsets[i]..<(offsets[i] + 6)])
                }
                var nextPoints = zip(points, step.1).map { $0 + $1 }
                if let baseline {
                    guard let normalized = rescaled(poses: proposed, landmarks: nextPoints,
                            anchor: fixedCameras.first!, baseline: baseline) else { damping *= 10; continue }
                    proposed = normalized.poses; nextPoints = normalized.landmarks
                }
                if let value = cost(proposed, nextPoints, observations, cameras, config), value < currentCost {
                    let improvement = currentCost - value
                    poses = proposed; points = nextPoints; currentCost = value
                    damping = max(1e-8, damping / 3); accepted += 1; improved = true
                    if improvement < 1e-8 * max(1, currentCost) {
                        return Result(poses: poses, landmarks: points, initialCost: initialCost, cost: currentCost,
                                      acceptedSteps: accepted, attemptedSteps: attempted)
                    }
                    break
                }
                damping *= 10
            }
            if !improved { break }
        }
        return Result(poses: poses, landmarks: points, initialCost: initialCost, cost: currentCost,
                      acceptedSteps: accepted, attemptedSteps: attempted)
    }

    /// Choose the metric gauge of an RGB-only solution. Rotations and all image
    /// projections stay unchanged; the caller supplies a baseline from sensor evidence.
    static func rescaled(poses: [Pose], landmarks: [V3], anchor: Int, baseline: Baseline)
        -> (poses: [Pose], landmarks: [V3])? {
        guard poses.indices.contains(anchor), poses.indices.contains(baseline.first),
              poses.indices.contains(baseline.second), baseline.metres.isFinite, baseline.metres > 0,
              poses.allSatisfy(\.valid) else { return nil }
        let centres = poses.map { pose -> V3 in
            let r = pose.rotation, t = pose.translation
            return -V3(r[0] * t.x + r[3] * t.y + r[6] * t.z,
                       r[1] * t.x + r[4] * t.y + r[7] * t.z,
                       r[2] * t.x + r[5] * t.y + r[8] * t.z)
        }
        let difference = centres[baseline.second] - centres[baseline.first]
        let span = sqrt(difference.x * difference.x + difference.y * difference.y + difference.z * difference.z)
        guard span > 1e-9, span.isFinite else { return nil }
        let origin = centres[anchor], scale = baseline.metres / span
        var changed = zip(poses, centres).map { pose, centre in
            Pose(rotation: pose.rotation, translation: -pose.rotate(origin + (centre - origin) * scale))
        }
        changed[anchor] = poses[anchor]
        let points = landmarks.map { origin + ($0 - origin) * scale }
        guard changed.allSatisfy(\.valid), points.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else { return nil }
        return (changed, points)
    }

    private static func cost(_ poses: [Pose], _ points: [V3], _ observations: [Observation],
                             _ cameras: [Camera], _ config: Configuration) -> Double? {
        var total = 0.0
        let scale2 = config.robustSigma * config.robustSigma
        for o in observations {
            let y = poses[o.camera].transform(points[o.landmark]), k = cameras[o.camera]
            guard y.z > config.minimumZ, y.x.isFinite, y.y.isFinite, y.z.isFinite else { return nil }
            let sigma = o.pixelSigma ?? config.pixelSigma
            let u = ((k.fx * y.x + k.skew * y.y) / y.z + k.cx - o.pixel.x) / sigma
            let v = (k.fy * y.y / y.z + k.cy - o.pixel.y) / sigma
            let d = o.depth.map { (y.z - $0) / o.depthSigma } ?? 0
            total += scale2 * (sqrt(1 + (u * u + v * v) / scale2) + sqrt(1 + d * d / scale2) - 2)
        }
        return total.isFinite ? total : nil
    }

    private static func build(_ poses: [Pose], _ points: [V3], _ observations: [Observation],
                              _ cameras: [Camera], _ offsets: [Int], _ count: Int,
                              _ fixedLandmarks: Set<Int>, _ config: Configuration) -> System? {
        var system = System(parameters: count, points: points.count)
        let scale2 = config.robustSigma * config.robustSigma
        for o in observations {
            let pose = poses[o.camera], p = pose.transform(points[o.landmark]), k = cameras[o.camera]
            guard p.z > config.minimumZ else { return nil }
            let iz = 1 / p.z, s = o.pixelSigma ?? config.pixelSigma
            let u = ((k.fx * p.x + k.skew * p.y) * iz + k.cx - o.pixel.x) / s
            let v = (k.fy * p.y * iz + k.cy - o.pixel.y) / s
            let d = o.depth.map { (p.z - $0) / o.depthSigma } ?? 0
            let pixelWeight = 1 / sqrt(1 + (u * u + v * v) / scale2)
            let depthWeight = 1 / sqrt(1 + d * d / scale2)
            let rows = [(V3(k.fx * iz / s, k.skew * iz / s, -(k.fx * p.x + k.skew * p.y) * iz * iz / s), u, pixelWeight),
                        (V3(0, k.fy * iz / s, -k.fy * p.y * iz * iz / s), v, pixelWeight),
                        (V3(0, 0, o.depth == nil ? 0 : 1 / o.depthSigma), d, depthWeight)]
            let offset = offsets[o.camera]
            let freePoint = !fixedLandmarks.contains(o.landmark)
            var block = system.points[o.landmark]
            for (j, residual, weight) in rows {
                let cameraJ = [p.y * j.z - p.z * j.y, p.z * j.x - p.x * j.z,
                               p.x * j.y - p.y * j.x, j.x, j.y, j.z]
                let r = pose.rotation
                let pointJ = [j.x * r[0] + j.y * r[3] + j.z * r[6],
                              j.x * r[1] + j.y * r[4] + j.z * r[7],
                              j.x * r[2] + j.y * r[5] + j.z * r[8]]
                if offset >= 0 {
                    for a in 0..<6 {
                        system.g[offset + a] += weight * cameraJ[a] * residual
                        for b in 0..<6 { system.h[(offset + a) * count + offset + b] += weight * cameraJ[a] * cameraJ[b] }
                    }
                }
                if freePoint {
                    for a in 0..<3 {
                        block.g[a] += weight * pointJ[a] * residual
                        for b in 0..<3 { block.h[3 * a + b] += weight * pointJ[a] * pointJ[b] }
                        if offset >= 0 {
                            for b in 0..<6 { block.cross[a * count + offset + b] += weight * pointJ[a] * cameraJ[b] }
                        }
                    }
                }
            }
            system.points[o.landmark] = block
        }
        return system
    }

    private static func solve(_ system: System, damping: Double, fixedLandmarks: Set<Int>) -> ([Double], [V3])? {
        let n = system.count
        var schur = system.h, rhs = system.g.map { -$0 }
        for i in 0..<n { schur[n * i + i] += damping * max(system.h[n * i + i], 1) }
        var inverses = [[Double]](repeating: [], count: system.points.count)
        var back = [[Double]](repeating: [], count: system.points.count)
        for i in system.points.indices where !fixedLandmarks.contains(i) {
            let block = system.points[i]
            var h = block.h
            for a in 0..<3 { h[4 * a] += damping * max(h[4 * a], 1) }
            guard let inverse = inverse3(h) else { return nil }
            inverses[i] = inverse
            var product = [Double](repeating: 0, count: 3 * n)
            for a in 0..<3 { for b in 0..<n { for k in 0..<3 { product[a * n + b] += inverse[3 * a + k] * block.cross[k * n + b] } } }
            back[i] = product
            let g = multiply3(inverse, block.g)
            for a in 0..<n {
                for k in 0..<3 { rhs[a] += block.cross[k * n + a] * g[k] }
                for b in 0...a {
                    var value = 0.0
                    for k in 0..<3 { value += block.cross[k * n + a] * product[k * n + b] }
                    schur[a * n + b] -= value
                    if a != b { schur[b * n + a] -= value }
                }
            }
        }
        guard let dc = cholesky(schur, rhs, size: n) else { return nil }
        var dl = [V3](repeating: .zero, count: system.points.count)
        for i in system.points.indices where !fixedLandmarks.contains(i) {
            let block = system.points[i]
            var value = -multiply3(inverses[i], block.g)
            for a in 0..<3 { for b in 0..<n { value[a] -= back[i][a * n + b] * dc[b] } }
            dl[i] = value
        }
        return (dc, dl)
    }

    private static func multiply3(_ a: [Double], _ p: V3) -> V3 {
        V3(a[0] * p.x + a[1] * p.y + a[2] * p.z,
           a[3] * p.x + a[4] * p.y + a[5] * p.z,
           a[6] * p.x + a[7] * p.y + a[8] * p.z)
    }

    private static func inverse3(_ a: [Double]) -> [Double]? {
        let cofactors = [a[4] * a[8] - a[5] * a[7], a[2] * a[7] - a[1] * a[8], a[1] * a[5] - a[2] * a[4],
                         a[5] * a[6] - a[3] * a[8], a[0] * a[8] - a[2] * a[6], a[2] * a[3] - a[0] * a[5],
                         a[3] * a[7] - a[4] * a[6], a[1] * a[6] - a[0] * a[7], a[0] * a[4] - a[1] * a[3]]
        let determinant = a[0] * cofactors[0] + a[1] * cofactors[3] + a[2] * cofactors[6]
        guard determinant.isFinite, determinant > 1e-20 else { return nil }
        return cofactors.map { $0 / determinant }
    }

    private static func cholesky(_ matrix: [Double], _ rhs: [Double], size n: Int) -> [Double]? {
        if n == 0 { return [] }
        var lower = [Double](repeating: 0, count: n * n), x = rhs
        for i in 0..<n {
            for j in 0...i {
                var value = matrix[i * n + j]
                for k in 0..<j { value -= lower[i * n + k] * lower[j * n + k] }
                if i == j {
                    guard value.isFinite, value > 1e-16 else { return nil }
                    lower[i * n + j] = sqrt(value)
                } else { lower[i * n + j] = value / lower[j * n + j] }
            }
            for k in 0..<i { x[i] -= lower[i * n + k] * x[k] }
            x[i] /= lower[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            for k in (i + 1)..<n { x[i] -= lower[k * n + i] * x[k] }
            x[i] /= lower[i * n + i]
        }
        return x.allSatisfy(\.isFinite) ? x : nil
    }
}
