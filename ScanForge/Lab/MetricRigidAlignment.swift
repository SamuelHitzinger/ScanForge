import Foundation

/// Robust metric initialization from paired RGB-D lifts. Later bundle adjustment
/// can refine the returned pose and the uncertain point/depth measurements.
enum MetricRigidAlignment {
    typealias Point = SIMD3<Double>

    /// Provisional interframe gates from the causal RGB-D replay, in metres.
    struct Configuration {
        var iterations = 96
        var inlierThresholdM = 0.006
        var minimumInliers = 8
        var minimumInlierFraction = 0.45
        var minimumTriangleDoubleAreaM2 = 1e-5
        var minimumSecondAxisRMSM = 0.004
        var maximumRotationDegrees = 30.0
        var maximumMedianDisplacementM = 0.07
        var maximumPointDistanceM = 5.0

        fileprivate var valid: Bool {
            (1...512).contains(iterations) && (3...500).contains(minimumInliers)
                && minimumInlierFraction.isFinite && (0...1).contains(minimumInlierFraction)
                && minimumInlierFraction > 0 && (0...180).contains(maximumRotationDegrees)
                && [inlierThresholdM, minimumTriangleDoubleAreaM2, minimumSecondAxisRMSM,
                    maximumMedianDisplacementM, maximumPointDistanceM].allSatisfy { $0.isFinite && $0 > 0 }
        }
    }

    struct Result {
        let pose: RGBDWindowOptimizer.Pose
        let inlierIndices: [Int]
        let medianResidualM: Double
    }

    private struct Consensus {
        var indices: [Int] = []
        var squaredError = 0.0

        func beats(_ other: Self) -> Bool {
            indices.count > other.indices.count
                || (indices.count == other.indices.count && squaredError < other.squaredError)
        }
    }

    /// Estimate the proper rigid transform `target ≈ pose.transform(source)`.
    static func fit(source: [Point], target: [Point], configuration config: Configuration = .init()) -> Result? {
        guard config.valid, source.count == target.count,
              (config.minimumInliers...500).contains(source.count) else { return nil }
        let limit = config.maximumPointDistanceM * config.maximumPointDistanceM
        let threshold = config.inlierThresholdM * config.inlierThresholdM
        let area = config.minimumTriangleDoubleAreaM2 * config.minimumTriangleDoubleAreaM2
        guard limit.isFinite, threshold.isFinite, area.isFinite,
              source.allSatisfy({ squaredNorm($0) <= limit }),
              target.allSatisfy({ squaredNorm($0) <= limit }) else { return nil }
        let required = max(config.minimumInliers, Int(ceil(config.minimumInlierFraction * Double(source.count))))

        var sampler = Triplets()
        var best = Consensus()
        for _ in 0..<config.iterations {
            let indices = sampler.next(count: source.count)
            guard triangleArea(source, indices) >= area, triangleArea(target, indices) >= area,
                  let pose = rigidPose(source, target, indices: indices) else { continue }
            let support = consensus(source, target, pose: pose, threshold: threshold)
            if support.beats(best) { best = support }
        }
        guard best.indices.count >= required else { return nil }

        var support = best.indices
        guard var pose = rigidPose(source, target, indices: support) else { return nil }
        for _ in 0..<2 {
            let refined = consensus(source, target, pose: pose, threshold: threshold)
            guard refined.indices.count >= required else { return nil }
            if refined.indices == support { break }
            support = refined.indices
            guard let next = rigidPose(source, target, indices: support) else { return nil }
            pose = next
        }

        let inliers = consensus(source, target, pose: pose, threshold: threshold).indices
        guard inliers.count >= required,
              secondAxisM(source, indices: inliers) >= config.minimumSecondAxisRMSM,
              secondAxisM(target, indices: inliers) >= config.minimumSecondAxisRMSM else { return nil }
        let r = pose.rotation
        let cosine = (r[0] + r[4] + r[8] - 1) / 2
        let degrees = acos(max(-1, min(1, cosine))) * (180 / Double.pi)
        let movement = median(inliers.map { sqrt(squaredNorm(pose.transform(source[$0]) - source[$0])) })
        guard degrees <= config.maximumRotationDegrees, movement <= config.maximumMedianDisplacementM else { return nil }
        let residual = median(inliers.map { sqrt(squaredNorm(pose.transform(source[$0]) - target[$0])) })
        return Result(pose: pose, inlierIndices: inliers, medianResidualM: residual)
    }

    private static func squaredNorm(_ p: Point) -> Double { p.x * p.x + p.y * p.y + p.z * p.z }

    private static func triangleArea(_ points: [Point], _ indices: [Int]) -> Double {
        let a = points[indices[1]] - points[indices[0]], b = points[indices[2]] - points[indices[0]]
        return squaredNorm(Point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x))
    }

    private static func median(_ list: [Double]) -> Double {
        let sorted = list.sorted(), middle = sorted.count / 2
        return sorted.count % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
    }

    private static func centre(_ points: [Point], _ indices: [Int]) -> Point {
        indices.reduce(Point.zero) { $0 + points[$1] } / Double(indices.count)
    }

    private static func consensus(_ source: [Point], _ target: [Point], pose: RGBDWindowOptimizer.Pose,
                                  threshold: Double) -> Consensus {
        var result = Consensus()
        for i in source.indices {
            let error = squaredNorm(pose.transform(source[i]) - target[i])
            if error <= threshold {
                result.indices.append(i)
                result.squaredError += error
            }
        }
        return result
    }

    private static func secondAxisM(_ points: [Point], indices: [Int]) -> Double {
        let mean = centre(points, indices)
        var covariance = Array(repeating: 0.0, count: 9)
        for i in indices {
            let x = points[i] - mean
            for row in 0..<3 {
                for col in 0..<3 { covariance[3 * row + col] += x[row] * x[col] }
            }
        }
        let values = eigenSystem(covariance, dimension: 3).values.sorted()
        return sqrt(max(0, values[1]) / Double(indices.count))
    }

    private static func rigidPose(_ source: [Point], _ target: [Point],
                                  indices: [Int]) -> RGBDWindowOptimizer.Pose? {
        let aMean = centre(source, indices), bMean = centre(target, indices)
        var scatter = Array(repeating: 0.0, count: 9)
        for i in indices {
            let a = source[i] - aMean, b = target[i] - bMean
            for row in 0..<3 {
                for col in 0..<3 { scatter[3 * row + col] += a[row] * b[col] }
            }
        }
        let xx = scatter[0], xy = scatter[1], xz = scatter[2]
        let yx = scatter[3], yy = scatter[4], yz = scatter[5]
        let zx = scatter[6], zy = scatter[7], zz = scatter[8]
        // Horn's symmetric quaternion objective. The largest algebraic eigenvalue
        // maximizes proper rotation agreement, including when the points are planar.
        let horn = [xx + yy + zz, yz - zy, zx - xz, xy - yx,
                    yz - zy, xx - yy - zz, xy + yx, zx + xz,
                    zx - xz, xy + yx, yy - xx - zz, yz + zy,
                    xy - yx, zx + xz, yz + zy, zz - xx - yy]
        let eigen = eigenSystem(horn, dimension: 4)
        guard let i = eigen.values.indices.max(by: { eigen.values[$0] < eigen.values[$1] }),
              eigen.values[i].isFinite, eigen.values[i] > 0 else { return nil }
        let w = eigen.vectors[i], x = eigen.vectors[4 + i], y = eigen.vectors[8 + i], z = eigen.vectors[12 + i]
        let rotation = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
        var pose = RGBDWindowOptimizer.Pose(rotation: rotation, translation: .zero)
        pose.translation = bMean - pose.rotate(aMean)
        return pose.valid ? pose : nil
    }

    /// Cyclic Jacobi for symmetric 3x3 or 4x4 matrices. Eigenvectors are columns.
    private static func eigenSystem(_ input: [Double], dimension n: Int) -> (values: [Double], vectors: [Double]) {
        var a = input, vectors = Array(repeating: 0.0, count: n * n)
        for i in 0..<n { vectors[i * n + i] = 1 }
        let tolerance = input.reduce(0) { max($0, abs($1)) } * 1e-14
        for _ in 0..<12 {
            var changed = false
            for p in 0..<(n - 1) {
                for q in (p + 1)..<n {
                    let pp = p * n + p, qq = q * n + q, pq = p * n + q
                    let off = a[pq]
                    guard abs(off) > tolerance else { continue }
                    changed = true
                    let tau = (a[qq] - a[pp]) / (2 * off)
                    let t = (tau < 0 ? -1.0 : 1.0) / (abs(tau) + hypot(1, tau))
                    let c = 1 / sqrt(1 + t * t), s = c * t
                    for k in 0..<n {
                        let kp = k * n + p, kq = k * n + q
                        if k != p && k != q {
                            let ap = a[kp], aq = a[kq]
                            a[kp] = c * ap - s * aq; a[p * n + k] = a[kp]
                            a[kq] = s * ap + c * aq; a[q * n + k] = a[kq]
                        }
                        let vp = vectors[kp], vq = vectors[kq]
                        vectors[kp] = c * vp - s * vq
                        vectors[kq] = s * vp + c * vq
                    }
                    a[pp] -= t * off
                    a[qq] += t * off
                    a[pq] = 0; a[q * n + p] = 0
                }
            }
            if !changed { break }
        }
        return ((0..<n).map { a[$0 * n + $0] }, vectors)
    }

    private struct Triplets {
        private var state: UInt64 = 0x7269_6769_642d_3344

        mutating func next(count: Int) -> [Int] {
            let first = index(below: count)
            var second = index(below: count - 1)
            if second >= first { second += 1 }
            var third = index(below: count - 2)
            if third >= min(first, second) { third += 1 }
            if third >= max(first, second) { third += 1 }
            return [first, second, third]
        }

        private mutating func index(below count: Int) -> Int {
            state &+= 0x9e37_79b9_7f4a_7c15
            var x = state
            x = (x ^ (x >> 30)) &* 0xbf58_476d_1ce4_e5b9
            x = (x ^ (x >> 27)) &* 0x94d0_49bb_1331_11eb
            return Int((x ^ (x >> 31)) % UInt64(count))
        }
    }
}
