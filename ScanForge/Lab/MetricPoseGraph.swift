import Foundation

/// Bounded metric pose graph. Poses map world points into an optical camera;
/// a link maps source-camera points into target-camera coordinates. No scene
/// landmarks, reference trajectory, or fitted scale enter this optimization.
enum MetricPoseGraph {
    typealias Pose = RGBDWindowOptimizer.Pose
    typealias V3 = SIMD3<Double>

    struct Link {
        let source: Int
        let target: Int
        let relative: Pose
        let rotationSigma: Double
        let translationSigma: Double
        /// Optional observed patch centroid, in the source camera. An anchored
        /// edge measures displacement at this point rather than at the camera.
        var anchor: V3? = nil
    }

    struct Configuration {
        var iterations = 20
        var cgIterations = 240
        var damping = 0.001
    }

    struct Result {
        let poses: [Pose]
        let initialCost: Double
        let cost: Double
        let acceptedSteps: Int
        let attemptedSteps: Int
    }

    private struct State {
        var rotation: [Double]
        var centre: V3
        init(_ pose: Pose) {
            rotation = pose.rotation
            centre = -apply(transpose(pose.rotation), pose.translation)
        }
        var pose: Pose { Pose(rotation: rotation, translation: -apply(rotation, centre)) }
        func updated(_ delta: [Double], offset: Int) -> State {
            var result = self
            result.rotation = multiply(exp(V3(delta[offset], delta[offset + 1], delta[offset + 2])), rotation)
            result.centre += V3(delta[offset + 3], delta[offset + 4], delta[offset + 5])
            return result
        }
    }

    private struct EdgeBlock {
        let source: Int // -1 denotes the fixed first pose; other values are parameter offsets.
        let target: Int
        var ss: [Double]
        var tt: [Double]
        var st: [Double]
    }

    private struct System {
        var edges: [EdgeBlock]
        var gradient: [Double]
        var diagonal: [Double] // 6 x 6 blocks, one per movable camera.
    }

    /// The first pose is fixed exactly. Every camera must connect to that gauge.
    /// Invalid, disconnected, or over-budget graphs return nil. A valid graph
    /// with no improving step returns the input and zero accepted steps.
    static func optimize(poses input: [Pose], links: [Link],
                         configuration config: Configuration = Configuration()) -> Result? {
        guard (2...160).contains(input.count), (1...500).contains(links.count),
              input.allSatisfy(\.valid), (1...20).contains(config.iterations),
              (1...480).contains(config.cgIterations), config.damping.isFinite, config.damping > 0 else { return nil }
        var adjacency = [[Int]](repeating: [], count: input.count)
        for link in links {
            guard link.source >= 0, link.source < link.target, link.target < input.count,
                  link.relative.valid, link.rotationSigma.isFinite, link.rotationSigma > 0,
                  link.translationSigma.isFinite, link.translationSigma > 0 else { return nil }
            if let anchor = link.anchor {
                guard anchor.x.isFinite, anchor.y.isFinite, anchor.z.isFinite else { return nil }
            }
            adjacency[link.source].append(link.target)
            adjacency[link.target].append(link.source)
        }
        var reached: Set<Int> = [0], queue = [0], head = 0
        while head < queue.count {
            let current = queue[head]; head += 1
            for next in adjacency[current] where reached.insert(next).inserted { queue.append(next) }
        }
        guard reached.count == input.count else { return nil }
        var states = input.map(State.init)
        guard let initialCost = cost(states, links) else { return nil }
        var currentCost = initialCost, damping = config.damping, accepted = 0, attempted = 0
        for _ in 0..<config.iterations {
            guard let system = build(states, links) else { return nil }
            if system.gradient.map({ abs($0) }).max()! < 1e-9 { break }
            var improved = false
            for _ in 0..<3 {
                attempted += 1
                guard let step = solve(system, damping: damping, iterations: config.cgIterations) else {
                    damping *= 10; continue
                }
                var proposal = states
                for i in 1..<states.count { proposal[i] = states[i].updated(step, offset: 6 * (i - 1)) }
                if proposal.allSatisfy({ $0.pose.valid }), let value = cost(proposal, links), value < currentCost {
                    let improvement = currentCost - value
                    states = proposal; currentCost = value; accepted += 1; improved = true
                    damping = max(1e-10, damping / 3)
                    if improvement < 1e-9 * max(1, currentCost) {
                        var poses = states.map(\.pose); poses[0] = input[0]
                        return Result(poses: poses, initialCost: initialCost, cost: currentCost,
                                      acceptedSteps: accepted, attemptedSteps: attempted)
                    }
                    break
                }
                damping *= 10
            }
            if !improved { break }
        }
        var poses = accepted > 0 ? states.map(\.pose) : input
        poses[0] = input[0]
        return Result(poses: poses, initialCost: initialCost, cost: currentCost,
                      acceptedSteps: accepted, attemptedSteps: attempted)
    }

    /// Apply the interpolated right correction raw^-1 * refined to an arbitrary
    /// map-to-camera pose captured at `time`. This also corrects older mesh frames
    /// and the latest camera after the final graph keyframe. Endpoints clamp.
    static func correctedPose(at time: Double, times: [Double], raw: [Pose], refined: [Pose], pose: Pose) -> Pose? {
        guard time.isFinite, !times.isEmpty, times.count <= 160, raw.count == times.count,
              refined.count == times.count, times.allSatisfy(\.isFinite), pose.valid,
              raw.allSatisfy(\.valid), refined.allSatisfy(\.valid) else { return nil }
        for i in 1..<times.count where times[i] <= times[i - 1] { return nil }
        let lower: Int, upper: Int, fraction: Double
        if time <= times[0] { lower = 0; upper = 0; fraction = 0 }
        else if time >= times[times.count - 1] { lower = times.count - 1; upper = lower; fraction = 0 }
        else {
            var lo = 0, hi = times.count - 1
            while hi - lo > 1 {
                let middle = (lo + hi) / 2
                if times[middle] <= time { lo = middle } else { hi = middle }
            }
            lower = lo; upper = hi; fraction = (time - times[lo]) / (times[hi] - times[lo])
        }
        let a = compose(inverse(raw[lower]), refined[lower])
        let correction: Pose
        if lower == upper { correction = a }
        else {
            let b = compose(inverse(raw[upper]), refined[upper])
            correction = Pose(rotation: matrix(slerp(quaternion(a.rotation), quaternion(b.rotation), fraction)),
                              translation: a.translation * (1 - fraction) + b.translation * fraction)
        }
        let result = compose(pose, correction)
        return result.valid ? result : nil
    }

    static func inverse(_ pose: Pose) -> Pose {
        let rotation = transpose(pose.rotation)
        return Pose(rotation: rotation, translation: -apply(rotation, pose.translation))
    }

    /// Matrix product left * right, for map-to-camera and relative transforms.
    static func compose(_ left: Pose, _ right: Pose) -> Pose {
        Pose(rotation: multiply(left.rotation, right.rotation), translation: left.transform(right.translation))
    }

    private static func residual(_ a: State, _ b: State, _ link: Link) -> [Double] {
        let error = multiply(transpose(link.relative.rotation), multiply(b.rotation, transpose(a.rotation)))
        let dr = logarithm(error) / link.rotationSigma
        let dt: V3
        if let anchor = link.anchor {
            let world = apply(transpose(a.rotation), anchor) + a.centre
            let prediction = apply(b.rotation, world - b.centre)
            dt = (prediction - link.relative.transform(anchor)) / link.translationSigma
        } else {
            let observedCentre = -apply(transpose(link.relative.rotation), link.relative.translation)
            dt = (apply(a.rotation, b.centre - a.centre) - observedCentre) / link.translationSigma
        }
        return [dr.x, dr.y, dr.z, dt.x, dt.y, dt.z]
    }

    // SciPy soft_l1 with f_scale=2: 4 * (sqrt(1 + (r/2)^2) - 1)
    // per scalar residual. The rationalized form avoids cancellation near zero.
    private static func cost(_ states: [State], _ links: [Link]) -> Double? {
        var sum = 0.0
        for link in links {
            for r in residual(states[link.source], states[link.target], link) {
                guard r.isFinite else { return nil }
                sum += abs(r) * (abs(r) / (hypot(1, r / 2) + 1))
            }
        }
        return sum.isFinite ? sum : nil
    }

    private static func build(_ states: [State], _ links: [Link]) -> System? {
        let count = (states.count - 1) * 6, epsilon = 1e-6
        var system = System(edges: [], gradient: .init(repeating: 0, count: count),
                            diagonal: .init(repeating: 0, count: (states.count - 1) * 36))
        system.edges.reserveCapacity(links.count)
        for link in links {
            let a = states[link.source], b = states[link.target], r = residual(a, b, link)
            guard r.allSatisfy(\.isFinite) else { return nil }
            let source = (link.source - 1) * 6, target = (link.target - 1) * 6
            var ja = [Double](repeating: 0, count: 36), jb = ja
            for column in 0..<6 {
                var delta = [Double](repeating: 0, count: 6); delta[column] = epsilon
                let bp = residual(a, b.updated(delta, offset: 0), link)
                delta[column] = -epsilon
                let bm = residual(a, b.updated(delta, offset: 0), link)
                for row in 0..<6 { jb[row * 6 + column] = (bp[row] - bm[row]) / (2 * epsilon) }
                if source >= 0 {
                    delta[column] = epsilon
                    let ap = residual(a.updated(delta, offset: 0), b, link)
                    delta[column] = -epsilon
                    let am = residual(a.updated(delta, offset: 0), b, link)
                    for row in 0..<6 { ja[row * 6 + column] = (ap[row] - am[row]) / (2 * epsilon) }
                }
            }
            var edge = EdgeBlock(source: source, target: target, ss: .init(repeating: 0, count: 36),
                                 tt: .init(repeating: 0, count: 36), st: .init(repeating: 0, count: 36))
            for row in 0..<6 {
                let weight = 1 / hypot(1, r[row] / 2)
                for u in 0..<6 {
                    let au = ja[row * 6 + u], bu = jb[row * 6 + u]
                    if source >= 0 { system.gradient[source + u] += weight * au * r[row] }
                    system.gradient[target + u] += weight * bu * r[row]
                    for v in 0..<6 {
                        let index = u * 6 + v
                        edge.ss[index] += weight * au * ja[row * 6 + v]
                        edge.tt[index] += weight * bu * jb[row * 6 + v]
                        edge.st[index] += weight * au * jb[row * 6 + v]
                    }
                }
            }
            for i in 0..<36 {
                if source >= 0 { system.diagonal[source * 6 + i] += edge.ss[i] }
                system.diagonal[target * 6 + i] += edge.tt[i]
            }
            system.edges.append(edge)
        }
        guard system.gradient.allSatisfy(\.isFinite), system.diagonal.allSatisfy(\.isFinite),
              system.edges.allSatisfy({ $0.st.allSatisfy(\.isFinite) }) else { return nil }
        return system
    }

    /// Sparse edge blocks, damped block-Jacobi preconditioning, bounded PCG.
    /// Storage is O(cameras + links), rather than a dense camera normal matrix.
    private static func solve(_ system: System, damping: Double, iterations: Int) -> [Double]? {
        let count = system.gradient.count
        var regularization = [Double](repeating: 0, count: count)
        var factors = system.diagonal
        for block in 0..<(count / 6) {
            let base = block * 36
            for axis in 0..<6 {
                let value = damping * max(1e-6, system.diagonal[base + axis * 6 + axis])
                regularization[block * 6 + axis] = value
                factors[base + axis * 6 + axis] += value
            }
            for row in 0..<6 {
                for column in 0...row {
                    var value = factors[base + row * 6 + column]
                    for k in 0..<column { value -= factors[base + row * 6 + k] * factors[base + column * 6 + k] }
                    if row == column {
                        guard value.isFinite, value > 0 else { return nil }
                        factors[base + row * 6 + column] = sqrt(value)
                    } else { factors[base + row * 6 + column] = value / factors[base + column * 6 + column] }
                }
            }
        }
        func precondition(_ rhs: [Double]) -> [Double] {
            var output = rhs
            for block in 0..<(count / 6) {
                let base = block * 36, offset = block * 6
                for row in 0..<6 {
                    for k in 0..<row { output[offset + row] -= factors[base + row * 6 + k] * output[offset + k] }
                    output[offset + row] /= factors[base + row * 6 + row]
                }
                for row in stride(from: 5, through: 0, by: -1) {
                    for k in (row + 1)..<6 { output[offset + row] -= factors[base + k * 6 + row] * output[offset + k] }
                    output[offset + row] /= factors[base + row * 6 + row]
                }
            }
            return output
        }
        func product(_ x: [Double]) -> [Double] {
            var output = zip(x, regularization).map(*)
            for edge in system.edges {
                for u in 0..<6 {
                    for v in 0..<6 {
                        output[edge.target + u] += edge.tt[u * 6 + v] * x[edge.target + v]
                        if edge.source >= 0 {
                            output[edge.source + u] += edge.ss[u * 6 + v] * x[edge.source + v]
                                + edge.st[u * 6 + v] * x[edge.target + v]
                            output[edge.target + u] += edge.st[v * 6 + u] * x[edge.source + v]
                        }
                    }
                }
            }
            return output
        }
        var x = [Double](repeating: 0, count: count), r = system.gradient.map(-)
        let norm2 = dot(r, r)
        guard norm2.isFinite else { return nil }
        if norm2 == 0 { return x }
        var z = precondition(r), p = z, rz = dot(r, z)
        for _ in 0..<iterations {
            let ap = product(p), denominator = dot(p, ap)
            guard denominator.isFinite, denominator > 0, rz.isFinite, rz > 0 else { return nil }
            let alpha = rz / denominator
            for i in 0..<count { x[i] += alpha * p[i]; r[i] -= alpha * ap[i] }
            if dot(r, r) <= max(1e-24, norm2 * 1e-12) { break }
            z = precondition(r)
            let next = dot(r, z), beta = next / rz
            for i in 0..<count { p[i] = z[i] + beta * p[i] }
            rz = next
        }
        return x.allSatisfy(\.isFinite) ? x : nil
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var result = 0.0
        for i in a.indices { result += a[i] * b[i] }
        return result
    }
    private static func apply(_ r: [Double], _ p: V3) -> V3 {
        V3(r[0] * p.x + r[1] * p.y + r[2] * p.z,
           r[3] * p.x + r[4] * p.y + r[5] * p.z,
           r[6] * p.x + r[7] * p.y + r[8] * p.z)
    }
    private static func transpose(_ r: [Double]) -> [Double] {
        [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]]
    }
    private static func multiply(_ a: [Double], _ b: [Double]) -> [Double] {
        var r = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j] } } }
        return r
    }
    private static func exp(_ v: V3) -> [Double] {
        let theta2 = v.x * v.x + v.y * v.y + v.z * v.z, theta = sqrt(theta2)
        let a = theta > 1e-5 ? sin(theta) / theta : 1 - theta2 / 6
        let b = theta > 1e-5 ? (1 - cos(theta)) / theta2 : 0.5 - theta2 / 24
        let x = v.x, y = v.y, z = v.z
        return [1 - b * (y*y + z*z), b*x*y - a*z, b*x*z + a*y,
                b*x*y + a*z, 1 - b * (x*x + z*z), b*y*z - a*x,
                b*x*z - a*y, b*y*z + a*x, 1 - b * (x*x + y*y)]
    }

    // Unit quaternion [x,y,z,w]. A largest-diagonal conversion stays conditioned
    // at pi, where dividing the skew matrix by sin(theta) is singular.
    private static func quaternion(_ r: [Double]) -> [Double] {
        var q: [Double]
        let trace = r[0] + r[4] + r[8]
        if trace > 0 {
            let s = 2 * sqrt(max(0, trace + 1))
            q = [(r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s, s / 4]
        } else if r[0] > r[4] && r[0] > r[8] {
            let s = 2 * sqrt(max(0, 1 + r[0] - r[4] - r[8]))
            q = [s / 4, (r[1] + r[3]) / s, (r[2] + r[6]) / s, (r[7] - r[5]) / s]
        } else if r[4] > r[8] {
            let s = 2 * sqrt(max(0, 1 + r[4] - r[0] - r[8]))
            q = [(r[1] + r[3]) / s, s / 4, (r[5] + r[7]) / s, (r[2] - r[6]) / s]
        } else {
            let s = 2 * sqrt(max(0, 1 + r[8] - r[0] - r[4]))
            q = [(r[2] + r[6]) / s, (r[5] + r[7]) / s, s / 4, (r[3] - r[1]) / s]
        }
        let norm = sqrt(dot(q, q))
        q = q.map { $0 / norm }
        return q[3] < 0 ? q.map(-) : q
    }
    private static func logarithm(_ r: [Double]) -> V3 {
        let q = quaternion(r), v = V3(q[0], q[1], q[2])
        let sine = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
        return sine < 1e-12 ? 2 * v : (2 * atan2(sine, q[3]) / sine) * v
    }
    private static func slerp(_ a: [Double], _ originalB: [Double], _ t: Double) -> [Double] {
        var b = originalB, cosine = dot(a, b)
        if cosine < 0 { b = b.map(-); cosine = -cosine }
        cosine = min(1, max(0, cosine))
        var q = [Double](repeating: 0, count: 4)
        if cosine > 0.9995 {
            for i in 0..<4 { q[i] = (1 - t) * a[i] + t * b[i] }
        } else {
            let angle = acos(cosine), denominator = sin(angle)
            for i in 0..<4 { q[i] = (sin((1 - t) * angle) * a[i] + sin(t * angle) * b[i]) / denominator }
        }
        let norm = sqrt(dot(q, q))
        return q.map { $0 / norm }
    }
    private static func matrix(_ q: [Double]) -> [Double] {
        let x = q[0], y = q[1], z = q[2], w = q[3]
        return [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    }
}
