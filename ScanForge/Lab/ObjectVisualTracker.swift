import Foundation

/// Causal, fixed-lag object tracking. The first supported frame defines one
/// object coordinate frame, which is retained through every later solve.
final class ObjectVisualTracker {
    typealias Image = VisualFeatureTracking.Image
    typealias Pixel = VisualFeatureTracking.Point
    typealias Point = RGBDWindowOptimizer.V3
    typealias Pose = RGBDWindowOptimizer.Pose
    typealias Camera = RGBDWindowOptimizer.Camera
    private typealias Geometry = ObjectPlaneTracking

    struct Configuration {
        var depthSigmaM = 0.007
        var maturityAngleDegrees = 7.0
        var keyframePeriodS = 0.55
        var maximumPatchAgeS = 1.05
    }
    private let configuration: Configuration
    init(configuration: Configuration = Configuration()) {
        precondition(configuration.depthSigmaM > 0 && configuration.depthSigmaM <= 0.1)
        precondition((1...60).contains(configuration.maturityAngleDegrees))
        precondition((0.2...2).contains(configuration.keyframePeriodS))
        precondition((0.2...8).contains(configuration.maximumPatchAgeS))
        self.configuration = configuration
    }

    struct Frame {
        let time: Double
        let image: Image
        let depthAt: (Pixel) -> Double?
        let mask: [Bool]
        let camera: Camera
    }

    struct Result {
        let time: Double
        let objectToCamera: Pose
        let featureInliers: Int
        let featureCandidates: Int
        let medianPixelResidual: Double
        let depthObservations: Int
        let directPatchInliers: Int
        let initialized: Bool
        var refinedPoses: [Double: Pose] = [:]
    }

    private struct Measurement {
        let id: Int
        let pixel: Pixel
        let depth: Double?
        let depthSigma: Double
    }

    private struct Seed {
        let pixel: Pixel
        let point: Point
    }

    private final class Keyframe {
        let measurement: Frame
        let features: [Measurement]
        let seeds: [Seed]
        let pyramid: VisualFeatureTracking.Pyramid
        lazy var gradients = Geometry.ImageGradients(measurement.image)
        var pose: Pose

        init(_ measurement: Frame, features: [Measurement], seeds: [Seed],
             pyramid: VisualFeatureTracking.Pyramid, pose: Pose) {
            self.measurement = measurement
            self.features = features
            self.seeds = seeds
            self.pyramid = pyramid
            self.pose = pose
        }
    }

    private var lastTime = -Double.infinity
    private(set) var continuityLost = false
    private var previous: Keyframe?
    private var keys: [Keyframe] = []
    private var points: [Int: Point] = [:]
    private var mature: Set<Int> = []
    private var nextID = 0
    private let maxFeatures = 125
    private let maxKeys = 7
    private(set) var events: [String: Int] = [:]

    func process(_ frame: Frame) -> Result? {
        guard !continuityLost, frame.time.isFinite, frame.time > lastTime, frame.camera.valid,
              (32...640).contains(frame.image.width), (32...640).contains(frame.image.height),
              frame.mask.count == frame.image.pixels.count else { return nil }
        lastTime = frame.time
        if let previous, frame.time - previous.measurement.time > 0.4 + 1e-9 {
            // There is no verified relocalizer. A gap cannot create a second
            // apparently connected component in the existing object map.
            continuityLost = true
            return nil
        }
        let pyramid = VisualFeatureTracking.Pyramid(frame.image, maximumLevels: 4)
        let mask = frame.mask.map { $0 ? UInt8(1) : UInt8(0) }
        let border = Self.maskDistanceSquared(frame.mask, width: frame.image.width, height: frame.image.height)

        if previous == nil {
            let seeds = detect(frame, border: border)
            guard seeds.count >= 20, Self.hasPoseSpread(seeds.map(\.point)) else { return nil }
            let features = seed(frame, seeds: seeds, features: [], pose: .identity, border: border)
            accept(Keyframe(frame, features: features, seeds: seeds, pyramid: pyramid, pose: .identity))
            return Result(time: frame.time, objectToCamera: .identity, featureInliers: features.count,
                          featureCandidates: features.count, medianPixelResidual: 0,
                          depthObservations: features.count, directPatchInliers: 0, initialized: true)
        }
        guard let previous else { return nil }
        let tracked = VisualFeatureTracking.track(previous.features.map(\.pixel), from: previous.pyramid,
                                                  to: pyramid, mask: mask)
        guard tracked.count >= 12 else { return nil }
        let ids = tracked.map { previous.features[$0.index].id }
        let mapPoints = ids.compactMap { points[$0] }
        guard mapPoints.count == tracked.count else { return nil }
        var pixels = tracked.map(\.point)
        var depths = pixels.map { Self.lift($0, in: frame)?.z }
        var proposal = previous.pose
        if let visual = visualProposal(previous: previous, frame: frame, tracks: tracked, points: mapPoints) {
            proposal = visual
        } else if let metric = metricProposal(previous: previous, frame: frame, pyramid: pyramid, mask: mask) {
            proposal = metric
        }
        let corrected = refinePatches(frame: frame, proposal: proposal, ids: ids, mapPoints: mapPoints,
                                      pixels: &pixels, depths: &depths)
        let current = ids.indices.map { i in
            Measurement(id: ids[i], pixel: pixels[i], depth: depths[i],
                        depthSigma: depthSigma(at: pixels[i], in: frame, border: border))
        }
        guard let fitted = solveWindow(frame: frame, measurements: current, proposal: proposal),
              let pose = fitted.fit.poses.last else { return nil }
        let adjusted = Dictionary(uniqueKeysWithValues: zip(fitted.ids, fitted.fit.landmarks))
        var retained: [Measurement] = []
        var residuals: [Double] = []
        var patchCount = 0
        var nearDepthCount = 0
        for i in current.indices {
            let observed = current[i]
            let point = adjusted[observed.id] ?? mapPoints[i]
            let cameraPoint = pose.transform(point)
            guard cameraPoint.z > 0.10, let predicted = Geometry.project(cameraPoint, camera: frame.camera) else {
                continue
            }
            let error = Self.pixelDistance(predicted, observed.pixel)
            guard error <= 3.5 else { continue }
            retained.append(observed)
            residuals.append(error)
            if corrected.contains(i) { patchCount += 1 }
            if observed.depth != nil { nearDepthCount += 1 }
        }
        guard retained.count >= 12, retained.count * 2 >= current.count,
              Self.hasPoseSpread(retained.compactMap { adjusted[$0.id] ?? points[$0.id] }) else { return nil }

        // A failed fit cannot mutate any live map or earlier accepted pose.
        for (key, refinedPose) in zip(fitted.priors, fitted.fit.poses) { key.pose = refinedPose }
        for (id, point) in adjusted { points[id] = point }
        let seeds = detect(frame, border: border)
        let features = seed(frame, seeds: seeds, features: retained, pose: pose, border: border)
        accept(Keyframe(frame, features: features, seeds: seeds, pyramid: pyramid, pose: pose))
        residuals.sort()
        return Result(time: frame.time, objectToCamera: pose, featureInliers: retained.count,
                      featureCandidates: current.count, medianPixelResidual: residuals[residuals.count / 2],
                      depthObservations: nearDepthCount, directPatchInliers: patchCount, initialized: false,
                      refinedPoses: Dictionary(uniqueKeysWithValues: fitted.priors.map { ($0.measurement.time, $0.pose) }))
    }

    private func detect(_ frame: Frame, border: [Int]) -> [Seed] {
        let width = frame.image.width
        // 5x5 erosion of the exact foreground mask. Euclidean distance alone
        // cannot represent the corner of that square.
        let interior = frame.mask.indices.map { i -> UInt8 in
            if border[i] > 8 { return 1 }
            guard border[i] > 4 else { return 0 }
            let x = i % width, y = i / width
            for yy in max(0, y - 2)...min(frame.image.height - 1, y + 2) {
                for xx in max(0, x - 2)...min(width - 1, x + 2) where !frame.mask[yy * width + xx] { return 0 }
            }
            return 1
        }
        let proposed = VisualFeatureTracking.detect(frame.image, mask: interior, maximum: 350, spacing: 4,
                                                     quality: 0.002)
        return proposed.compactMap { feature in
            Self.lift(feature.point, in: frame).map { Seed(pixel: feature.point, point: $0) }
        }
    }

    private func seed(_ frame: Frame, seeds: [Seed], features: [Measurement], pose: Pose,
                      border: [Int]) -> [Measurement] {
        let toObject = Geometry.inverse(pose)
        var result = features
        for seed in seeds {
            if result.count == maxFeatures { break }
            guard features.allSatisfy({ Self.pixelDistance($0.pixel, seed.pixel) > 5 }) else { continue }
            let id = nextID
            nextID += 1
            points[id] = toObject.transform(seed.point)
            result.append(Measurement(id: id, pixel: seed.pixel, depth: seed.point.z,
                                      depthSigma: depthSigma(at: seed.pixel, in: frame, border: border)))
        }
        return result
    }

    private func visualProposal(previous: Keyframe, frame: Frame, tracks: [VisualFeatureTracking.Track],
                                points: [Point]) -> Pose? {
        // Refine PnP at the preceding connected pose with fixed metric points.
        // There is no unseeded EPnP implementation in the portable frontend.
        guard Self.hasPoseSpread(points) else { return nil }
        var observations: [RGBDWindowOptimizer.Observation] = []
        for (i, track) in tracks.enumerated() {
            observations.append(.init(camera: 0, landmark: i, pixel: previous.features[track.index].pixel, depth: nil))
            observations.append(.init(camera: 1, landmark: i, pixel: track.point, depth: nil))
        }
        let cameras = [previous.measurement.camera, frame.camera]
        var config = RGBDWindowOptimizer.Configuration()
        config.iterations = 6
        guard let fit = RGBDWindowOptimizer.optimize(poses: [previous.pose, previous.pose], landmarks: points,
                  observations: observations, cameras: cameras, fixedLandmarks: Set(points.indices),
                  configuration: config), let proposal = fit.poses.last else { return nil }
        let rotation = Self.rotationDegrees(Geometry.compose(proposal, Geometry.inverse(previous.pose)))
        guard rotation <= 20 else { return nil }
        let inliers = points.indices.filter { i in
            let p = proposal.transform(points[i])
            guard p.z > 0.10, let uv = Geometry.project(p, camera: frame.camera) else { return false }
            return Self.pixelDistance(uv, tracks[i].point) <= 2.5
        }
        guard inliers.count >= 12, Double(inliers.count) >= 0.35 * Double(points.count),
              Self.hasPoseSpread(inliers.map { points[$0] }) else { return nil }
        return proposal
    }

    private func metricProposal(previous: Keyframe, frame: Frame, pyramid: VisualFeatureTracking.Pyramid,
                                mask: [UInt8]) -> Pose? {
        let tracks = VisualFeatureTracking.track(previous.seeds.map(\.pixel), from: previous.pyramid,
                                                  to: pyramid, mask: mask)
        var source: [Point] = [], target: [Point] = []
        for track in tracks {
            guard let point = Self.lift(track.point, in: frame) else { continue }
            source.append(previous.seeds[track.index].point)
            target.append(point)
        }
        guard let fit = MetricRigidAlignment.fit(source: source, target: target) else { return nil }
        return Geometry.compose(fit.pose, previous.pose)
    }

    private func refinePatches(frame: Frame, proposal: Pose, ids: [Int], mapPoints: [Point],
                               pixels: inout [Pixel], depths: inout [Double?]) -> Set<Int> {
        let indices = Dictionary(uniqueKeysWithValues: ids.indices.map { (ids[$0], $0) })
        var replaced: Set<Int> = []
        var gradients: Geometry.ImageGradients?
        for key in keys {
            let age = frame.time - key.measurement.time
            guard (0.14...configuration.maximumPatchAgeS).contains(age) else { continue }
            let eligible = key.features.compactMap { old -> (Int, Measurement)? in
                guard let i = indices[old.id], !replaced.contains(i) else { return nil }
                let p = proposal.transform(mapPoints[i])
                guard p.z > 0.10, let px = Geometry.project(p, camera: frame.camera),
                      frame.image.contains(px, margin: 0) else { return nil }
                return (i, old)
            }
            guard eligible.count >= 5 else { continue }
            if gradients == nil { gradients = .init(frame.image) }
            guard let gradients else { continue }
            let motion = Geometry.compose(proposal, Geometry.inverse(key.pose))
            let reverse = Geometry.inverse(motion)
            for (i, old) in eligible {
                guard let plane = Self.localPlane(at: old.pixel, in: key.measurement, bounded: true),
                      let match = Geometry.align(plane, source: key.measurement.image, target: gradients,
                          sourceCamera: key.measurement.camera, targetCamera: frame.camera, sourceToTarget: motion),
                      Self.pixelDistance(match, pixels[i]) <= 5,
                      let point = Self.lift(match, in: frame),
                      abs(point.z - motion.transform(plane.point).z) <= 0.015 else { continue }
                let reversePlane = Geometry.Plane(pixel: match, point: point, normal: motion.rotate(plane.normal))
                guard let reverseMatch = Geometry.align(reversePlane, source: frame.image, target: key.gradients,
                    sourceCamera: frame.camera, targetCamera: key.measurement.camera, sourceToTarget: reverse),
                    Self.pixelDistance(reverseMatch, plane.pixel) <= 1.25 else { continue }
                pixels[i] = match
                depths[i] = point.z
                replaced.insert(i)
            }
        }
        return replaced
    }

    private func solveWindow(frame: Frame, measurements: [Measurement], proposal: Pose)
        -> (priors: [Keyframe], ids: [Int], fit: RGBDWindowOptimizer.Result)? {
        var candidates = keys
        if let previous, keys.last !== previous { candidates.append(previous) }
        var shared = Set(measurements.map(\.id)), priors: [Keyframe] = []
        for key in candidates.reversed() {
            let ids = Set(key.features.map(\.id))
            guard shared.intersection(ids).count >= 8 else { continue }
            priors.append(key)
            shared.formUnion(ids)
            if priors.count == maxKeys { break }
        }
        priors.reverse()
        var counts: [Int: Int] = [:]
        for sample in priors.map(\.features) + [measurements] {
            for m in sample { counts[m.id, default: 0] += 1 }
        }
        let all = (priors.map(\.features) + [measurements]).map { feats in
            feats.filter { counts[$0.id, default: 0] >= 2 || mature.contains($0.id) }
        }
        guard let latest = all.last, latest.count >= 8 else { return nil }
        let selected = priors.indices.filter { all[$0].count >= 8 }
        guard !selected.isEmpty else { return nil }
        let features = selected.map { all[$0] } + [latest]
        let ids = Set(features.flatMap { $0.map(\.id) }).sorted()
        guard ids.count <= 500 else { return nil }
        let compact = Dictionary(uniqueKeysWithValues: zip(ids, ids.indices))
        let landmarks = ids.compactMap { points[$0] }
        guard landmarks.count == ids.count else { return nil }
        priors = selected.map { priors[$0] }
        let poses = priors.map(\.pose) + [proposal]
        let cameras = priors.map { $0.measurement.camera } + [frame.camera]
        let observations = features.enumerated().flatMap { camera, entries in
            entries.compactMap { entry -> RGBDWindowOptimizer.Observation? in
                guard let index = compact[entry.id] else { return nil }
                return .init(camera: camera, landmark: index, pixel: entry.pixel, depth: entry.depth,
                             depthSigma: entry.depthSigma)
            }
        }
        let fixed = Set(ids.indices.filter { mature.contains(ids[$0]) })
        guard let fit = RGBDWindowOptimizer.optimize(poses: poses, landmarks: landmarks, observations: observations,
                                                     cameras: cameras, fixedLandmarks: fixed) else { return nil }
        return (priors, ids, fit)
    }

    private func accept(_ frame: Keyframe) {
        if let last = keys.last {
            let dt = frame.measurement.time - last.measurement.time
            let turn = Self.rotationDegrees(Geometry.compose(frame.pose, Geometry.inverse(last.pose)))
            let period = configuration.keyframePeriodS
            if dt >= period || (dt >= period * 0.53 && turn >= 12) {
                if keys.count == maxKeys {
                    freeze(oldest: keys[0], latest: frame)
                    keys.removeFirst()
                }
                keys.append(frame)
            }
        } else {
            keys.append(frame)
        }
        previous = frame
        let activeIDs = Set((keys + [frame]).flatMap { $0.features.map(\.id) })
        points = points.filter { activeIDs.contains($0.key) }
        mature.formIntersection(activeIDs)
    }

    private func freeze(oldest: Keyframe, latest: Keyframe) {
        events["freeze_calls", default: 0] += 1
        let now = Dictionary(uniqueKeysWithValues: latest.features.map { ($0.id, $0) })
        var history = keys
        if let previous, keys.last !== previous { history.append(previous) }
        var counts: [Int: Int] = [:]
        for key in history {
            for seen in key.features { counts[seen.id, default: 0] += 1 }
        }
        let a = Geometry.inverse(oldest.pose).translation, b = Geometry.inverse(latest.pose).translation
        for first in oldest.features {
            let id = first.id
            guard !mature.contains(id), counts[id, default: 0] >= 5, let last = now[id], let point = points[id] else {
                continue
            }
            events["maturity_history_supported", default: 0] += 1
            let u = a - point, v = b - point
            guard Geometry.dot(u, v) < cos(configuration.maturityAngleDegrees * Double.pi / 180) * Geometry.length(u) * Geometry.length(v),
                  Self.verifies(point, key: oldest, observation: first),
                  Self.verifies(point, key: latest, observation: last) else { continue }
            mature.insert(id)
            events["landmarks_frozen", default: 0] += 1
        }
    }

    private static func verifies(_ point: Point, key: Keyframe, observation: Measurement) -> Bool {
        let current = key.pose.transform(point)
        guard let measured = observation.depth, abs(current.z - measured) <= 0.008,
              let projected = Geometry.project(current, camera: key.measurement.camera) else { return false }
        return pixelDistance(projected, observation.pixel) <= 1.3
    }

    private static func lift(_ pixel: Pixel, in frame: Frame) -> Point? {
        guard frame.image.contains(pixel, margin: 0) else { return nil }
        let i = Int(pixel.y.rounded()) * frame.image.width + Int(pixel.x.rounded())
        guard frame.mask[i], let z = frame.depthAt(pixel), z > 0.1, z < 0.6 else { return nil }
        return z * Geometry.ray(pixel, camera: frame.camera)
    }

    private static func localPlane(at pixel: Pixel, in frame: Frame, bounded: Bool) -> Geometry.Plane? {
        guard let p = lift(pixel, in: frame), let left = lift(pixel - Pixel(5, 0), in: frame),
              let right = lift(pixel + Pixel(5, 0), in: frame), let up = lift(pixel - Pixel(0, 5), in: frame),
              let down = lift(pixel + Pixel(0, 5), in: frame) else { return nil }
        let n = Geometry.cross(right - left, down - up)
        let span = Geometry.length(n)
        guard span > (bounded ? 1e-7 : 1e-12) else { return nil }
        if bounded {
            let minimum = min(left.z, right.z, up.z, down.z), maximum = max(left.z, right.z, up.z, down.z)
            guard abs(n.z) > 0.2 * span, maximum - minimum <= 0.020 else { return nil }
        }
        return Geometry.Plane(pixel: pixel, point: p, normal: n / span)
    }

    private func depthSigma(at pixel: Pixel, in frame: Frame, border: [Int]) -> Double {
        let index = Int(pixel.y.rounded()) * frame.image.width + Int(pixel.x.rounded())
        let b = sqrt(Double(border[index])) * (640 / Double(frame.image.width))
        let cosine = Self.localPlane(at: pixel, in: frame, bounded: false).map { plane in
            abs(Geometry.dot(plane.normal, plane.point)) / Geometry.length(plane.point)
        } ?? 0.25
        let c = max(0.25, min(1, cosine))
        return configuration.depthSigmaM * min(4, (0.65 + 0.83 * (1 - c) / c) * (1 + 1.35 * exp(-b / 9)))
    }

    private static func pixelDistance(_ a: Pixel, _ b: Pixel) -> Double { hypot(a.x - b.x, a.y - b.y) }

    private static func rotationDegrees(_ pose: Pose) -> Double {
        let r = pose.rotation
        return acos(max(-1, min(1, (r[0] + r[4] + r[8] - 1) * 0.5))) * 180 / Double.pi
    }

    private static func hasPoseSpread(_ points: [Point]) -> Bool {
        guard points.count >= 3 else { return false }
        let centre = points.reduce(.zero, +) / Double(points.count)
        let centered = points.map { $0 - centre }
        // Power iteration on the covariance and on its orthogonal complement.
        // The second spread rejects collinear support without excluding planes.
        func apply(_ v: Point) -> Point {
            centered.reduce(.zero) { $0 + Geometry.dot(v, $1) * $1 } / Double(points.count)
        }
        guard let initial = centered.max(by: { Geometry.dot($0, $0) < Geometry.dot($1, $1) }) else { return false }
        var main = initial
        for _ in 0..<8 {
            main = apply(main)
            let norm = Geometry.length(main)
            guard norm > 1e-12 else { return false }
            main /= norm
        }
        func orthogonal(_ v: Point) -> Point { v - Geometry.dot(v, main) * main }
        let spread = centered.map(orthogonal)
        guard let initialSecond = spread.max(by: { Geometry.dot($0, $0) < Geometry.dot($1, $1) }) else { return false }
        var second = initialSecond
        for _ in 0..<8 {
            second = orthogonal(apply(second))
            let norm = Geometry.length(second)
            guard norm > 1e-12 else { return false }
            second /= norm
        }
        return Geometry.dot(second, apply(second)) >= 0.004 * 0.004
    }

    /// Exact squared Euclidean distance to a background pixel, using the
    /// lower envelope of row parabolas after a linear vertical pass.
    private static func maskDistanceSquared(_ mask: [Bool], width: Int, height: Int) -> [Int] {
        let missing = 2 * max(width, height)
        var distances = [Int](repeating: 0, count: mask.count)
        for x in 0..<width {
            var last = -missing
            for y in 0..<height {
                let i = y * width + x
                if !mask[i] { last = y }
                distances[i] = y - last
            }
            last = height + missing
            for y in stride(from: height - 1, through: 0, by: -1) {
                let i = y * width + x
                if !mask[i] { last = y }
                let distance = min(distances[i], last - y)
                distances[i] = distance * distance
            }
        }
        var sources = [Int](repeating: 0, count: width)
        var split = [Double](repeating: 0, count: width)
        var row = [Int](repeating: 0, count: width)
        for y in 0..<height {
            let base = y * width
            var end = 0
            sources[0] = 0
            split[0] = -.infinity
            for x in 0..<width { row[x] = distances[base + x] }
            for x in 1..<width {
                var current = sources[end]
                var crossing = Double(row[x] + x*x - row[current] - current*current) / Double(2 * (x - current))
                while crossing <= split[end] {
                    end -= 1
                    current = sources[end]
                    crossing = Double(row[x] + x*x - row[current] - current*current) / Double(2 * (x - current))
                }
                end += 1
                sources[end] = x
                split[end] = crossing
            }
            var segment = 0
            for x in 0..<width {
                while segment < end && split[segment + 1] < Double(x) { segment += 1 }
                let nearest = sources[segment]
                distances[base + x] = row[nearest] + (x - nearest) * (x - nearest)
            }
        }
        return distances
    }
}
