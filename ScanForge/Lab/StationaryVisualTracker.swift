import Foundation

/// Causal pose tracking for a static scene. Fixed gyro rotation leaves a robust
/// three-variable translation fit. Only depth-backed past landmarks enter the map.
struct StationaryVisualTracker {
    typealias Point = VisualFeatureTracking.Point
    typealias Image = VisualFeatureTracking.Image
    typealias Camera = RGBDWindowOptimizer.Camera
    typealias Pose = RGBDWindowOptimizer.Pose
    typealias V3 = SIMD3<Double>

    static let maxPoseDepthM = 4.6

    enum Mode: String { case rgbd, mappedRGB = "mapped_rgb" }

    struct Result {
        let pose: Pose // map -> native OpenCV camera
        let mode: Mode
        let geometryAvailable: Bool
        let inliers: Int
        let reprojectionPX: Double?
        let depthResidualM: Double?
        let revisitedTime: Double?
    }

    private struct Track {
        let pixel: Point
        let world: V3
    }

    private struct View {
        let time: Double
        let pyramid: VisualFeatureTracking.Pyramid
        let tracks: [Track]
        let camera: Camera
        let rotation: [Double]
    }

    private struct Described {
        let point: Point
        let descriptor: VisualFeatureTracking.Descriptor
    }

    private struct Keyframe {
        let time: Double
        let pose: Pose
        let descriptors: [VisualFeatureTracking.Descriptor]
        let landmarks: [V3]
    }

    private struct Observation {
        let track: Track
        let rotated: V3
        let ray: Point
        let depth: Double?
    }

    private struct Fit {
        let pose: Pose
        let tracks: [Track]
        let reprojection: Double
        let rangeCount: Int
        let rangeResidual: Double?
    }

    private struct Normal {
        var xx = 0.0, xy = 0.0, yy = 0.0, xz = 0.0, yz = 0.0, zz = 0.0
        var g = V3.zero

        mutating func add(_ a: V3, _ b: Double, weight w: Double = 1) {
            xx += w*a.x*a.x; xy += w*a.x*a.y; yy += w*a.y*a.y
            xz += w*a.x*a.z; yz += w*a.y*a.z; zz += w*a.z*a.z
            g += a * (w*b)
        }

        func solve() -> V3? {
            let floor = max(xx, yy, zz)*1e-10
            guard xx > floor else { return nil }
            let l00 = sqrt(xx), l10 = xy/l00, l20 = xz/l00
            let d11 = yy-l10*l10
            guard d11 > floor else { return nil }
            let l11 = sqrt(d11), l21 = (yz-l20*l10)/l11
            let d22 = zz-l20*l20-l21*l21
            guard d22 > floor else { return nil }
            let l22 = sqrt(d22), y0 = g.x/l00
            let y1 = (g.y-l10*y0)/l11, y2 = (g.z-l20*y0-l21*y1)/l22
            let z = y2/l22, y = (y1-l21*z)/l11, x = (y0-l10*y-l20*z)/l00
            return x.isFinite && y.isFinite && z.isFinite ? V3(x, y, z) : nil
        }

        var eigenRatio: Float {
            SurfaceCoveragePolicy.eigenRatio(xx: xx, xy: xy, yy: yy, xz: xz, yz: yz, zz: zz) ?? 0
        }
    }

    private var anchorRotation: [Double]?
    private var last: (view: View, pose: Pose)?
    private var previousCentre: (time: Double, point: V3)?
    private var pending: View?
    private var keyframes: [Keyframe] = []
    private var lastTime: Double?
    private let revisitsEnabled: Bool

    init(revisitsEnabled: Bool = true) { self.revisitsEnabled = revisitsEnabled }

    /// `depthAt` returns the axial metres on the rectified RGB ray. The caller must
    /// use a timestamp-paired, same-optical-frame depth sample and reject depth edges.
    /// Mapped-RGB poses can persist without current depth. They cannot create coverage.
    mutating func process(time: Double, image: Image, camera: Camera, opticalToMotion: [Double],
                          hasCoverageDepth: Bool, depthAt: (Point) -> Double?) -> Result? {
        guard time.isFinite, lastTime.map({ time > $0 }) ?? true, camera.valid,
              image.width <= 640, image.height <= 480, abs(camera.skew) < 1e-9,
              Pose(rotation: opticalToMotion, translation: .zero).valid else { return nil }
        lastTime = time
        let pyramid = VisualFeatureTracking.Pyramid(image)
        guard let last, let anchorRotation else {
            let tracks = Self.replenish([], image: image, camera: camera, at: .identity, depthAt: depthAt)
            guard tracks.count >= 16, Self.support(tracks, image: image) >= 4 else { return nil }
            self.anchorRotation = opticalToMotion
            self.last = (View(time: time, pyramid: pyramid, tracks: tracks, camera: camera, rotation: Pose.identity.rotation), .identity)
            addKeyframe(time: time, image: image, tracks: tracks, pose: .identity)
            return Result(pose: .identity, mode: .rgbd, geometryAvailable: hasCoverageDepth, inliers: tracks.count,
                          reprojectionPX: nil, depthResidualM: nil, revisitedTime: nil)
        }

        let rotation = Self.multiply(Self.transpose(opticalToMotion), anchorRotation)
        let rotationOnly = Pose(rotation: rotation, translation: .zero)
        let centre = Self.centre(last.pose)
        let delta = time-last.view.time
        var predictedCentre = centre
        if let previousCentre, delta <= 0.35 {
            let interval = max(0.01, last.view.time-previousCentre.time)
            let step = (centre-previousCentre.point)*(delta/interval)
            predictedCentre += step * min(1, 0.065/max(1e-6, Self.length(step)))
        }
        let predicted = Pose(rotation: rotation, translation: -rotationOnly.rotate(predictedCentre))

        var fitted: Fit?, carry: [Track] = []
        let sources = [pending, last.view].compactMap { $0 }
        for source in sources where time-source.time <= 0.75 && source.tracks.count >= 16 {
            let guesses = source.tracks.map { Self.project(predicted.transform($0.world), camera) ?? $0.pixel }
            let links = VisualFeatureTracking.track(source.tracks.map(\.pixel), from: source.pyramid, to: pyramid,
                                                     guesses: guesses, maximumError: 1.25)
            let tracked = links.map { Track(pixel: $0.point, world: source.tracks[$0.index].world) }
            fitted = Self.fit(tracked, pose: predicted, image: image, camera: camera, closing: false, depthAt: depthAt)
            if fitted != nil { break }
            if tracked.count > carry.count { carry = tracked }
            // A longer interval can defeat a translation-only patch even when gyro
            // describes the correct view rotation. Reproject the old luminance onto
            // the new orientation and verify the same metric anchors again.
            if let warped = Self.rotationWarp(source, into: image, camera: camera, rotation: rotation) {
                let retracked = VisualFeatureTracking.track(warped.pixels, from: warped.image, to: pyramid,
                    guesses: guesses, maximumError: 1.25).map { Track(pixel: $0.point, world: source.tracks[$0.index].world) }
                fitted = Self.fit(retracked, pose: predicted, image: image, camera: camera, closing: false, depthAt: depthAt)
                if fitted != nil { break }
                if retracked.count > carry.count { carry = retracked }
            }
        }

        var revisited: Double?
        if revisitsEnabled, hasCoverageDepth, keyframes.last.map({ fitted == nil || time-$0.time > 0.5 }) == true,
           let matched = revisit(time: time, image: image, camera: camera, predicted: predicted,
                                 lost: fitted == nil, depthAt: depthAt) {
            fitted = matched.fit
            revisited = matched.time
        }
        guard let fitted, revisited != nil || Self.length(Self.centre(fitted.pose)-centre) <= max(0.08, delta*0.5) else {
            pending = carry.count >= 16 ? View(time: time, pyramid: pyramid, tracks: carry, camera: camera, rotation: rotation) : nil
            return nil
        }

        let tracks = Self.replenish(fitted.tracks, image: image, camera: camera, at: fitted.pose, depthAt: depthAt)
        previousCentre = (last.view.time, centre)
        self.last = (View(time: time, pyramid: pyramid, tracks: tracks, camera: camera, rotation: rotation), fitted.pose)
        pending = nil
        addKeyframe(time: time, image: image, tracks: tracks, pose: fitted.pose)
        return Result(pose: fitted.pose, mode: fitted.rangeCount > 0 ? .rgbd : .mappedRGB,
                      geometryAvailable: hasCoverageDepth, inliers: fitted.tracks.count, reprojectionPX: fitted.reprojection,
                      depthResidualM: fitted.rangeResidual, revisitedTime: revisited)
    }

    private static func fit(_ tracks: [Track], pose: Pose, image: Image, camera: Camera, closing: Bool,
                            depthAt: (Point) -> Double?) -> Fit? {
        let needed = closing ? 26 : 16, consensus = closing ? 0.55 : 0.45
        guard tracks.count >= needed else { return nil }
        let values = tracks.map { Observation(track: $0, rotated: pose.rotate($0.world), ray: ray($0.pixel, camera),
                                                depth: validDepth(depthAt($0.pixel))) }
        func distance(_ value: Observation, _ t: V3) -> Double {
            guard let uv = project(value.rotated+t, camera) else { return .infinity }
            return length(uv-value.track.pixel)
        }
        var guess = pose.translation
        var best = values.filter { distance($0, guess) <= 4 }
        var state: UInt64 = 7
        func index() -> Int {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Int((state >> 32) % UInt64(values.count))
        }
        for _ in 0..<72 {
            if best.count >= Int(0.96*Double(values.count)) { break }
            let a = values[index()], b = values[index()]
            guard length(a.track.pixel-b.track.pixel) >= 35 else { continue }
            var h = Normal()
            for v in [a, b] {
                h.add(V3(1, 0, -v.ray.x), v.ray.x*v.rotated.z-v.rotated.x)
                h.add(V3(0, 1, -v.ray.y), v.ray.y*v.rotated.z-v.rotated.y)
            }
            guard let candidate = h.solve() else { continue }
            let inliers = values.filter { distance($0, candidate) <= 4 }
            if inliers.count > best.count { guess = candidate; best = inliers }
        }
        guard best.count >= needed, Double(best.count) >= consensus*Double(values.count) else { return nil }

        for _ in 0..<6 {
            var h = Normal()
            for value in best {
                let p = value.rotated+guess
                guard let uv = project(p, camera) else { continue }
                let e = uv-value.track.pixel, w = min(1, 1.6/max(1e-5, length(e)))
                addReprojection(normal: &h, p: p, error: e, weight: w, camera: camera)
                if let z = value.depth {
                    let sigma = 0.004+0.014*z*z, residual = p.z-z
                    let weight = min(1, 2*sigma/max(1e-5, abs(residual)))/(sigma*sigma)
                    h.add(V3(0, 0, 1), -residual, weight: weight)
                }
            }
            guard let step = h.solve(), length(step) < 0.06 else { return nil }
            guess += step
            if length(step) < 1e-6 { break }
        }

        var accepted: [Track] = [], residuals: [Double] = [], rangeResiduals: [Double] = []
        var info = Normal(), depthStrength = 0.0
        for value in values {
            let p = value.rotated+guess, error = distance(value, guess)
            guard p.z > 0.1, error < 2.6 else { continue }
            if let z = value.depth {
                let residual = abs(z-p.z)
                guard residual < max(0.025, 0.05*z*z) else { continue }
                rangeResiduals.append(residual)
                let sigma = 0.004+0.014*z*z
                depthStrength += 1/(sigma*sigma)
            }
            accepted.append(value.track); residuals.append(error)
            addReprojection(normal: &info, p: p, error: .zero, weight: 1, camera: camera)
        }
        let depthResidual = median(rangeResiduals)
        if rangeResiduals.count >= 12, depthResidual.map({ $0 <= 0.009 }) == true { info.zz += depthStrength }
        guard accepted.count >= needed, Double(accepted.count) >= (closing ? 0.50 : 0.40)*Double(values.count),
              let reprojection = median(residuals) else { return nil }
        if closing {
            guard rangeResiduals.count >= 15, depthResidual.map({ $0 <= 0.013 }) == true else { return nil }
        }
        if support(accepted, image: image) < 4 {
            guard !closing, accepted.count >= 20, spread(accepted) >= 10, info.eigenRatio >= 0.008 else { return nil }
        }
        return Fit(pose: Pose(rotation: pose.rotation, translation: guess), tracks: accepted,
                   reprojection: reprojection, rangeCount: rangeResiduals.count, rangeResidual: depthResidual)
    }

    private static func rotationWarp(_ source: View, into target: Image, camera: Camera, rotation: [Double])
        -> (image: VisualFeatureTracking.Pyramid, pixels: [Point])? {
        guard let original = source.pyramid.levels.first else { return nil }
        let forward = multiply(rotation, transpose(source.rotation))
        guard angle(forward) > 0.01 else { return nil }
        let toTarget = Pose(rotation: forward, translation: .zero)
        let toSource = Pose(rotation: transpose(forward), translation: .zero)
        let points = source.tracks.map { track -> Point in
            let r = ray(track.pixel, source.camera)
            return project(toTarget.rotate(V3(r.x, r.y, 1)), camera) ?? Point(-1, -1)
        }
        var pixels = [Float](repeating: 0, count: target.width*target.height)
        for y in 0..<target.height {
            for x in 0..<target.width {
                let r = ray(Point(Double(x), Double(y)), camera)
                if let p = project(toSource.rotate(V3(r.x, r.y, 1)), source.camera), original.contains(p, margin: 0) {
                    pixels[y*target.width+x] = Float(original.sample(p))
                }
            }
        }
        guard let warped = Image(width: target.width, height: target.height, pixels: pixels) else { return nil }
        return (VisualFeatureTracking.Pyramid(warped), points)
    }

    private mutating func addKeyframe(time: Double, image: Image, tracks: [Track], pose: Pose) {
        guard revisitsEnabled, keyframes.last.map({ time-$0.time >= 0.65 }) ?? true else { return }
        let features = tracks.compactMap { t in VisualFeatureTracking.describe(image, at: t.pixel).map { (t.world, $0) } }
        guard features.count >= 36 else { return }
        keyframes.append(Keyframe(time: time, pose: pose, descriptors: features.map { $0.1 }, landmarks: features.map { $0.0 }))
        if keyframes.count > 100 { keyframes.remove(at: 1) }
    }

    private func revisit(time: Double, image: Image, camera: Camera, predicted: Pose, lost: Bool,
                         depthAt: (Point) -> Double?) -> (fit: Fit, time: Double)? {
        let position = Self.centre(predicted)
        let keys = keyframes.compactMap { key -> (Double, Keyframe)? in
            let turn = Self.angle(Self.multiply(key.pose.rotation, Self.transpose(predicted.rotation)))
            let meters = Self.length(Self.centre(key.pose)-position)
            guard (lost || time-key.time >= 3.5), turn < 24 * .pi / 180, meters < (lost ? 0.32 : 0.15) else { return nil }
            return (turn+meters*2, key)
        }.sorted { $0.0 < $1.0 }
        guard !keys.isEmpty else { return nil }
        let features: [Described] = VisualFeatureTracking.detect(image, maximum: 800, spacing: 6, quality: 0.002).compactMap { t in
            VisualFeatureTracking.describe(image, at: t.point).map { Described(point: t.point, descriptor: $0) }
        }
        let descriptors = features.map(\.descriptor)
        var options: [(fit: Fit, time: Double)] = []
        for (_, key) in keys.prefix(5) {
            let pairs = VisualFeatureTracking.match(descriptors, key.descriptors, maximumDistance: 64)
            let tracks = pairs.map { Track(pixel: features[$0.0].point, world: key.landmarks[$0.1]) }
            if let fit = Self.fit(tracks, pose: predicted, image: image, camera: camera, closing: true, depthAt: depthAt) {
                options.append((fit, key.time))
            }
        }
        options.sort { $0.fit.tracks.count > $1.fit.tracks.count }
        guard let chosen = options.first else { return nil }
        if options.count > 1, Double(options[1].fit.tracks.count) >= 0.9*Double(chosen.fit.tracks.count),
           Self.length(Self.centre(options[1].fit.pose)-Self.centre(chosen.fit.pose)) > 0.06 { return nil }
        return chosen
    }

    private static func replenish(_ existing: [Track], image: Image, camera: Camera, at pose: Pose,
                                  depthAt: (Point) -> Double?) -> [Track] {
        var counts = [Int](repeating: 0, count: 48)
        for t in existing { counts[cell(t.pixel, image: image, x: 8, y: 6)] += 1 }
        if existing.count >= 435, counts.filter({ $0 >= 8 }).count >= 28 { return existing }
        var more: [(Int, Track)] = []
        var occupied = [Bool](repeating: false, count: image.width*image.height)
        for t in existing {
            let x = Int(t.pixel.x.rounded()), y = Int(t.pixel.y.rounded())
            for yy in max(0, y-7)...min(image.height-1, y+7) {
                for xx in max(0, x-7)...min(image.width-1, x+7) where (xx-x)*(xx-x)+(yy-y)*(yy-y) < 49 {
                    occupied[yy*image.width+xx] = true
                }
            }
        }
        let inverse = Pose(rotation: transpose(pose.rotation), translation: centre(pose))
        for f in VisualFeatureTracking.detect(image, maximum: 1_400, spacing: 6, quality: 0.002) {
            let region = cell(f.point, image: image, x: 8, y: 6)
            guard counts[region] < 18, !occupied[Int(f.point.y)*image.width+Int(f.point.x)],
                  let z = validDepth(depthAt(f.point)) else { continue }
            let r = ray(f.point, camera)
            let position = inverse.transform(V3(r.x*z, r.y*z, z))
            more.append((counts[region], Track(pixel: f.point, world: position)))
            counts[region] += 1
        }
        return existing + more.sorted { $0.0 < $1.0 }.prefix(max(0, 650-existing.count)).map { $0.1 }
    }

    private static func addReprojection(normal: inout Normal, p: V3, error: Point, weight: Double, camera: Camera) {
        let fx = camera.fx/p.z, fy = camera.fy/p.z
        normal.add(V3(fx, 0, -fx*p.x/p.z), -error.x, weight: weight)
        normal.add(V3(0, fy, -fy*p.y/p.z), -error.y, weight: weight)
    }

    private static func validDepth(_ depth: Double?) -> Double? {
        depth.flatMap { $0 > 0.1 && $0 <= maxPoseDepthM ? $0 : nil }
    }

    private static func ray(_ p: Point, _ camera: Camera) -> Point {
        Point((p.x-camera.cx)/camera.fx, (p.y-camera.cy)/camera.fy)
    }

    private static func project(_ p: V3, _ c: Camera) -> Point? {
        guard p.z > 0.06 else { return nil }
        return Point(c.fx*p.x/p.z+c.cx, c.fy*p.y/p.z+c.cy)
    }

    private static func cell(_ p: Point, image: Image, x: Int, y: Int) -> Int {
        min(x-1, max(0, Int(p.x*Double(x)/Double(image.width))))
            + x*min(y-1, max(0, Int(p.y*Double(y)/Double(image.height))))
    }

    private static func support(_ tracks: [Track], image: Image) -> Int {
        var cells = [Int](repeating: 0, count: 30)
        for t in tracks { cells[cell(t.pixel, image: image, x: 6, y: 5)] += 1 }
        return cells.filter({ $0 >= 2 }).count
    }

    private static func spread(_ tracks: [Track]) -> Double {
        let count = Double(tracks.count), mean = tracks.reduce(Point.zero) { $0+$1.pixel } / count
        var xx = 0.0, xy = 0.0, yy = 0.0
        for t in tracks {
            let d = t.pixel-mean
            xx += d.x*d.x; xy += d.x*d.y; yy += d.y*d.y
        }
        return sqrt(max(0, (xx+yy-hypot(xx-yy, 2*xy))/(2*count)))
    }

    private static func median(_ values: [Double]) -> Double? {
        if values.isEmpty { return nil }
        let sorted = values.sorted(), n = sorted.count
        return (sorted[(n-1)/2]+sorted[n/2])*0.5
    }

    private static func centre(_ pose: Pose) -> V3 {
        -Pose(rotation: transpose(pose.rotation), translation: .zero).rotate(pose.translation)
    }

    private static func transpose(_ r: [Double]) -> [Double] {
        [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]]
    }

    private static func multiply(_ a: [Double], _ b: [Double]) -> [Double] {
        var result = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { result[3*i+j] += a[3*i+k]*b[3*k+j] } } }
        return result
    }

    private static func angle(_ r: [Double]) -> Double { acos(min(1, max(-1, (r[0]+r[4]+r[8]-1)*0.5))) }
    private static func length(_ p: V3) -> Double { sqrt(p.x*p.x+p.y*p.y+p.z*p.z) }
    private static func length(_ p: Point) -> Double { hypot(p.x, p.y) }
}
