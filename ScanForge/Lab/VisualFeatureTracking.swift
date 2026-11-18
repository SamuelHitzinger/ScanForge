import Foundation

/// Bounded grayscale image operations used by visual/depth odometry. Pixel coordinates
/// refer to integer pixel centres. No camera buffers, platform vision API or global state.
enum VisualFeatureTracking {
    typealias Point = SIMD2<Double>

    struct Image {
        let width: Int
        let height: Int
        let pixels: [Float]

        init?(width: Int, height: Int, pixels: [Float]) {
            guard (8...2048).contains(width), (8...2048).contains(height),
                  pixels.count == width * height, pixels.allSatisfy({ $0.isFinite }) else { return nil }
            self.width = width; self.height = height; self.pixels = pixels
        }

        func contains(_ p: Point, margin: Int) -> Bool {
            p.x.isFinite && p.y.isFinite && p.x >= Double(margin) && p.y >= Double(margin)
                && p.x < Double(width - margin - 1) && p.y < Double(height - margin - 1)
        }

        func sample(_ p: Point) -> Double {
            let x = Int(p.x), y = Int(p.y), dx = p.x - Double(x), dy = p.y - Double(y)
            let i = y * width + x
            return (Double(pixels[i]) * (1 - dx) + Double(pixels[i + 1]) * dx) * (1 - dy)
                + (Double(pixels[i + width]) * (1 - dx) + Double(pixels[i + width + 1]) * dx) * dy
        }

        /// Five-tap binomial prefilter, then centre-aligned 2x decimation.
        func half() -> Image? {
            let w = width / 2, h = height / 2
            guard w >= 8, h >= 8 else { return nil }
            let weights: [Float] = [1, 4, 6, 4, 1]
            var horizontal = [Float](repeating: 0, count: width * height)
            for y in 0..<height {
                for x in 0..<width {
                    var value: Float = 0
                    for k in -2...2 { value += pixels[y * width + min(width - 1, max(0, x + k))] * weights[k + 2] }
                    horizontal[y * width + x] = value / 16
                }
            }
            var out = [Float](repeating: 0, count: w * h)
            for y in 0..<h {
                for x in 0..<w {
                    var value: Float = 0
                    for k in -2...2 {
                        let row = min(height - 1, max(0, 2 * y + k)) * width
                        value += horizontal[row + 2 * x] * weights[k + 2]
                    }
                    out[y * w + x] = value / 16
                }
            }
            return Image(width: w, height: h, pixels: out)
        }
    }

    struct Pyramid {
        let levels: [Image]
        init(_ image: Image, maximumLevels: Int = 4) {
            var values = [image]
            for _ in 1..<max(1, min(6, maximumLevels)) {
                guard let next = values.last?.half() else { break }
                values.append(next)
            }
            levels = values
        }
    }

    struct Feature {
        let point: Point
        let strength: Double
    }

    struct Track {
        let index: Int
        let point: Point
        let forwardBackwardError: Double
        let photometricError: Double
    }

    struct Descriptor {
        let words: SIMD4<UInt64>
        func distance(to other: Descriptor) -> Int {
            let x = words ^ other.words
            return x[0].nonzeroBitCount + x[1].nonzeroBitCount + x[2].nonzeroBitCount + x[3].nonzeroBitCount
        }
    }

    /// Shi–Tomasi score, local maxima, then deterministic spatial suppression.
    /// Mask must describe this exact image; a missing mask means the whole static image.
    static func detect(_ image: Image, mask: [UInt8]? = nil, maximum: Int = 400,
                       spacing: Int = 5, quality: Double = 0.01) -> [Feature] {
        guard mask == nil || mask?.count == image.pixels.count, maximum > 0,
              quality.isFinite, quality > 0, quality <= 1 else { return [] }
        let w = image.width, h = image.height
        let margin = 6
        guard w > 2 * margin, h > 2 * margin else { return [] }
        var scores = [Double](repeating: 0, count: w * h)
        var strongest = 0.0
        for y in margin..<(h - margin) {
            for x in margin..<(w - margin) {
                if let mask, mask[y * w + x] == 0 { continue }
                var xx = 0.0, xy = 0.0, yy = 0.0
                for dy in -2...2 {
                    for dx in -2...2 {
                        let i = (y + dy) * w + x + dx
                        let gx = Double(image.pixels[i + 1] - image.pixels[i - 1]) * 0.5
                        let gy = Double(image.pixels[i + w] - image.pixels[i - w]) * 0.5
                        xx += gx * gx; xy += gx * gy; yy += gy * gy
                    }
                }
                let score = (xx + yy - sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)) * 0.5 / 25
                scores[y * w + x] = score
                strongest = max(strongest, score)
            }
        }
        guard strongest > 1 else { return [] }
        let threshold = max(1, strongest * quality)
        var candidates: [Feature] = []
        for y in margin..<(h - margin) {
            for x in margin..<(w - margin) {
                let score = scores[y * w + x]
                guard score >= threshold else { continue }
                var local = true
                for dy in -1...1 {
                    for dx in -1...1 where scores[(y + dy) * w + x + dx] > score { local = false }
                }
                if local { candidates.append(Feature(point: Point(Double(x), Double(y)), strength: score)) }
            }
        }
        candidates.sort { a, b in
            if a.strength != b.strength { return a.strength > b.strength }
            return a.point.y == b.point.y ? a.point.x < b.point.x : a.point.y < b.point.y
        }
        var occupied = [Bool](repeating: false, count: w * h)
        var out: [Feature] = []
        let radius = max(1, min(32, spacing))
        for feature in candidates {
            let x = Int(feature.point.x), y = Int(feature.point.y)
            guard !occupied[y * w + x] else { continue }
            out.append(feature)
            if out.count >= min(maximum, 2_000) { break }
            for yy in max(0, y - radius)...min(h - 1, y + radius) {
                for xx in max(0, x - radius)...min(w - 1, x + radius)
                    where (xx - x) * (xx - x) + (yy - y) * (yy - y) <= radius * radius {
                    occupied[yy * w + xx] = true
                }
            }
        }
        return out
    }

    /// Pyramidal inverse-compositional LK, then an independent backward check.
    /// Outliers remain rejected; callers may attempt descriptor-based map relocalization.
    static func track(_ points: [Point], from a: Pyramid, to b: Pyramid,
                      guesses: [Point]? = nil, mask: [UInt8]? = nil,
                      maximumError: Double = 1.0) -> [Track] {
        guard let image = b.levels.first, let before = a.levels.first,
              before.width == image.width, before.height == image.height,
              guesses == nil || guesses?.count == points.count,
              mask == nil || mask?.count == image.pixels.count else { return [] }
        var result: [Track] = []
        for (i, p) in points.prefix(2_000).enumerated() {
            guard let forward = oneWay(p, guess: guesses?[i] ?? p, from: a, to: b),
                  image.contains(forward.0, margin: 2),
                  let backward = oneWay(forward.0, guess: p, from: b, to: a) else { continue }
            let q = forward.0
            if let mask, mask[Int(q.y.rounded()) * image.width + Int(q.x.rounded())] == 0 { continue }
            let d = backward.0 - p, error = sqrt(d.x * d.x + d.y * d.y)
            if error <= maximumError && forward.1 <= 25 {
                result.append(Track(index: i, point: q, forwardBackwardError: error, photometricError: forward.1))
            }
        }
        return result
    }

    private static func oneWay(_ p: Point, guess: Point, from a: Pyramid, to b: Pyramid) -> (Point, Double)? {
        let radius = 5, iterations = 15
        var top = min(a.levels.count, b.levels.count) - 1
        while top > 0 {
            let scale = pow(2.0, Double(top))
            if a.levels[top].contains(p / scale, margin: radius + 2)
                && b.levels[top].contains(guess / scale, margin: radius + 2) { break }
            top -= 1
        }
        var q = guess / pow(2, Double(top)), finalError = Double.infinity
        for level in stride(from: top, through: 0, by: -1) {
            let source = a.levels[level], target = b.levels[level]
            let at = p / pow(2, Double(level))
            guard source.contains(at, margin: radius + 2) else { return nil }
            var template: [(Point, Double, Double, Double)] = []
            var mean = 0.0, gxMean = 0.0, gyMean = 0.0
            for dy in -radius...radius {
                for dx in -radius...radius {
                    let offset = Point(Double(dx), Double(dy)), position = at + offset
                    let value = source.sample(position)
                    let gx = (source.sample(position + Point(1, 0)) - source.sample(position - Point(1, 0))) * 0.5
                    let gy = (source.sample(position + Point(0, 1)) - source.sample(position - Point(0, 1))) * 0.5
                    template.append((offset, value, gx, gy))
                    mean += value; gxMean += gx; gyMean += gy
                }
            }
            let n = Double(template.count)
            mean /= n; gxMean /= n; gyMean /= n
            var xx = 0.0, xy = 0.0, yy = 0.0
            for i in template.indices {
                template[i].1 -= mean; template[i].2 -= gxMean; template[i].3 -= gyMean
                xx += template[i].2 * template[i].2
                xy += template[i].2 * template[i].3
                yy += template[i].3 * template[i].3
            }
            let determinant = xx * yy - xy * xy
            let eigen = (xx + yy - sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)) * 0.5 / n
            guard determinant > 1e-6, eigen > 0.4 else { return nil }
            for _ in 0..<iterations {
                guard target.contains(q, margin: radius + 2) else { return nil }
                let values = template.map { target.sample(q + $0.0) }
                let targetMean = values.reduce(0, +) / n
                var bx = 0.0, by = 0.0, absolute = 0.0
                for i in template.indices {
                    let residual = values[i] - targetMean - template[i].1
                    bx += residual * template[i].2; by += residual * template[i].3
                    absolute += abs(residual)
                }
                let delta = Point((yy * bx - xy * by) / determinant, (xx * by - xy * bx) / determinant)
                guard delta.x.isFinite, delta.y.isFinite, abs(delta.x) < 10, abs(delta.y) < 10 else { return nil }
                q -= delta
                finalError = absolute / n
                if delta.x * delta.x + delta.y * delta.y < 0.0004 { break }
            }
            if level > 0 { q *= 2 }
        }
        return (q, finalError)
    }

    /// Orientation-normalized binary patch descriptor for geometrically verified revisits.
    /// A descriptor match alone never confirms a pose or identity.
    static func describe(_ image: Image, at p: Point) -> Descriptor? {
        let radius = 15
        guard image.contains(p, margin: radius + 2) else { return nil }
        var mx = 0.0, my = 0.0
        for y in -radius...radius {
            for x in -radius...radius where x * x + y * y <= radius * radius {
                let value = image.sample(p + Point(Double(x), Double(y)))
                mx += Double(x) * value; my += Double(y) * value
            }
        }
        let theta = atan2(my, mx), c = cos(theta), s = sin(theta)
        func rotated(_ v: Point) -> Point { p + Point(c * v.x - s * v.y, s * v.x + c * v.y) }
        var words = SIMD4<UInt64>(repeating: 0)
        for (bit, pair) in descriptorPairs.enumerated() {
            if image.sample(rotated(pair.0)) < image.sample(rotated(pair.1)) {
                words[bit / 64] |= UInt64(1) << UInt64(bit % 64)
            }
        }
        return Descriptor(words: words)
    }

    static func match(_ query: [Descriptor], _ reference: [Descriptor], maximumDistance: Int = 70) -> [(Int, Int)] {
        guard reference.count >= 2, !query.isEmpty else { return [] }
        let q = Array(query.prefix(2_000)), r = Array(reference.prefix(2_000))
        var reverse = [Int](repeating: -1, count: r.count)
        var reverseDistance = [Int](repeating: 257, count: r.count)
        var candidates: [(Int, Int)] = []
        for i in q.indices {
            var best = 257, second = 257, index = -1
            for j in r.indices {
                let d = q[i].distance(to: r[j])
                if d < reverseDistance[j] { reverseDistance[j] = d; reverse[j] = i }
                if d < best { second = best; best = d; index = j }
                else if d < second { second = d }
            }
            if best <= maximumDistance && Double(best) < Double(second) * 0.75 { candidates.append((i, index)) }
        }
        return candidates.filter { reverse[$0.1] == $0.0 }
    }

    private static let descriptorPairs: [(Point, Point)] = {
        var seed: UInt64 = 0x4d595df4d0f33173
        func coordinate() -> Double {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Double(Int((seed >> 32) % 21) - 10)
        }
        return (0..<256).map { _ in (Point(coordinate(), coordinate()), Point(coordinate(), coordinate())) }
    }()
}
