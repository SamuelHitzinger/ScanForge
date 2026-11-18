import Foundation

/// Photometric correction of interframe LK measurements against independent
/// keyframes. Measured depth supplies a local plane, never a new object gauge.
enum ObjectPlaneTracking {
    typealias Image = VisualFeatureTracking.Image
    typealias Pixel = VisualFeatureTracking.Point
    typealias Point = RGBDWindowOptimizer.V3
    typealias Pose = RGBDWindowOptimizer.Pose
    typealias Camera = RGBDWindowOptimizer.Camera

    struct Plane {
        let pixel: Pixel
        let point: Point
        let normal: Point
    }

    struct ImageGradients {
        let image: Image
        let values: [SIMD2<Float>]

        init(_ image: Image) {
            self.image = image
            let w = image.width
            let p = image.pixels
            var gradients = [SIMD2<Float>](repeating: .zero, count: p.count)
            for y in 1..<(image.height - 1) {
                for x in 1..<(w - 1) {
                    let i = y * w + x
                    let upperLeft = p[i - w - 1], upperRight = p[i - w + 1]
                    let lowerLeft = p[i + w - 1], lowerRight = p[i + w + 1]
                    let gx = upperRight - upperLeft + 2 * (p[i + 1] - p[i - 1]) + lowerRight - lowerLeft
                    let gy = lowerLeft - upperLeft + 2 * (p[i + w] - p[i - w]) + lowerRight - upperRight
                    gradients[i] = SIMD2(gx, gy) * 0.125
                }
            }
            values = gradients
        }

        func sample(_ p: Pixel) -> Pixel {
            let x = Int(p.x), y = Int(p.y)
            let dx = Float(p.x - Double(x)), dy = Float(p.y - Double(y))
            let i = y * image.width + x, j = i + image.width
            let upper = values[i] + dx * (values[i + 1] - values[i])
            let lower = values[j] + dx * (values[j + 1] - values[j])
            return Pixel(upper + dy * (lower - upper))
        }
    }

    private static let grid = (-4...4).flatMap { y in (-4...4).map { x in Pixel(Double(x), Double(y)) } }

    static func align(_ plane: Plane, source: Image, target: ImageGradients,
                      sourceCamera: Camera, targetCamera: Camera, sourceToTarget: Pose) -> Pixel? {
        // Intersect inverse-warped target rays with n·(X - point) = 0 in the source
        // camera. This yields the same homography as Kt (R + tnᵀ/nᵀX) Ks⁻¹.
        let pointInTarget = sourceToTarget.transform(plane.point)
        guard let centre = project(pointInTarget, camera: targetCamera),
              target.image.contains(centre, margin: 12) else { return nil }
        let reverse = inverse(sourceToTarget)
        let distance = dot(plane.normal, plane.point - reverse.translation)
        guard abs(distance) > 1e-7 else { return nil }
        var template: [Double] = []
        template.reserveCapacity(grid.count)
        for offset in grid {
            let rayInSource = reverse.rotate(ray(centre + offset, camera: targetCamera))
            let denominator = dot(plane.normal, rayInSource)
            guard abs(denominator) > 1e-7 else { return nil }
            let point = reverse.translation + (distance / denominator) * rayInSource
            guard let pixel = project(point, camera: sourceCamera), source.contains(pixel, margin: 1) else { return nil }
            template.append(source.sample(pixel))
        }
        let templateMean = template.reduce(0, +) / Double(grid.count)
        var templateSquare = 0.0
        for i in template.indices {
            template[i] -= templateMean
            templateSquare += template[i] * template[i]
        }
        guard templateSquare >= Double(grid.count) * 3.5 * 3.5 else { return nil }

        var shift = Pixel.zero
        var samples = [Double](repeating: 0, count: grid.count)
        var gradients = [Pixel](repeating: .zero, count: grid.count)
        for _ in 0..<7 {
            var gradientSum = Pixel.zero
            let shifted = centre + shift
            for i in grid.indices {
                let pixel = shifted + grid[i]
                samples[i] = target.image.sample(pixel)
                gradients[i] = target.sample(pixel)
                gradientSum += gradients[i]
            }
            let mean = samples.reduce(0, +) / Double(grid.count)
            let meanGradient = gradientSum / Double(grid.count)
            var cross = 0.0
            for i in grid.indices { cross += (samples[i] - mean) * template[i] }
            let gain = min(2.5, max(0.4, cross / templateSquare))
            var xx = 0.0, xy = 0.0, yy = 0.0
            var b = Pixel.zero
            for i in grid.indices {
                let gradient = gradients[i] - meanGradient
                let error = samples[i] - mean - gain * template[i]
                let weight = 1 / max(1, abs(error) / 9)
                xx += weight * gradient.x * gradient.x
                xy += weight * gradient.x * gradient.y
                yy += weight * gradient.y * gradient.y
                b += weight * error * gradient
            }
            let span = hypot(xx - yy, 2 * xy)
            let lambdaMin = (xx + yy - span) / 2
            let lambdaMax = (xx + yy + span) / 2
            guard lambdaMin >= 6, lambdaMin >= 0.014 * lambdaMax else { return nil }
            xx += 0.01
            yy += 0.01
            let determinant = xx * yy - xy * xy
            let step = Pixel(xy * b.y - yy * b.x, xy * b.x - xx * b.y) / determinant
            let length = hypot(step.x, step.y)
            shift += step / max(1, length)
            shift = Pixel(min(5, max(-5, shift.x)), min(5, max(-5, shift.y)))
            if length < 0.025 { break }
        }
        guard hypot(shift.x, shift.y) < 4.8 else { return nil }
        let matched = centre + shift
        for i in grid.indices { samples[i] = target.image.sample(matched + grid[i]) }
        let mean = samples.reduce(0, +) / Double(grid.count)
        var covariance = 0.0, variance = 0.0
        for i in grid.indices {
            let value = samples[i] - mean
            covariance += value * template[i]
            variance += value * value
        }
        let gain = covariance / templateSquare
        let correlation = covariance / sqrt(templateSquare * max(1, variance))
        guard (0.45...2.2).contains(gain), correlation > 0.86 else { return nil }
        return matched
    }

    static func ray(_ pixel: Pixel, camera: Camera) -> Point {
        let y = (pixel.y - camera.cy) / camera.fy
        return Point((pixel.x - camera.cx - camera.skew * y) / camera.fx, y, 1)
    }

    static func project(_ p: Point, camera: Camera) -> Pixel? {
        guard p.z > 0.02, p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
        return Pixel(camera.fx * p.x / p.z + camera.skew * p.y / p.z + camera.cx,
                     camera.fy * p.y / p.z + camera.cy)
    }

    static func inverse(_ pose: Pose) -> Pose {
        let r = pose.rotation
        var inverse = Pose(rotation: [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]], translation: .zero)
        inverse.translation = -inverse.rotate(pose.translation)
        return inverse
    }

    static func compose(_ left: Pose, _ right: Pose) -> Pose {
        let r = right.rotation
        let x = left.rotate(Point(r[0], r[3], r[6]))
        let y = left.rotate(Point(r[1], r[4], r[7]))
        let z = left.rotate(Point(r[2], r[5], r[8]))
        return Pose(rotation: [x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z],
                    translation: left.transform(right.translation))
    }

    static func dot(_ a: Point, _ b: Point) -> Double { a.x * b.x + a.y * b.y + a.z * b.z }
    static func length(_ p: Point) -> Double { sqrt(dot(p, p)) }

    static func cross(_ a: Point, _ b: Point) -> Point {
        Point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
    }
}
