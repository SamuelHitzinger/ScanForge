import CoreGraphics
import Foundation
import simd

/// Downsampled projective point-to-plane ICP. Native optical axes: x right, y down,
/// z forward, metres. The first accepted cloud defines O; pose maps current C to O.
/// This intentionally approximate preview does not rectify the sensor LUT or enter a bundle.
final class DepthICP {
    struct Snapshot {
        var points: [SIMD3<Float>] = []
        var cameraToObject = matrix_identity_float4x4
        var tracking = false
        var status = "Waiting for masked depth"
        var inlierRatio: Float = 0
        var residualM: Float = 0
        var latencyMS = 0.0
    }
    private struct Sample { let p: SIMD3<Float>; let n: SIMD3<Float> }
    private struct Cloud {
        let samples: [Sample?]
        let width: Int
        let height: Int
        let step: Int
        let k: SIMD4<Float> // fx fy cx cy in full depth pixels
    }
    private var reference: Cloud?
    private var pose = matrix_identity_float4x4
    private var accumulated: [SIMD3<Float>] = []
    private var voxels = Set<String>()
    private var lost = false
    private var relockStreak = 0
    private(set) var snapshot = Snapshot()

    func reset() {
        reference = nil; pose = matrix_identity_float4x4; accumulated = []; voxels = []
        lost = false; relockStreak = 0; snapshot = Snapshot()
    }

    /// Called only on the pipeline worker. Loss retains reference/pose/cloud, including
    /// during re-lock trials: three registrations to the last trusted frame are required.
    func process(_ frame: RGBDRecordingWriter.Frame, mask: LiveSegmenter.Mask?, roi: CGRect?, targetVisible: Bool) -> Snapshot {
        let started = HostClock.now()
        update(frame, mask: mask, roi: roi, targetVisible: targetVisible)
        snapshot.latencyMS = (HostClock.now() - started) * 1000
        return snapshot
    }

    private func update(_ frame: RGBDRecordingWriter.Frame, mask: LiveSegmenter.Mask?, roi: CGRect?, targetVisible: Bool) {
        guard targetVisible, let current = cloud(frame, mask: mask, roi: roi) else {
            fail("Tracking lost — preview frozen"); return
        }
        if reference == nil {
            reference = current
            lost = false; relockStreak = 0
            accumulate(current)
            snapshot.tracking = true; snapshot.status = "Approximate depth preview"
            snapshot.points = accumulated
            return
        }
        guard let reference, let fit = register(current, to: reference) else {
            fail("Tracking lost — return to the last view or re-lock"); return
        }
        snapshot.inlierRatio = fit.ratio; snapshot.residualM = fit.residual
        if lost {
            relockStreak += 1
            guard relockStreak >= 3 else {
                snapshot.status = "Re-locking \(relockStreak)/3 — preview frozen"; return
            }
        }
        pose = pose * fit.transform
        self.reference = current
        lost = false; relockStreak = 0
        accumulate(current)
        snapshot.points = accumulated
        snapshot.cameraToObject = pose
        snapshot.tracking = true; snapshot.status = "Approximate depth preview"
    }

    private func fail(_ status: String) {
        lost = true; relockStreak = 0; snapshot.tracking = false; snapshot.status = status
    }
    private func cloud(_ frame: RGBDRecordingWriter.Frame, mask: LiveSegmenter.Mask?, roi: CGRect?) -> Cloud? {
        guard let data = frame.depth, let size = frame.depthSize, size.0 > 8, size.1 > 8,
              let rgbTime = frame.rgbTime, let depthTime = frame.depthTime, abs(rgbTime - depthTime) <= 0.025,
              let k = frame.info["K"] as? [Float], k.count == 9,
              let ref = frame.info["K_ref"] as? [Int], ref.count == 2, ref[0] > 0, ref[1] > 0,
              mask != nil || roi != nil else { return nil }
        let w = size.0, h = size.1
        let fx = k[0] * Float(w) / Float(ref[0]), fy = k[4] * Float(h) / Float(ref[1])
        // K uses pixel centres; resizing must preserve the half-pixel offset.
        let cx = (k[2] + 0.5) * Float(w) / Float(ref[0]) - 0.5
        let cy = (k[5] + 0.5) * Float(h) / Float(ref[1]) - 0.5
        guard fx.isFinite, fy.isFinite, cx.isFinite, cy.isFinite, fx > 0, fy > 0 else { return nil }
        let step = max(2, Int(sqrt(Double(w * h) / 1200)))
        let gw = w / step, gh = h / step
        var points = [SIMD3<Float>?](repeating: nil, count: gw * gh)
        data.withUnsafeBytes { raw in
            guard raw.count >= w * h * 4 else { return }
            for y in 0..<gh {
                for x in 0..<gw {
                    let px = x * step, py = y * step
                    let nx = (Double(px) + 0.5) / Double(w), ny = (Double(py) + 0.5) / Double(h)
                    let selected = mask.map { $0.contains(x: nx, y: ny) } ?? (roi?.contains(CGPoint(x: nx, y: ny)) ?? false)
                    guard selected else { continue }
                    let z = raw.loadUnaligned(fromByteOffset: (py * w + px) * 4, as: Float.self)
                    guard z.isFinite, z > 0.08, z < 1.5 else { continue }
                    points[y * gw + x] = SIMD3((Float(px) - cx) * z / fx, (Float(py) - cy) * z / fy, z)
                }
            }
        }
        var samples = [Sample?](repeating: nil, count: points.count)
        var count = 0
        for y in 1..<(gh - 1) {
            for x in 1..<(gw - 1) {
                let i = y * gw + x
                guard let p = points[i], let a = points[i + 1], let b = points[i + gw],
                      let left = points[i - 1], let top = points[i - gw],
                      abs(a.z - p.z) < 0.015, abs(b.z - p.z) < 0.015,
                      abs(left.z - p.z) < 0.015, abs(top.z - p.z) < 0.015 else { continue }
                let n = simd_cross(a - left, b - top)
                guard simd_length_squared(n) > 1e-12 else { continue }
                samples[i] = Sample(p: p, n: simd_normalize(n)); count += 1
            }
        }
        guard count >= 40 else { return nil }
        return Cloud(samples: samples, width: gw, height: gh, step: step, k: SIMD4(fx, fy, cx, cy))
    }

    private struct Fit { let transform: simd_float4x4; let ratio: Float; let residual: Float }
    private func register(_ current: Cloud, to target: Cloud) -> Fit? {
        var transform = matrix_identity_float4x4
        let sources = current.samples.compactMap { $0 }
        var ratio: Float = 0, residual: Float = 0
        for iteration in 0..<7 {
            var h = [Double](repeating: 0, count: 36), b = [Double](repeating: 0, count: 6)
            var count = 0, error: Float = 0
            for sample in sources {
                let q4 = transform * SIMD4(sample.p, 1)
                let q = SIMD3(q4.x, q4.y, q4.z)
                guard q.z > 0 else { continue }
                let projectedX = (target.k.x * q.x / q.z + target.k.z) / Float(target.step)
                let projectedY = (target.k.y * q.y / q.z + target.k.w) / Float(target.step)
                guard projectedX.isFinite, projectedY.isFinite, projectedX >= 1, projectedY >= 1,
                      projectedX < Float(target.width - 1), projectedY < Float(target.height - 1) else { continue }
                let u = Int(projectedX), v = Int(projectedY)
                guard u >= 1, v >= 1, u < target.width - 1, v < target.height - 1 else { continue }
                var best: Sample?, distance: Float = 0.025 * 0.025
                for dy in -1...1 { for dx in -1...1 {
                    if let candidate = target.samples[(v + dy) * target.width + u + dx] {
                        let d = simd_length_squared(q - candidate.p)
                        if d < distance { distance = d; best = candidate }
                    }
                } }
                guard let match = best else { continue }
                let rotated = transform * SIMD4(sample.n, 0)
                guard abs(simd_dot(SIMD3(rotated.x, rotated.y, rotated.z), match.n)) > 0.8 else { continue }
                let r = simd_dot(match.n, q - match.p)
                guard abs(r) < 0.015 else { continue }
                let cross = simd_cross(q, match.n)
                let j = [Double(cross.x), Double(cross.y), Double(cross.z), Double(match.n.x), Double(match.n.y), Double(match.n.z)]
                let weight = min(1, 0.004 / max(abs(Double(r)), 1e-9))
                for row in 0..<6 {
                    b[row] -= weight * j[row] * Double(r)
                    for col in 0..<6 { h[row * 6 + col] += weight * j[row] * j[col] }
                }
                count += 1; error += r * r
            }
            ratio = Float(count) / Float(max(1, sources.count))
            residual = sqrt(error / Float(max(1, count)))
            guard count >= 40, ratio >= 0.45, residual < 0.008 else { return nil }
            if iteration == 6 { break } // final residual is measured AFTER the last update
            guard let delta = solve(h, b) else { return nil }
            let rotation = SIMD3(Float(delta[0]), Float(delta[1]), Float(delta[2]))
            let translation = SIMD3(Float(delta[3]), Float(delta[4]), Float(delta[5]))
            let angle = simd_length(rotation)
            guard angle < 0.25, simd_length(translation) < 0.04 else { return nil }
            var step = angle > 1e-7 ? simd_float4x4(simd_quatf(angle: angle, axis: rotation / angle)) : matrix_identity_float4x4
            step.columns.3 = SIMD4(translation, 1)
            transform = step * transform
        }
        let translation = SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        guard simd_length(translation) < 0.08, abs(simd_quatf(transform).angle) < 0.5 else { return nil }
        return Fit(transform: transform, ratio: ratio, residual: residual)
    }

    /// Pivoted solve; unobservable/planar geometry is a loss, never an invented pose.
    private func solve(_ matrix: [Double], _ rhs: [Double]) -> [Double]? {
        var a = matrix, b = rhs
        let scale = (0..<6).map { abs(a[$0 * 6 + $0]) }.max() ?? 0
        guard scale > 0 else { return nil }
        for col in 0..<6 {
            let pivot = (col..<6).max(by: { abs(a[$0 * 6 + col]) < abs(a[$1 * 6 + col]) }) ?? col
            guard abs(a[pivot * 6 + col]) > scale * 1e-7 else { return nil }
            if pivot != col { for j in 0..<6 { a.swapAt(col * 6 + j, pivot * 6 + j) }; b.swapAt(col, pivot) }
            let d = a[col * 6 + col]
            for j in col..<6 { a[col * 6 + j] /= d }; b[col] /= d
            for row in 0..<6 where row != col {
                let f = a[row * 6 + col]
                for j in col..<6 { a[row * 6 + j] -= f * a[col * 6 + j] }; b[row] -= f * b[col]
            }
        }
        return b.allSatisfy { $0.isFinite } ? b : nil
    }

    private func accumulate(_ cloud: Cloud) {
        guard accumulated.count < 12_000 else { return }
        for sample in cloud.samples.compactMap({ $0 }) {
            let q = pose * SIMD4(sample.p, 1), p = SIMD3(q.x, q.y, q.z)
            let key = "\(Int(floor(p.x / 0.003))),\(Int(floor(p.y / 0.003))),\(Int(floor(p.z / 0.003)))"
            if voxels.insert(key).inserted { accumulated.append(p) }
            if accumulated.count >= 12_000 { break }
        }
    }
}
