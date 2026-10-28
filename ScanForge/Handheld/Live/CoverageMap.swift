import simd
import SwiftUI

/// Equal-area latitude bands, eight azimuth sectors. Viewing direction only: this does
/// not measure surface completeness, visibility behind a hand, or reconstruction quality.
struct CoverageMap {
    let front: Bool
    init(front: Bool = false) { self.front = front }
    private(set) var counts = [Int](repeating: 0, count: 32)
    private(set) var current: Int?
    private(set) var frozen = true
    mutating func update(cameraToObject pose: simd_float4x4, tracking: Bool) {
        frozen = !tracking
        guard tracking else { return } // no device-attitude substitute for object motion
        let v = pose * SIMD4<Float>(0, 0, -1, 0)
        let native = simd_normalize(SIMD3(v.x, v.y, v.z))
        // Direction labels follow the same portrait/mirror boundary as the seed preview.
        let displayed = HandheldCoordinates.displayPoint(CGPoint(x: 0.5 + CGFloat(native.x) / 2, y: 0.5 + CGFloat(native.y) / 2),
                                                          rotation: front ? .counterclockwise : .clockwise, mirrored: front)
        let d = SIMD3(Float((displayed.x - 0.5) * 2), Float((displayed.y - 0.5) * 2), native.z)
        let azimuth = atan2(d.x, -d.z)
        let column = min(7, max(0, Int((azimuth + .pi) / (2 * .pi) * 8)))
        let row = min(3, max(0, Int((d.y + 1) * 2)))
        current = row * 8 + column
        if let current { counts[current] = min(1000, counts[current] + 1) }
    }
    var prompt: String {
        guard !frozen else { return "Tracking lost — return to the last view" }
        let unseen = counts.indices.filter { counts[$0] < 3 }
        guard !unseen.isEmpty else { return "Directions sampled; inspect for missing surfaces" }
        // Choose the least-observed hemisphere instead of alternating individual bins.
        // atan2(x, -z): the seed/front is columns 3–4; the opposite side wraps at 7/0.
        let groups = [("Show the top", Array(0..<8)), ("Show the bottom", Array(24..<32)),
                      ("Turn it to the left", [9, 10, 17, 18]), ("Turn it to the right", [13, 14, 21, 22]),
                      ("Show the opposite side", [8, 15, 16, 23]),
                      ("Show the starting side", [11, 12, 19, 20])]
        return groups.max { a, b in
            Double(a.1.filter { counts[$0] < 3 }.count) / Double(a.1.count)
                < Double(b.1.filter { counts[$0] < 3 }.count) / Double(b.1.count)
        }?.0 ?? "Turn the object slowly"
    }
}

struct LiveGuidanceView: View {
    let snapshot: LiveGuidance.Snapshot
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            TimelineView(.periodic(from: .now, by: 0.1)) { _ in
                let age = snapshot.segmentation.mask.map { max(0, HostClock.now() - $0.time) * 1000 }
                Text(age.map { String(format: "Mask age %.0f ms · %@", $0, snapshot.segmentation.status) }
                     ?? snapshot.segmentation.status).font(.caption)
            }
            HStack {
                Canvas { context, size in
                    for i in 0..<32 {
                        let rect = CGRect(x: CGFloat(i % 8) * size.width / 8, y: CGFloat(i / 8) * size.height / 4,
                                          width: size.width / 8 - 2, height: size.height / 4 - 2)
                        context.fill(Path(ellipseIn: rect), with: .color(snapshot.coverage.counts[i] >= 3 ? .green : .gray.opacity(0.3)))
                        if snapshot.coverage.current == i { context.stroke(Path(ellipseIn: rect), with: .color(.orange), lineWidth: 2) }
                    }
                }.frame(width: 112, height: 58).accessibilityLabel("Heuristic viewing direction map")
                Canvas { context, size in
                    let points = snapshot.icp.points
                    guard !points.isEmpty else { return }
                    let center = points.reduce(SIMD3<Float>(repeating: 0), +) / Float(points.count)
                    for p in points {
                        // Side-on orthographic overview in the immutable object frame.
                        let x = CGFloat(p.x - center.x + (p.z - center.z) * 0.4) * 220 + size.width / 2
                        let y = CGFloat(p.y - center.y) * 220 + size.height / 2
                        context.fill(Path(ellipseIn: CGRect(x: x, y: y, width: 1.5, height: 1.5)), with: .color(.cyan))
                    }
                }.frame(width: 112, height: 70).background(.black).clipped()
                Text(snapshot.icp.status).font(.caption)
            }
            Text("Heuristic directions · approximate depth preview").font(.caption2).foregroundStyle(.secondary)
            Text(snapshot.coverage.prompt).font(.caption)
        }
    }
}
