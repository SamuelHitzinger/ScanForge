import simd
import SwiftUI

private extension SurfaceCoverageState {
    var color: Color {
        switch self {
        case .unknown: return .gray
        case .red: return .red
        case .yellow: return .yellow
        case .green: return .green
        }
    }
}

/// Same aspect crop, rotation and mirroring as the capture preview. Points describe
/// observed surfaces on the processed frame. A stopped stream must clear the tint.
struct SurfaceCoverageTint: View {
    let snapshot: SurfaceCoverageSnapshot
    var rotation: HandheldCoordinates.Rotation = .clockwise
    var mirrored = false
    var aspectFill = true

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.1)) { _ in
            Canvas { context, size in
                guard snapshot.tracking, let time = snapshot.time,
                      abs(HostClock.now() - time) <= 0.28, !snapshot.tint.isEmpty else { return }
                let native = CGSize(width: CGFloat(snapshot.imageSize.x), height: CGFloat(snapshot.imageSize.y))
                let image = HandheldCoordinates.previewBox(CGRect(x: 0, y: 0, width: 1, height: 1), view: size,
                    native: native, rotation: rotation, mirrored: mirrored, aspectFill: aspectFill)
                let nativeCell = CGSize(width: 1 / CGFloat(snapshot.gridSize.x), height: 1 / CGFloat(snapshot.gridSize.y))
                let cell = HandheldCoordinates.displaySize(nativeCell, rotation: rotation)
                let w = image.width * cell.width * 0.98, h = image.height * cell.height * 0.98
                var paths = Array(repeating: Path(), count: SurfaceCoverageState.allCases.count)
                for sample in snapshot.tint {
                    let p = HandheldCoordinates.displayPoint(CGPoint(x: CGFloat(sample.native.x), y: CGFloat(sample.native.y)),
                        rotation: rotation, mirrored: mirrored)
                    paths[sample.state.rawValue].addEllipse(in: CGRect(x: image.minX + p.x * image.width - w / 2,
                        y: image.minY + p.y * image.height - h / 2, width: w, height: h))
                }
                for state in SurfaceCoverageState.allCases where state != .unknown {
                    context.fill(paths[state.rawValue], with: .color(state.color.opacity(0.44)))
                }
            }
        }
        .clipped()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// Oblique, opposite-side view of measured anchors. The drawing does not fill gaps or
/// construct any surfaces between or behind the depth samples.
struct SurfaceCoverageOverview: View {
    let snapshot: SurfaceCoverageSnapshot

    var body: some View {
        Canvas { context, size in
            guard let pose = snapshot.pose, !snapshot.points.isEmpty else { return }
            let centre = snapshot.points.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(snapshot.points.count)
            let camX = pose.rotation.columns.0, camY = pose.rotation.columns.1, camZ = pose.rotation.columns.2
            // From behind at a slight angle, with native clockwise portrait orientation.
            let eye = simd_normalize(camZ - 0.28 * camX - 0.35 * camY)
            let right = simd_normalize(simd_cross(camX, eye))
            let down = simd_cross(eye, right)
            let samples = snapshot.points.map { p in
                let q = p.position - centre
                return (x: simd_dot(q, right), y: simd_dot(q, down), z: simd_dot(q, eye), state: p.state)
            }.sorted { $0.z < $1.z }
            let extentX = samples.map { abs($0.x) }.max() ?? 0
            let extentY = samples.map { abs($0.y) }.max() ?? 0
            let scale = min(size.width / CGFloat(max(0.02, 2 * extentX)), size.height / CGFloat(max(0.02, 2 * extentY))) * 0.84
            for p in samples {
                let x = size.width / 2 + CGFloat(p.x) * scale
                let y = size.height / 2 + CGFloat(p.y) * scale
                let rect = CGRect(x: x - 1, y: y - 1, width: 2, height: 2)
                context.fill(Path(ellipseIn: rect), with: .color(p.state.color.opacity(p.state == .unknown ? 0.35 : 0.9)))
            }
        }
        .background(.black.opacity(0.58), in: RoundedRectangle(cornerRadius: 10))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .accessibilityLabel("View diversity on measured depth samples")
    }
}

struct SurfaceCoverageSummary: View {
    let snapshot: SurfaceCoverageSnapshot

    var body: some View {
        if !snapshot.points.isEmpty {
            HStack(alignment: .center, spacing: 12) {
                SurfaceCoverageOverview(snapshot: snapshot)
                    .frame(width: 110, height: 90)
                VStack(alignment: .leading, spacing: 3) {
                    Text(snapshot.seenShares.isEmpty ? "Independent views" : "Share of measured surface samples")
                        .font(.caption2.weight(.semibold))
                    ForEach([SurfaceCoverageState.red, .yellow, .green, .unknown], id: \.rawValue) { state in
                        HStack(spacing: 5) {
                            Circle().fill(state.color).frame(width: 6, height: 6)
                            Text(label(state))
                            if let share = snapshot.seenShares[state.key] {
                                Text(share, format: .percent.precision(.fractionLength(0)))
                                    .monospacedDigit()
                            }
                        }
                        .font(.caption2)
                        .accessibilityElement(children: .combine)
                    }
                }
            }
        }
    }

    private func label(_ state: SurfaceCoverageState) -> String {
        switch state {
        case .red: return "1 independent view"
        case .yellow: return "2 independent views"
        case .green: return "3+ independent views"
        case .unknown: return "No qualified view"
        }
    }
}
