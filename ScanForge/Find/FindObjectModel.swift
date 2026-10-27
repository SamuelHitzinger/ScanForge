import ARKit
import Observation
import RealityKit
import SwiftUI

/// Drives the optional "Find object" step: segment the live camera feed, pick the object the
/// user means (prompt, tap, or automatic "resting on the table near the centre") and guide them
/// to centre it. It only helps framing — Object Capture runs its own detection afterwards.
@MainActor
@Observable
final class FindObjectModel {
    struct Candidate: Identifiable {
        let id: Int                 // Vision instance index (only stable within one analysis)
        let normalizedBox: CGRect   // upright image, 0...1, y down
        let viewRect: CGRect
        let viewCenter: CGPoint
        let restsOnSurface: Bool
        let label: String?
    }

    enum Status: Equatable {
        case searching
        case auto
        case matched
        case ambiguous
        case noMatch
        case tapped
        case lost
    }

    var prompt: String = ""
    private(set) var candidates: [Candidate] = []
    private(set) var selected: Candidate?
    private(set) var ambiguousIDs: [Int] = []
    private(set) var status: Status = .searching
    private(set) var trackingMessage: String?
    var viewSize: CGSize = .zero

    @ObservationIgnored weak var arView: ARView?

    private let segmenter = ObjectSegmenter()
    private let matcher = PromptMatcher()
    private let queue = DispatchQueue(label: "scanforge.segmentation", qos: .userInitiated)
    @ObservationIgnored private var isAnalyzing = false
    @ObservationIgnored private var lastAnalysis = Date.distantPast
    @ObservationIgnored private var lastResult: ObjectSegmenter.Result?
    @ObservationIgnored private var userLocked = false
    /// The object the user tapped; kept while it is temporarily lost so it can be re-acquired.
    @ObservationIgnored private var lockedTarget: Candidate?
    /// When the tapped object dropped out of view. After a short grace period it is only
    /// re-selected by another tap, so a different object in the same spot can't take over.
    @ObservationIgnored private var lostSince: Date?
    /// Prompt text at the moment the user tapped; editing the prompt releases the tap lock.
    @ObservationIgnored private var promptAtLock = ""

    var hasPrompt: Bool { !prompt.trimmingCharacters(in: .whitespaces).isEmpty }

    /// Offset of the selected object from the screen centre, in points.
    var centerOffset: CGSize? {
        guard let selected, viewSize != .zero else { return nil }
        return CGSize(width: selected.viewCenter.x - viewSize.width / 2,
                      height: selected.viewCenter.y - viewSize.height / 2)
    }

    var isCentered: Bool {
        guard let offset = centerOffset else { return false }
        let distance = (offset.width * offset.width + offset.height * offset.height).squareRoot()
        return distance < 0.12 * min(viewSize.width, viewSize.height)
    }

    // MARK: - Frames

    func process(frame: ARFrame) {
        if userLocked, prompt != promptAtLock {
            userLocked = false
            lockedTarget = nil
            lostSince = nil
        }
        switch frame.camera.trackingState {
        case .normal: trackingMessage = nil
        case .limited(.excessiveMotion): trackingMessage = "Move the phone more slowly"
        case .limited(.insufficientFeatures): trackingMessage = "Point at a surface with more detail or light"
        case .limited: trackingMessage = "Hold on, finding the table…"
        case .notAvailable: trackingMessage = "Tracking unavailable"
        }

        guard !isAnalyzing, Date().timeIntervalSince(lastAnalysis) > 0.5 else { return }
        isAnalyzing = true
        lastAnalysis = Date()
        let pixelBuffer = frame.capturedImage
        let classify = hasPrompt && !userLocked
        let segmenter = self.segmenter
        queue.async {
            let result = try? segmenter.analyze(pixelBuffer: pixelBuffer, classify: classify)
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isAnalyzing = false
                if let result { self.apply(result, classified: classify) }
            }
        }
    }

    private func apply(_ result: ObjectSegmenter.Result, classified: Bool) {
        lastResult = result
        candidates = result.instances.map { instance in
            let rect = viewRect(for: instance.boundingBox, imageSize: result.imageSize)
            let center = viewPoint(for: instance.centroid, imageSize: result.imageSize)
            // Point just below the object's bottom edge: does it hit a horizontal surface?
            let foot = viewPoint(for: CGPoint(x: instance.boundingBox.midX,
                                              y: min(instance.boundingBox.maxY + 0.02, 0.999)),
                                 imageSize: result.imageSize)
            return Candidate(id: instance.index, normalizedBox: instance.boundingBox,
                             viewRect: rect, viewCenter: center,
                             restsOnSurface: hitsHorizontalSurface(at: foot),
                             label: instance.labels.first.map { Self.prettyLabel($0.label) })
        }
        ambiguousIDs = []

        if userLocked, let target = lockedTarget {
            // Follow the tapped object between analyses by best box overlap; never silently
            // switch to another object. While lost, keep the target for re-acquisition.
            let best = candidates.max { iou($0.normalizedBox, target.normalizedBox) < iou($1.normalizedBox, target.normalizedBox) }
            let overlap = best.map { iou($0.normalizedBox, target.normalizedBox) } ?? 0
            let withinGrace = lostSince.map { Date().timeIntervalSince($0) < 1.5 } ?? true
            let threshold: CGFloat = lostSince == nil ? 0.3 : 0.5 // stricter when re-acquiring
            if let best, withinGrace, overlap > threshold {
                selected = best
                lockedTarget = best
                lostSince = nil
                status = .tapped
            } else {
                selected = nil
                if lostSince == nil { lostSince = Date() }
                status = .lost
            }
            return
        }

        if candidates.isEmpty {
            selected = nil
            status = .searching
            return
        }

        if hasPrompt {
            guard classified else { return } // wait for an analysis that includes labels
            let (outcome, _) = matcher.match(prompt: prompt, instances: result.instances)
            switch outcome {
            case .match(let index):
                selected = candidates.first { $0.id == index }
                status = .matched
            case .ambiguous(let ids):
                selected = nil
                ambiguousIDs = ids
                status = .ambiguous
            case .noMatch:
                selected = nil
                status = .noMatch
            }
            return
        }

        // Automatic: prefer an object resting on a horizontal surface, near the centre, not tiny.
        let scored = candidates.map { candidate -> (Candidate, Double) in
            let dx = Double(candidate.normalizedBox.midX - 0.5)
            let dy = Double(candidate.normalizedBox.midY - 0.5)
            let centrality = max(0, 1 - (dx * dx + dy * dy).squareRoot() / 0.7)
            let size = min(1, Double(candidate.normalizedBox.width * candidate.normalizedBox.height) / 0.15)
            let surface = candidate.restsOnSurface ? 1.0 : 0.0
            return (candidate, 0.45 * centrality + 0.35 * surface + 0.2 * size)
        }
        selected = scored.max { $0.1 < $1.1 }?.0
        status = .auto
    }

    // MARK: - User actions

    func tap(at point: CGPoint) {
        guard let result = lastResult else { return }
        let normalized = normalizedPoint(forView: point, imageSize: result.imageSize)
        let id = result.instanceID(at: normalized)
        if let candidate = candidates.first(where: { $0.id == id && id != 0 }) {
            selected = candidate
            lockedTarget = candidate
            lostSince = nil
            userLocked = true
            promptAtLock = prompt
            status = .tapped
            ambiguousIDs = []
        }
    }

    func clearSelection() {
        userLocked = false
        lockedTarget = nil
        lostSince = nil
        selected = nil
        status = .searching
    }

    // MARK: - Geometry (upright image is aspect-filled into the ARView in portrait)

    private func fill(imageSize: CGSize) -> (scale: CGFloat, offset: CGPoint) {
        guard imageSize.width > 0, imageSize.height > 0, viewSize != .zero else { return (1, .zero) }
        let scale = max(viewSize.width / imageSize.width, viewSize.height / imageSize.height)
        let offset = CGPoint(x: (viewSize.width - imageSize.width * scale) / 2,
                             y: (viewSize.height - imageSize.height * scale) / 2)
        return (scale, offset)
    }

    private func viewPoint(for normalized: CGPoint, imageSize: CGSize) -> CGPoint {
        let (scale, offset) = fill(imageSize: imageSize)
        return CGPoint(x: normalized.x * imageSize.width * scale + offset.x,
                       y: normalized.y * imageSize.height * scale + offset.y)
    }

    private func viewRect(for normalized: CGRect, imageSize: CGSize) -> CGRect {
        let a = viewPoint(for: normalized.origin, imageSize: imageSize)
        let b = viewPoint(for: CGPoint(x: normalized.maxX, y: normalized.maxY), imageSize: imageSize)
        return CGRect(x: a.x, y: a.y, width: b.x - a.x, height: b.y - a.y)
    }

    private func normalizedPoint(forView point: CGPoint, imageSize: CGSize) -> CGPoint {
        let (scale, offset) = fill(imageSize: imageSize)
        return CGPoint(x: (point.x - offset.x) / (imageSize.width * scale),
                       y: (point.y - offset.y) / (imageSize.height * scale))
    }

    private func hitsHorizontalSurface(at point: CGPoint) -> Bool {
        guard let arView else { return false }
        if !arView.raycast(from: point, allowing: .existingPlaneGeometry, alignment: .horizontal).isEmpty {
            return true
        }
        return !arView.raycast(from: point, allowing: .estimatedPlane, alignment: .horizontal).isEmpty
    }

    private func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
        let i = inter.width * inter.height
        return i / (a.width * a.height + b.width * b.height - i)
    }

    static func prettyLabel(_ identifier: String) -> String {
        identifier.replacingOccurrences(of: "_", with: " ")
    }
}
