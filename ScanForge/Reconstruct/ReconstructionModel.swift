import Foundation
import ModelIO
import Observation
import RealityKit

/// On-device reconstruction with PhotogrammetrySession (iOS supports `.reduced` detail only).
/// Folder input keeps everything Object Capture embedded in the HEICs (LiDAR depth, gravity,
/// bounding box) and lets RealityKit do its own object masking.
///
/// Outputs are built into `Model/_building/` and only replace the previous model after success,
/// so a failed or cancelled rebuild never destroys a working model.
@MainActor
@Observable
final class ReconstructionModel {
    enum Phase: Equatable {
        case idle
        case running
        case cancelling
        case finished
        case failed(String)
        case cancelled
    }

    private(set) var phase: Phase = .idle
    private(set) var progress: Double = 0
    private(set) var stage = "Preparing…"
    private(set) var warnings: [String] = []
    private(set) var objReady = false

    @ObservationIgnored private var session: PhotogrammetrySession?
    /// Incremented per run; callbacks from older runs are ignored.
    @ObservationIgnored private var generation = 0

    var isBusy: Bool { phase == .running || phase == .cancelling }

    func run(paths: ProjectPaths, lowTexture: Bool, includeOBJ: Bool) {
        guard !isBusy else { return }
        generation += 1
        let runID = generation
        phase = .running
        progress = 0
        warnings = []
        objReady = false
        stage = "Loading images…"

        let fm = FileManager.default
        let build = paths.model.appendingPathComponent("_building", isDirectory: true)
        let buildUSDZ = build.appendingPathComponent("model.usdz")
        let buildOBJ = build.appendingPathComponent("OBJ", isDirectory: true)
        do {
            try? fm.removeItem(at: build)
            try fm.createDirectory(at: build, withIntermediateDirectories: true)
            if includeOBJ { try fm.createDirectory(at: buildOBJ, withIntermediateDirectories: true) }
        } catch {
            phase = .failed("Couldn't prepare the output folder: \(error.localizedDescription)")
            return
        }

        var configuration = PhotogrammetrySession.Configuration()
        configuration.checkpointDirectory = paths.checkpoint
        configuration.featureSensitivity = lowTexture ? .high : .normal

        let session: PhotogrammetrySession
        do {
            session = try PhotogrammetrySession(input: paths.images, configuration: configuration)
        } catch {
            try? fm.removeItem(at: build)
            phase = .failed("Couldn't open the captured images: \(error.localizedDescription)")
            return
        }
        self.session = session

        let usdzRequest = PhotogrammetrySession.Request.modelFile(url: buildUSDZ, detail: .reduced, geometry: nil)
        let objRequest = PhotogrammetrySession.Request.modelFile(url: buildOBJ, detail: .reduced, geometry: nil)
        var requests = [usdzRequest]
        if includeOBJ { requests.append(objRequest) }

        Task { [weak self] in
            var usdzDone = false
            var objDone = false
            var sawCancel = false
            var failure: String?

            do {
                try session.process(requests: requests)
                // `outputs` never ends on its own: leave on the terminal events.
                outputLoop: for try await output in session.outputs {
                    guard let self, self.generation == runID else { break outputLoop }
                    switch output {
                    case .inputComplete:
                        self.stage = "Reconstructing…"
                    case .requestProgress(let request, let fraction):
                        if request == usdzRequest { self.progress = fraction }
                    case .requestComplete(let request, _):
                        if request == usdzRequest { usdzDone = true }
                        if request == objRequest { objDone = true }
                    case .requestError(let request, let error):
                        if request == objRequest {
                            self.warnings.append("OBJ export failed (USDZ is unaffected): \(error.localizedDescription)")
                        } else {
                            failure = "Reconstruction failed: \(error.localizedDescription)"
                        }
                    case .invalidSample(let id, let reason):
                        self.warnings.append("Image \(id) not used: \(reason)")
                    case .skippedSample(let id):
                        self.warnings.append("Image \(id) skipped")
                    case .automaticDownsampling:
                        self.warnings.append("Images were downsampled to fit in memory")
                    case .stitchingIncomplete:
                        self.warnings.append("Not all images could be stitched together. The model may have holes. Try another pass with more overlap")
                    case .processingCancelled:
                        sawCancel = true
                        break outputLoop
                    case .processingComplete:
                        break outputLoop
                    default:
                        break
                    }
                }
            } catch {
                failure = failure ?? "Reconstruction failed: \(error.localizedDescription)"
            }

            guard let self, self.generation == runID else { return }
            self.session = nil
            self.complete(paths: paths, build: build, buildUSDZ: buildUSDZ, buildOBJ: buildOBJ,
                          usdzDone: usdzDone, objDone: objDone,
                          cancelled: sawCancel || self.phase == .cancelling, failure: failure)
        }
    }

    /// Requests cancellation. The phase stays `.cancelling` until the native session confirms,
    /// so a new run can't overlap the old one (they share the checkpoint folder).
    func cancel() {
        guard phase == .running else { return }
        phase = .cancelling
        stage = "Cancelling…"
        session?.cancel()
    }

    private func complete(paths: ProjectPaths, build: URL, buildUSDZ: URL, buildOBJ: URL,
                          usdzDone: Bool, objDone: Bool, cancelled: Bool, failure: String?) {
        let fm = FileManager.default
        defer { try? fm.removeItem(at: build) }

        if cancelled {
            phase = .cancelled
            return
        }
        guard usdzDone, fm.fileExists(atPath: buildUSDZ.path) else {
            phase = .failed(failure ?? "Reconstruction finished without producing a model.")
            return
        }
        if let failure { warnings.append(failure) }

        // Promote the new USDZ over the old one. replaceItemAt swaps safely: if it fails the
        // previous model is untouched.
        do {
            try Self.install(buildUSDZ, at: paths.usdz)
        } catch {
            phase = .failed("Couldn't save the model (the previous one, if any, is kept): \(error.localizedDescription)")
            return
        }
        // OBJ is optional: problems become warnings. An OBJ from an older model is removed so
        // the downloads always match the current USDZ.
        if objDone, fm.fileExists(atPath: buildOBJ.path) {
            do {
                try Self.install(buildOBJ, at: paths.objFolder)
                objReady = true
            } catch {
                try? fm.removeItem(at: paths.objFolder)
                warnings.append("OBJ couldn't be saved: \(error.localizedDescription)")
            }
        } else {
            try? fm.removeItem(at: paths.objFolder)
        }
        progress = 1
        phase = .finished
    }

    private static func install(_ newItem: URL, at destination: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: destination.path) {
            _ = try fm.replaceItemAt(destination, withItemAt: newItem)
        } else {
            try fm.moveItem(at: newItem, to: destination)
        }
    }

    /// Axis-aligned size of the model in metres (USD from Object Capture is metres, y-up).
    nonisolated static func modelDimensions(usdz: URL) -> [Float]? {
        let asset = MDLAsset(url: usdz)
        let box = asset.boundingBox
        let size = box.maxBounds - box.minBounds
        guard size.x.isFinite, size.x > 0, size.y > 0, size.z > 0 else { return nil }
        return [size.x, size.y, size.z]
    }
}
