import Observation
import RealityKit
import SwiftUI

/// Owns the ObjectCaptureSession for one project and mirrors its state for the UI.
/// Uses the session's `…Updates` async sequences so it works regardless of how the SDK
/// exposes observation.
@MainActor
@Observable
final class CaptureModel {
    private(set) var session: ObjectCaptureSession?
    private(set) var state: ObjectCaptureSession.CaptureState = .initializing
    private(set) var feedback: Set<ObjectCaptureSession.Feedback> = []
    private(set) var shotsTaken = 0
    private(set) var passCompleted = false
    private(set) var passNumber = 1
    private(set) var flips = 0
    private(set) var tracking: ObjectCaptureSession.Tracking?
    private(set) var finishRequested = false

    @ObservationIgnored private var observers: [Task<Void, Never>] = []

    var maxOnDeviceImages: Int { session?.maximumNumberOfInputImages ?? 0 }

    func start(imagesDirectory: URL, checkpointDirectory: URL, overCapture: Bool) {
        guard session == nil else { return }
        let session = ObjectCaptureSession()
        var configuration = ObjectCaptureSession.Configuration()
        configuration.checkpointDirectory = checkpointDirectory
        configuration.isOverCaptureEnabled = overCapture
        session.start(imagesDirectory: imagesDirectory, configuration: configuration)
        self.session = session
        observe(session)
    }

    private func observe(_ session: ObjectCaptureSession) {
        observers.append(Task { [weak self] in
            for await value in session.stateUpdates {
                guard let self else { return }
                self.state = value
            }
        })
        observers.append(Task { [weak self] in
            for await value in session.feedbackUpdates {
                guard let self else { return }
                self.feedback = value
            }
        })
        observers.append(Task { [weak self] in
            for await value in session.numberOfShotsTakenUpdates {
                guard let self else { return }
                self.shotsTaken = value
            }
        })
        observers.append(Task { [weak self] in
            for await value in session.userCompletedScanPassUpdates {
                guard let self else { return }
                self.passCompleted = value
            }
        })
        observers.append(Task { [weak self] in
            for await value in session.cameraTrackingUpdates {
                guard let self else { return }
                self.tracking = value
            }
        })
        // The update streams only deliver *changes*, and on device (iOS 26) the switch to
        // `.ready` was never delivered, leaving the UI stuck on "Starting…". Also read the
        // session's current values a few times per second; this is cheap and can't miss.
        observers.append(Task { [weak self] in
            while !Task.isCancelled {
                guard let self, let current = self.session else { return }
                self.sync(from: current)
                try? await Task.sleep(for: .milliseconds(250))
            }
        })
    }

    private func sync(from session: ObjectCaptureSession) {
        if session.state != state { state = session.state }
        if session.feedback != feedback { feedback = session.feedback }
        if session.numberOfShotsTaken != shotsTaken { shotsTaken = session.numberOfShotsTaken }
        if session.userCompletedScanPass != passCompleted { passCompleted = session.userCompletedScanPass }
    }

    // MARK: - Actions

    func startDetecting() { _ = session?.startDetecting() }
    func startCapturing() { session?.startCapturing() }
    func resetDetection() { _ = session?.resetDetection() }
    func cancel() { session?.cancel() }

    /// Stops auto-capture while the user decides / flips the object.
    func pause() {
        guard let session, !session.isPaused else { return }
        session.pause()
    }

    func resume() {
        guard let session, session.isPaused else { return }
        session.resume()
    }

    /// Another orbit at a different height, object left in place.
    func anotherPass() {
        session?.beginNewScanPass()
        resume()
        passNumber += 1
        passCompleted = false
    }

    /// Call only AFTER the user has physically flipped the object (session paused meanwhile).
    /// The session returns to `.ready` so the box is detected again on the new orientation.
    func flipDone() {
        session?.beginNewScanPassAfterFlip()
        resume()
        passNumber += 1
        flips += 1
        passCompleted = false
    }

    func finishCapture() {
        finishRequested = true
        resume()
        session?.finish()
    }

    var canFlip: Bool { !feedback.contains(.objectNotFlippable) }

    /// Releases the session (and the camera). Must happen before reconstruction starts.
    func tearDown() {
        observers.forEach { $0.cancel() }
        observers.removeAll()
        session = nil
    }

    // MARK: - Text

    var feedbackMessages: [String] {
        feedback.compactMap { item -> String? in
            switch item {
            case .objectTooClose: return "Move back a little"
            case .objectTooFar: return "Move closer to the object"
            case .movingTooFast: return "Slow down"
            case .environmentLowLight: return "More light will improve quality"
            case .environmentTooDark: return "Too dark to continue. Add light"
            case .outOfFieldOfView: return "Point the camera back at the object"
            case .objectNotFlippable: return "This object is hard to flip. Do extra passes at different heights instead"
            case .overCapturing: return "Extra images are only used for PC/Mac processing"
            case .objectNotDetected: return "Couldn't detect the object. Adjust the box manually"
            @unknown default: return nil
            }
        }
        .sorted()
    }
}
