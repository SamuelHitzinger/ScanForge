import AVFoundation
import SwiftUI
import UIKit

/// A separate optical experiment. Never write unregistered ultra-wide photos into
/// a signed RGB-D bundle or label them with the wide camera's intrinsics.
struct MacroDetailView: View {
    let projectID: UUID
    @Environment(\.dismiss) private var dismiss
    @StateObject private var camera = MacroDetailCamera()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                MacroPreview(session: camera.session)
                Text(camera.status).multilineTextAlignment(.center)
                Text("Centre a small detail. Hold still for each photo, then change angle. Photos stay in ScanForge → Macro in Files, separate from the 3D model.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Capture detail") { camera.capture() }
                    .buttonStyle(.borderedProminent).disabled(!camera.ready)
            }
            .padding()
            .navigationTitle("Ultra-wide close-ups")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .onAppear { camera.start(projectID: projectID) }
        .onDisappear { camera.stop() }
        .onChange(of: phase) { _, next in if next != .active { camera.stop(); dismiss() } }
    }
}

private struct MacroPreview: UIViewRepresentable {
    let session: AVCaptureSession
    final class Preview: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    }
    func makeUIView(context: Context) -> Preview {
        let view = Preview()
        if let layer = view.layer as? AVCaptureVideoPreviewLayer {
            layer.session = session
            layer.videoGravity = .resizeAspect
        }
        return view
    }
    func updateUIView(_ view: Preview, context: Context) {}
}

private final class MacroDetailCamera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate {
    let session = AVCaptureSession()
    @Published private(set) var ready = false
    @Published private(set) var status = "Starting ultra-wide camera…"
    private let queue = DispatchQueue(label: "ScanForge.macro")
    private let output = AVCapturePhotoOutput()
    private var folder: URL?
    private var count = 0
    private var busy = false

    private func show(_ message: String, ready: Bool) {
        DispatchQueue.main.async { [self] in self.status = message; self.ready = ready }
    }

    func start(projectID: UUID) {
        queue.async { [self] in
            guard let camera = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: camera), session.canAddInput(input) else {
                show("Ultra-wide camera unavailable.", ready: false)
                return
            }
            session.beginConfiguration()
            session.sessionPreset = .photo
            session.addInput(input)
            guard session.canAddOutput(output) else {
                session.commitConfiguration()
                show("Photo capture unavailable.", ready: false)
                return
            }
            session.addOutput(output)
            output.maxPhotoQualityPrioritization = .quality
            if let largest = camera.activeFormat.supportedMaxPhotoDimensions.max(by: {
                Int64($0.width) * Int64($0.height) < Int64($1.width) * Int64($1.height)
            }) {
                output.maxPhotoDimensions = largest
            }
            if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
                connection.videoRotationAngle = 90
            }
            session.commitConfiguration()
            if (try? camera.lockForConfiguration()) != nil {
                if camera.isAutoFocusRangeRestrictionSupported { camera.autoFocusRangeRestriction = .near }
                if camera.isFocusModeSupported(.continuousAutoFocus) { camera.focusMode = .continuousAutoFocus }
                camera.unlockForConfiguration()
            }
            folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
                .appendingPathComponent("Macro").appendingPathComponent(projectID.uuidString)
                .appendingPathComponent(UUID().uuidString)
            session.startRunning()
            show(session.isRunning ? "Ready" : "Camera could not start.", ready: session.isRunning)
        }
    }

    func capture() {
        queue.async { [self] in
            guard session.isRunning, !busy else { return }
            busy = true
            show("Saving…", ready: false)
            let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
            settings.maxPhotoDimensions = output.maxPhotoDimensions
            settings.photoQualityPrioritization = .quality
            output.capturePhoto(with: settings, delegate: self)
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let data = photo.fileDataRepresentation()
        queue.async { [self] in
            guard let folder, let data, error == nil else {
                show("Could not save this photo. Try again.", ready: true)
                return
            }
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try data.write(to: folder.appendingPathComponent("ultrawide-\(count + 1).jpg"), options: .atomic)
                count += 1
                show("Saved \(count) · \(photo.resolvedSettings.photoDimensions.width) × \(photo.resolvedSettings.photoDimensions.height)", ready: true)
            } catch { show(error.localizedDescription, ready: true) }
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
                     error: Error?) {
        queue.async { [self] in
            busy = false
            if let error { show(error.localizedDescription, ready: true) }
        }
    }

    func stop() { queue.async { [self] in if session.isRunning { session.stopRunning() } } }
}
