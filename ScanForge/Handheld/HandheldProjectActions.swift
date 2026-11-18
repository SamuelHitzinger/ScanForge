import SwiftUI

/// Shared by the completion screen and project detail. Upload exists only while this
/// foreground view is active; every acknowledged offset and both IDs survive its lifetime.
struct HandheldProjectActions: View {
    let projectID: UUID
    /// The pass (its recording folder); nil is the latest pass.
    var folder: String? = nil
    @Environment(ProjectStore.self) private var store
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openURL) private var openURL
    @State private var uploader = HandheldUploadModel()
    @State private var config = PCServerConfig.load()
    @State private var showSetup = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let project = store.project(id: projectID), let info = project.pass(folder) {
                Text(project.allPasses.count > 1 || info.passIndex != nil ? "\(info.passTitle) — processed on your PC" : "Handheld — processed on your PC").font(.subheadline)
                if let reason = HandheldInfo.stopText(info.stopReason) { Text(reason).font(.footnote) }
                if let seconds = info.durationS { Text(String(format: "%.1f s · %d frames", seconds, info.frames ?? 0)).font(.caption) }
                if let progress = info.upload, progress.size > 0 {
                    ProgressView(value: min(1, max(0, progress.fraction)))
                    Text("\(ByteCountFormatter.string(fromByteCount: progress.bytesSent, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: progress.size, countStyle: .file)) sent")
                        .font(.caption).monospacedDigit()
                }
                Button("Send to PC") {
                    if let config { uploader.send(projectID: projectID, folder: info.bundleFolder, store: store, config: config) }
                    else { showSetup = true }
                }
                .buttonStyle(.borderedProminent)
                .disabled(uploader.busy || !info.hasRecording || info.pcJobID != nil)
                if info.pcJobID != nil || info.upload?.jobID != nil {
                    Button("Prepare as a new v2 job") {
                        if let config { uploader.sendAsNewV2Job(projectID: projectID, folder: info.bundleFolder, store: store, config: config) }
                        else { showSetup = true }
                    }
                    .disabled(uploader.busy || !info.hasRecording)
                }
                if uploader.busy { Button("Pause upload") { uploader.pause() } }
                if let result = info.resultURL {
                    Button("Open PC result") {
                        openURL(config.map { PCServerClient(config: $0).pairedResultURL(result) } ?? result)
                    }
                }
                ForEach(info.previousPCJobs.indices, id: \.self) { index in
                    if let previous = info.previousPCJobs[index].resultURL {
                        Button("Open previous PC result \(index + 1)") {
                            openURL(config.map { PCServerClient(config: $0).pairedResultURL(previous) } ?? previous)
                        }
                    }
                }
                Button(config == nil ? "Connect PC" : "Change PC connection") { showSetup = true }
                    .font(.footnote).disabled(uploader.busy)
            }
            if !uploader.message.isEmpty { Text(uploader.message).font(.footnote) }
            if let error = uploader.error { Text(error).font(.footnote).foregroundStyle(.red) }
            Text("Keep this screen open while sending. The recording and archive stay on this iPhone until you delete the scan.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .sheet(isPresented: $showSetup) { PCServerSetupView(config: $config) }
        .onChange(of: scenePhase) { _, phase in if phase != .active { uploader.pause() } }
        .onDisappear { uploader.pause() }
    }
}
