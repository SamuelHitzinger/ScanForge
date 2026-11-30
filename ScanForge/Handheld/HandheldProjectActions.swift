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
                Text(summary(info)).font(.subheadline).monospacedDigit()
                if let reason = HandheldInfo.stopText(info.stopReason) { Text(reason).font(.footnote).foregroundStyle(.orange) }
                if let progress = info.upload, progress.size > 0, info.pcJobID == nil {
                    ProgressView(value: min(1, max(0, progress.fraction)))
                }
                HStack {
                    Button("Send") {
                        if let config = paired() { uploader.send(projectID: projectID, folder: info.bundleFolder, store: store, config: config) }
                        else { showSetup = true }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(uploader.busy || !info.hasRecording || info.pcJobID != nil)
                    if uploader.busy { Button("Pause") { uploader.pause() }.buttonStyle(.bordered) }
                    if let result = info.resultURL {
                        Button("Result") { open(result) }.buttonStyle(.bordered)
                    }
                    if info.pcJobID != nil || info.upload?.jobID != nil {
                        Button("New job") {
                            if let config = paired() { uploader.sendAsNewV2Job(projectID: projectID, folder: info.bundleFolder, store: store, config: config) }
                            else { showSetup = true }
                        }
                        .buttonStyle(.bordered)
                        .disabled(uploader.busy || !info.hasRecording)
                    }
                }
                ForEach(info.previousPCJobs.indices, id: \.self) { index in
                    if let previous = info.previousPCJobs[index].resultURL {
                        Button("Result \(index + 1)") { open(previous) }.font(.footnote)
                    }
                }
            }
            if !uploader.message.isEmpty { Text(uploader.message).font(.footnote) }
            if let error = uploader.error { Text(error).font(.footnote).foregroundStyle(.red) }
            if uploader.busy { Text("Keep open while sending").font(.caption).foregroundStyle(.secondary) }
        }
        .sheet(isPresented: $showSetup) { PCServerSetupView(config: $config) }
        .onChange(of: scenePhase) { _, phase in if phase != .active { uploader.pause() } }
        .onDisappear { uploader.pause() }
    }

    /// "Pass 2 · flip · 4032×3024 · 41.2 s · 1236 frames"
    private func summary(_ info: HandheldInfo) -> String {
        var parts = [info.passTitle]
        if let seconds = info.durationS { parts.append(String(format: "%.1f s · %d frames", seconds, info.frames ?? 0)) }
        return parts.joined(separator: " · ")
    }

    private func open(_ result: URL) {
        openURL(paired().map { PCServerClient(config: $0).pairedResultURL(result) } ?? result)
    }

    /// The saved pairing, reread when this view has none (it may have been paired elsewhere since it appeared).
    private func paired() -> PCServerConfig? {
        if config == nil { config = PCServerConfig.load() }
        return config
    }
}
