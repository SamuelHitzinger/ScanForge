import SwiftUI

struct NewScanSheet: View {
    let onStart: (ScanProject) -> Void
    @Environment(ProjectStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var name = "Scan \(Date().formatted(date: .abbreviated, time: .shortened))"
    @State private var error: String?
    var body: some View {
        NavigationStack {
            Form {
                Section("Name") { TextField("Name", text: $name) }
                Section("Handheld RGB-D") {
                    Text("Record colour, depth and calibration. Move the phone, the rigid object, or both slowly. Your PC prepares reusable segmented observations automatically.")
                }
                if let error { Text(error).foregroundStyle(.red) }
            }
            .navigationTitle("New handheld scan")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Start") { start() }.disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
    }
    private func start() {
        let project = ScanProject(name: name.trimmingCharacters(in: .whitespaces), prompt: nil,
                                  lowTexture: false, captureForPC: false, captureMode: .handheld)
        do { try store.create(project); onStart(project) }
        catch { self.error = "Couldn't create project: \(error.localizedDescription)" }
    }
}
