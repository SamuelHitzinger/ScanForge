import SwiftUI

struct NewScanSheet: View {
    let onStart: (_ project: ScanProject, _ findFirst: Bool) -> Void

    @Environment(ProjectStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var name = "Scan \(Date().formatted(date: .abbreviated, time: .shortened))"
    @State private var findFirst = true
    @State private var lowTexture = false
    @State private var captureForPC = false
    @State private var error: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("Name") {
                    TextField("Name", text: $name)
                }
                Section {
                    Toggle("Find object first (voice / tap)", isOn: $findFirst)
                    Toggle("Plain or low-texture object", isOn: $lowTexture)
                    Toggle("Also capture for PC (max accuracy)", isOn: $captureForPC)
                } footer: {
                    Text("""
                    Find object: say or type what to scan ("the blue mug") or tap it. ScanForge highlights it and guides you to centre it.
                    Low-texture: uses higher feature sensitivity during reconstruction.
                    Capture for PC: keeps shooting beyond the iPhone's limit. The extra photos are only used when you reconstruct on a PC (Export for PC → RealityScan), which gives the most detailed result.
                    """)
                }
                if let error {
                    Text(error).foregroundStyle(.red)
                }
            }
            .navigationTitle("New scan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Start") { start() }
                        .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
    }

    private func start() {
        let project = ScanProject(name: name.trimmingCharacters(in: .whitespaces), prompt: nil,
                                  lowTexture: lowTexture, captureForPC: captureForPC)
        do {
            try store.create(project)
            onStart(project, findFirst)
        } catch {
            self.error = "Couldn't create project: \(error.localizedDescription)"
        }
    }
}
