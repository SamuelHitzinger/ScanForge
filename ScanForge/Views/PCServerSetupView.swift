import SwiftUI

/// Paste the pairing link printed by the ScanForge server on the PC, test it, save it.
struct PCServerSetupView: View {
    @Binding var config: PCServerConfig?
    @Environment(\.dismiss) private var dismiss
    @State private var link = ""
    @State private var status: String?
    @State private var testing = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("https://your-pc…ts.net:48765/#pair=…", text: $link, axis: .vertical)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                    Button("Paste") {
                        if let text = UIPasteboard.general.string { link = text }
                    }
                } header: {
                    Text("Pairing link")
                } footer: {
                    Text("Start the ScanForge server on your PC. It shows a pairing link. Your iPhone and PC must both be on your Tailscale network.")
                }
                if let status {
                    Text(status).font(.footnote).foregroundStyle(status.hasPrefix("✓") ? .green : .red)
                }
                if config != nil {
                    Button("Disconnect this PC", role: .destructive) {
                        PCServerConfig.clear()
                        config = nil
                        dismiss()
                    }
                }
            }
            .navigationTitle("Connect your PC")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button(testing ? "Testing…" : "Connect") { connect() }
                        .disabled(testing || link.isEmpty)
                }
            }
        }
    }

    private func connect() {
        guard let parsed = PCServerConfig.parse(link: link) else {
            status = "That isn't a ScanForge pairing link (it should end with #pair=…)."
            return
        }
        testing = true
        status = nil
        Task {
            do {
                try await PCServerClient(config: parsed).checkConnection()
                parsed.save()
                config = parsed
                status = "✓ Connected"
                testing = false
                dismiss()
            } catch {
                status = "Couldn't reach the PC: \(error.localizedDescription)"
                testing = false
            }
        }
    }
}
