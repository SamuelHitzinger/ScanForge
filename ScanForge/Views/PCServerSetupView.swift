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
                    TextField("Pairing link", text: $link, axis: .vertical)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                    Button("Paste") {
                        if let text = UIPasteboard.general.string { link = text }
                    }
                }
                if let status {
                    Text(status).font(.footnote).foregroundStyle(.red)
                }
                if config != nil {
                    Button("Disconnect", role: .destructive) {
                        PCServerConfig.clear()
                        config = nil
                        dismiss()
                    }
                }
            }
            .navigationTitle(config == nil ? "PC" : "PC · connected")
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
            status = "Not a pairing link (#pair=…)"
            return
        }
        testing = true
        status = nil
        Task {
            do {
                try await PCServerClient(config: parsed).checkConnection()
                parsed.save()
                config = parsed
                testing = false
                dismiss()
            } catch {
                status = "Can't reach PC: \(error.localizedDescription)"
                testing = false
            }
        }
    }
}
