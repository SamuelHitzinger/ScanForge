import SwiftUI

@main
struct ScanForgeApp: App {
    @State private var store = ProjectStore()
    @State private var references = ReferenceBatchModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            LibraryView()
                .environment(store)
                .environment(references)
                .task { references.resume(store: store) }
                .onChange(of: scenePhase) { _, phase in
                    if phase == .active { references.resume(store: store) }
                    else { references.pause() }
                }
        }
    }
}
