import SwiftUI

@main
struct ScanForgeApp: App {
    @State private var store = ProjectStore()

    var body: some Scene {
        WindowGroup {
            LibraryView()
                .environment(store)
        }
    }
}
