import SwiftUI

/// Handheld capture only. Legacy projects never enter a capture flow.
struct ScanFlowView: View {
    let request: ScanFlowRequest
    let onFinish: (UUID?) -> Void
    @Environment(ProjectStore.self) private var store
    var body: some View {
        if let project = store.project(id: request.projectID), project.captureMode == .handheld, project.reference == nil {
            HandheldCaptureView(projectID: project.id, store: store) {
                let current = store.project(id: project.id) ?? project
                if request.isNewProject && current.status == .new && current.handheld == nil {
                    store.delete(current)
                    onFinish(nil)
                } else { onFinish(current.id) }
            }
        } else { Button("Close") { onFinish(nil) } }
    }
}
