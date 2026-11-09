import SwiftUI

struct TipsView: View {
    var body: some View {
        List {
            Section("Object") {
                tip("checkmark.circle", "Matte, textured, rigid objects are easier to reconstruct. Handheld guidance targets objects roughly 5–30 cm across.")
                tip("xmark.circle", "Hard: shiny, transparent, very thin or plain single-colour surfaces. Matte scanning spray or masking tape helps.")
            }
            Section("Setup") {
                tip("sun.max", "Bright, even, diffuse light. Avoid hard shadows and direct sun.")
                tip("square.dashed", "Use a non-reflective background and keep the target clearly visible.")
                tip("ruler", "Keep a measured reference nearby and check the final model against real dimensions.")
            }
            Section("Handheld — processed on your PC") {
                tip("hand.draw", "Move the phone, the rigid object, or both slowly. Keep the target visible and show distinctive features from overlapping views.")
                tip("arrow.triangle.2.circlepath", "In the stationary-object workflow, stop and start a new pass before repositioning or flipping the object. Linking passes does not align them automatically.")
                tip("viewfinder", "Live segmentation, depth and coverage directions are guidance. They do not certify the final reconstruction's poses or completeness.")
            }
            Section("Accuracy") {
                tip("iphone", "v2 prepares reviewed segmented frames and camera-frame depth points. Shared object poses and a reconstructed surface are not produced.")
                tip("desktopcomputer", "Inspect alignment and missing surfaces in the PC result. A completed job or a smooth model does not establish geometric accuracy.")
                tip("checkmark.seal", "Always check two or three real dimensions with calipers. Accuracy depends on the object and lighting, so trust measurements, not claims.")
            }
        }
        .navigationTitle("Scanning tips")
    }

    private func tip(_ icon: String, _ text: String) -> some View {
        Label(text, systemImage: icon)
    }
}
