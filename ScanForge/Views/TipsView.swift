import SwiftUI

struct TipsView: View {
    var body: some View {
        List {
            Section("Object") {
                tip("checkmark.circle", "Best: matte, textured, rigid objects 5 cm – 2 m.")
                tip("xmark.circle", "Hard: shiny, transparent, very thin or plain single-colour surfaces. Matte scanning spray or masking tape helps.")
                tip("arrow.triangle.2.circlepath", "Flip only rigid objects with enough surface detail. If ScanForge says the object is hard to flip, do extra passes at different heights instead.")
            }
            Section("Setup") {
                tip("sun.max", "Bright, even, diffuse light. Avoid hard shadows and direct sun.")
                tip("square.dashed", "Use a plain, non-reflective table with space to walk all the way around.")
                tip("ruler", "For exact size, place a ruler or an object of known size near (not touching) the item.")
            }
            Section("Capturing") {
                tip("figure.walk", "Walk slowly in a full circle, then repeat lower and higher.")
                tip("rectangle.on.rectangle", "Keep the object large in the frame. Neighbouring photos should overlap a lot (60–80%).")
                tip("hand.raised", "Don't move the object during a pass. Only move it when ScanForge asks you to flip it.")
            }
            Section("Accuracy") {
                tip("iphone", "The iPhone model is simplified (under 50k triangles). Good for previews, AR and most printing.")
                tip("desktopcomputer", "For maximum detail use Export for PC and reconstruct in RealityScan (free) on your PC.")
                tip("checkmark.seal", "Always check two or three real dimensions with calipers. Accuracy depends on the object and lighting, so trust measurements, not claims.")
            }
        }
        .navigationTitle("Scanning tips")
    }

    private func tip(_ icon: String, _ text: String) -> some View {
        Label(text, systemImage: icon)
    }
}
