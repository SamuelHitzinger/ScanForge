import QuickLookThumbnailing
import UIKit

enum ThumbnailMaker {
    /// Renders a QuickLook thumbnail of the model and writes it as PNG (fire and forget).
    static func makeThumbnail(for model: URL, to output: URL) {
        let request = QLThumbnailGenerator.Request(fileAt: model, size: CGSize(width: 256, height: 256),
                                                   scale: 2, representationTypes: .thumbnail)
        QLThumbnailGenerator.shared.generateBestRepresentation(for: request) { representation, _ in
            guard let data = representation?.uiImage.pngData() else { return }
            try? data.write(to: output, options: .atomic)
        }
    }
}
