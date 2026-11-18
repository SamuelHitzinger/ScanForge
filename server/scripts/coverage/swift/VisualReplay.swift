import Foundation

@main
struct VisualReplay {
    static func main() throws {
        guard CommandLine.arguments.count == 2 else { throw NSError(domain: "usage", code: 1) }
        let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let data = try Data(contentsOf: root.appendingPathComponent("images.json"))
        let rows = try JSONSerialization.jsonObject(with: data) as! [[String: Any]]
        var previous: (Int, VisualFeatureTracking.Pyramid, [VisualFeatureTracking.Feature])?
        for row in rows {
            let id = (row["id"] as! NSNumber).intValue
            let w = (row["width"] as! NSNumber).intValue, h = (row["height"] as! NSNumber).intValue
            let bytes = try Data(contentsOf: root.appendingPathComponent(row["file"] as! String))
            guard let image = VisualFeatureTracking.Image(width: w, height: h, pixels: bytes.map { Float($0) }) else {
                throw NSError(domain: "invalid_image", code: id)
            }
            let start = Date.timeIntervalSinceReferenceDate
            let pyramid = VisualFeatureTracking.Pyramid(image)
            let features = VisualFeatureTracking.detect(image, maximum: 200)
            var output: [String: Any] = ["id": id, "features": features.count]
            if let previous {
                let tracks = VisualFeatureTracking.track(previous.2.map(\.point), from: previous.1, to: pyramid)
                output["previous_id"] = previous.0
                output["tracks"] = tracks.map { track -> [String: Any] in
                    let from = previous.2[track.index].point
                    return ["from": [from.x, from.y], "to": [track.point.x, track.point.y],
                            "fb_error": track.forwardBackwardError, "photo_error": track.photometricError]
                }
            }
            output["elapsed_ms"] = (Date.timeIntervalSinceReferenceDate - start) * 1000
            let out = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
            print(String(decoding: out, as: UTF8.self))
            previous = (id, pyramid, features)
        }
    }
}
