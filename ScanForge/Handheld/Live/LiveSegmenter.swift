import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

/// Explicit EdgeTAM video memory, one object. No masks ever enter RGBDRecordingWriter.
/// All model/memory mutations run on `queue`; snapshots use a short lock. Busy frames drop.
final class LiveSegmenter {
    enum State { case unavailable, loading, ready, tracking, lost, stopped }
    typealias SeedPrompt = CaptureSeedPrompt
    struct Mask: Sendable {
        let values: [UInt8]
        let width: Int
        let height: Int
        let time: Double
        func contains(x: Double, y: Double) -> Bool {
            guard x >= 0, x < 1, y >= 0, y < 1 else { return false }
            return values[min(height - 1, Int(y * Double(height))) * width + min(width - 1, Int(x * Double(width)))] != 0
        }
        /// A point inside the tracked foreground, even for a hollow/concave object
        /// whose bounding-box centre lies on the background.
        var selectionPoint: CGPoint? {
            guard width > 0, height > 0, values.count == width * height else { return nil }
            var count = 0, xSum = 0.0, ySum = 0.0
            for i in values.indices where values[i] != 0 {
                count += 1; xSum += Double(i % width); ySum += Double(i / width)
            }
            guard count > 0 else { return nil }
            let x = xSum / Double(count), y = ySum / Double(count)
            var nearest = 0, distance = Double.infinity
            for i in values.indices where values[i] != 0 {
                let dx = Double(i % width) - x, dy = Double(i / width) - y
                let d = dx * dx + dy * dy
                if d < distance { distance = d; nearest = i }
            }
            return CGPoint(x: (Double(nearest % width) + 0.5) / Double(width),
                           y: (Double(nearest / width) + 0.5) / Double(height))
        }
    }
    struct FrameResult: Sendable {
        /// Presentation timestamp of the image passed into this inference.
        let time: Double
        /// An attempted inference publishes nil when the segmenter loses its target.
        let mask: Mask?
        let isSeed: Bool
    }
    struct Snapshot {
        var state: State = .unavailable
        var mask: Mask?
        var status = "EdgeTAM not installed — ROI feedback"
        var frames = 0
        var dropped = 0
        var latencyMS = 0.0
        var encoderMS = 0.0
        var propagationMS = 0.0
    }
    private struct Memory { let features: [Float]; let positions: [Float]; let pointer: [Float] }
    private let queue = DispatchQueue(label: "scanforge.live.edgetam", qos: .userInitiated)
    private let gate = DispatchSemaphore(value: 1)
    private let lock = NSLock()
    private var result = Snapshot()
    private var models: [MLModel] = []
    private var anchor: Memory?
    private var recent: [Memory] = []
    private var pointers: [[Float]] = []
    private var temporal: [Float]?
    private var pendingSeed: (prompt: SeedPrompt, frame: LabSeedFrame, onResult: ((FrameResult) -> Void)?)?
    private var lastInputTime = -Double.infinity
    private var lost = false
    private var active = true
    private let context = CIContext(options: [.cacheIntermediates: false])

    init() {
        guard LiveModelStore.installed else { return }
        setStatus("Loading EdgeTAM…", state: .loading)
        Task.detached { [weak self] in
            do {
                let configuration = MLModelConfiguration()
                configuration.computeUnits = .cpuAndGPU
                var loaded: [MLModel] = []
                for name in LiveModelStore.names {
                    loaded.append(try await MLModel.load(contentsOf: LiveModelStore.compiled(name), configuration: configuration))
                }
                let readyModels = loaded
                self?.queue.async { [weak self] in
                    guard let self, self.active else { return }
                    self.models = readyModels
                    self.setStatus("EdgeTAM ready — tap the object", state: .ready)
                    if let seed = self.pendingSeed {
                        self.pendingSeed = nil
                        self.initialize(seed.prompt, frame: seed.frame, onResult: seed.onResult)
                    }
                }
            } catch {
                // An OS update can invalidate a compiled cache. Allow explicit reinstallation.
                let message = error.localizedDescription
                self?.queue.async { [weak self] in
                    guard let self, self.active else { return }
                    try? FileManager.default.removeItem(at: LiveModelStore.root.appendingPathComponent("installed.json"))
                    self.pendingSeed = nil
                    self.setStatus("EdgeTAM unavailable; reinstall from PC: \(message)", state: .unavailable)
                }
            }
        }
    }

    func snapshot() -> Snapshot { lock.lock(); defer { lock.unlock() }; return result }
    private func setStatus(_ text: String, state: State) {
        lock.lock(); result.status = text; result.state = state; lock.unlock()
    }
    func stop() {
        queue.async { [self] in
            active = false; models = []; pendingSeed = nil; anchor = nil; recent = []; pointers = []; temporal = nil
            lock.lock(); result.mask = nil; result.state = .stopped; lock.unlock()
        }
    }

    func seed(_ prompt: SeedPrompt, frame: LabSeedFrame, onResult: ((FrameResult) -> Void)? = nil) {
        guard frame.time.isFinite else { return }
        queue.async { [self] in
            guard active else { return }
            if models.count != 4 {
                if snapshot().state == .loading { pendingSeed = (prompt, frame, onResult) }
                return
            }
            initialize(prompt, frame: frame, onResult: onResult)
        }
    }

    func submit(_ pixelBuffer: CVPixelBuffer, time: Double, onScheduled: (() -> Void)? = nil,
                onResult: ((FrameResult) -> Void)? = nil) {
        guard time.isFinite else { return }
        guard gate.wait(timeout: .now()) == .success else {
            lock.lock(); result.dropped += 1; lock.unlock(); return
        }
        lock.lock()
        let ready = result.state == .tracking && result.mask.map { time > $0.time } == true
        lock.unlock()
        guard ready else { gate.signal(); return }
        onScheduled?()
        // At most one retained camera buffer; inference runs entirely off the capture queue.
        queue.async { [self] in
            defer { gate.signal() }
            guard active, models.count == 4, anchor != nil, !lost, time > lastInputTime else { return }
            lastInputTime = time
            let result = inferFrame(pixelBuffer, time: time, prompt: nil)
            onResult?(result)
        }
    }

    private func initialize(_ prompt: SeedPrompt, frame: LabSeedFrame, onResult: ((FrameResult) -> Void)?) {
        anchor = nil; recent = []; pointers = []; temporal = nil; lost = false
        lastInputTime = frame.time
        lock.lock(); result.mask = nil; result.state = .ready; lock.unlock()
        let result = inferFrame(frame.pixelBuffer, time: frame.time, prompt: prompt)
        onResult?(result)
    }

    private func inferFrame(_ pixelBuffer: CVPixelBuffer, time: Double, prompt: SeedPrompt?) -> FrameResult {
        let mask: Mask? = autoreleasepool {
            do { return try infer(pixelBuffer, time: time, prompt: prompt) }
            catch {
                let operation = prompt == nil ? "EdgeTAM error" : "EdgeTAM seed failed"
                lose("\(operation): \(error.localizedDescription)")
                return nil
            }
        }
        return FrameResult(time: time, mask: mask, isSeed: prompt != nil)
    }
    private func lose(_ message: String) {
        lost = true
        lock.lock(); result.mask = nil; result.state = .lost; result.status = message + " — retake to re-lock"; lock.unlock()
        // Freeze the committed memory. Never propagate a rejected identity into the bank.
    }

    private func infer(_ pixelBuffer: CVPixelBuffer, time: Double, prompt: SeedPrompt?) throws -> Mask? {
        let start = HostClock.now()
        let input = try resized(pixelBuffer)
        let vision = try predict(0, ["image": MLFeatureValue(pixelBuffer: input)])
        let encodedAt = HostClock.now()
        var features: [String: MLFeatureValue] = [:]
        for key in ["high_res_feature_0", "high_res_feature_1"] { features[key] = try value(vision, key) }
        let prediction: MLFeatureProvider
        if let prompt {
            features["initial_vision_features"] = try value(vision, "initial_vision_features")
            let count = prompt.labels.count
            let coords = try tensor([1, count, 2])
            for (index, coordinate) in prompt.coordinates.enumerated() { coords[index] = NSNumber(value: coordinate) }
            let labels = try MLMultiArray(shape: [1, NSNumber(value: count)], dataType: .int32)
            for (index, label) in prompt.labels.enumerated() { labels[index] = NSNumber(value: label) }
            features["point_coords"] = MLFeatureValue(multiArray: coords)
            features["point_labels"] = MLFeatureValue(multiArray: labels)
            prediction = try predict(1, features)
        } else {
            features["raw_vision_features"] = try value(vision, "raw_vision_features")
            for (key, array) in try bank() { features[key] = MLFeatureValue(multiArray: array) }
            prediction = try predict(3, features)
        }
        let maskArray = try array(prediction, "low_res_mask")
        guard maskArray.count == 256 * 256 else { throw LiveModelError.invalid("Unexpected mask shape") }
        var values = [UInt8](repeating: 0, count: maskArray.count)
        var area = 0
        let logits = floats(maskArray)
        for i in values.indices where logits[i] > 0 { values[i] = 1; area += 1 }
        let iou = scalar(try array(prediction, "best_iou"), 0)
        let score = scalar(try array(prediction, "object_score"), 0)
        // Provisional feedback gate, not an identity guarantee or reconstruction mask.
        guard iou.isFinite, score.isFinite, iou >= 0.5, score > 0, area >= 64, area < 58_982 else {
            lose("Segmentation lost"); return nil
        }
        let memory: MLFeatureProvider
        if prompt != nil {
            memory = try predict(2, ["raw_vision_features": try value(vision, "raw_vision_features"),
                                     "high_res_mask": try value(prediction, "high_res_mask"),
                                     "object_score": try value(prediction, "object_score")])
            temporal = floats(try array(memory, "temporal_positions"))
        } else { memory = prediction }
        let entry = Memory(features: floats(try array(memory, "memory_features")), positions: floats(try array(memory, "memory_positions")),
                           pointer: floats(try array(prediction, "object_pointer")))
        guard entry.features.count == 32768, entry.positions.count == 32768, entry.pointer.count == 256,
              temporal?.count == 448 else { throw LiveModelError.invalid("Unexpected memory tensor shape") }
        if prompt != nil { anchor = entry }
        else {
            recent.append(entry); if recent.count > 6 { recent.removeFirst() }
            pointers.insert(entry.pointer, at: 0); if pointers.count > 15 { pointers.removeLast() }
        }
        let end = HostClock.now()
        let mask = Mask(values: values, width: 256, height: 256, time: time)
        lock.lock()
        result.mask = mask
        result.state = .tracking
        result.status = "EdgeTAM feedback only"
        result.frames += 1
        result.encoderMS = (encodedAt - start) * 1000
        result.propagationMS = (end - encodedAt) * 1000
        result.latencyMS = (end - start) * 1000
        lock.unlock()
        return mask
    }

    private func bank() throws -> [String: MLMultiArray] {
        guard let anchor, let temporal else { throw LiveModelError.invalid("No seed memory") }
        let spatial = try tensor([1, 7, 512, 64]), positions = try tensor([1, 7, 512, 64])
        let ptr = try tensor([1, 16, 256]), bias = try tensor([1, 1, 1, 3648], fill: -10_000)
        let rotary = try tensor([1, 1792])
        var entries: [(Int, Memory)] = [(0, anchor)]
        for (i, memory) in recent.enumerated() { entries.append((7 - recent.count + i, memory)) }
        for (slot, entry) in entries {
            copy(entry.features, into: spatial, offset: slot * 32768)
            for i in 0..<32768 {
                let v = entry.positions[i] + temporal[(6 - slot) * 64 + i % 64]
                put(positions, slot * 32768 + i, v)
            }
            for i in 0..<512 { put(bias, slot * 512 + i, 0) }
            for i in 0..<256 { put(rotary, slot * 256 + i, 1) }
        }
        for (slot, pointer) in ([anchor.pointer] + pointers).enumerated() {
            copy(pointer, into: ptr, offset: slot * 256)
            for i in 0..<4 { put(bias, 3584 + slot * 4 + i, 0) }
        }
        return ["spatial_bank": spatial, "spatial_positions": positions, "pointer_bank": ptr,
                "attention_bias": bias, "rotary_weight": rotary]
    }

    private func predict(_ index: Int, _ features: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        try models[index].prediction(from: MLDictionaryFeatureProvider(dictionary: features))
    }
    private func value(_ provider: MLFeatureProvider, _ key: String) throws -> MLFeatureValue {
        guard let value = provider.featureValue(for: key) else { throw LiveModelError.invalid("Missing model output: " + key) }
        return value
    }
    private func array(_ provider: MLFeatureProvider, _ key: String) throws -> MLMultiArray {
        guard let array = try value(provider, key).multiArrayValue else { throw LiveModelError.invalid("Invalid tensor: " + key) }
        return array
    }
    private func tensor(_ shape: [Int], fill: Float = 0) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        let p = a.dataPointer.assumingMemoryBound(to: UInt16.self)
        p.update(repeating: Float16(fill).bitPattern, count: a.count)
        return a
    }
    /// Output tensors may have padded strides; Core ML's logical linear subscript handles it.
    private func scalar(_ a: MLMultiArray, _ index: Int) -> Float {
        guard index >= 0, index < a.count else { return .nan }
        return a[index].floatValue
    }
    private func put(_ a: MLMultiArray, _ index: Int, _ value: Float) {
        a.dataPointer.assumingMemoryBound(to: UInt16.self)[index] = Float16(value).bitPattern
    }
    private func copy(_ src: [Float], into dst: MLMultiArray, offset: Int) {
        for i in src.indices { put(dst, offset + i, src[i]) }
    }
    private func floats(_ a: MLMultiArray) -> [Float] {
        var stride = 1, contiguous = true
        for dimension in a.shape.indices.reversed() {
            if a.shape[dimension].intValue > 1 && a.strides[dimension].intValue != stride { contiguous = false }
            stride *= a.shape[dimension].intValue
        }
        if contiguous && a.dataType == .float16 {
            let p = a.dataPointer.assumingMemoryBound(to: UInt16.self)
            return (0..<a.count).map { Float(Float16(bitPattern: p[$0])) }
        }
        return (0..<a.count).map { a[$0].floatValue }
    }
    private func resized(_ source: CVPixelBuffer) throws -> CVPixelBuffer {
        var out: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, 1024, 1024, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out) == kCVReturnSuccess,
              let output = out else { throw LiveModelError.invalid("Cannot allocate model image") }
        let image = CIImage(cvPixelBuffer: source)
        let scaled = image.transformed(by: CGAffineTransform(scaleX: 1024 / image.extent.width, y: 1024 / image.extent.height))
        context.render(scaled, to: output, bounds: CGRect(x: 0, y: 0, width: 1024, height: 1024), colorSpace: CGColorSpaceCreateDeviceRGB())
        return output
    }
}
