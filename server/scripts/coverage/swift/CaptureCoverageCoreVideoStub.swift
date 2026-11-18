/// A tagged RGB buffer stands in for an AVFoundation-owned pixel buffer.
public struct CVPixelBuffer {
    public let width: Int
    public let tag: Int

    public init(width: Int, tag: Int) {
        self.width = width
        self.tag = tag
    }
}

public func CVPixelBufferGetWidth(_ buffer: CVPixelBuffer) -> Int { buffer.width }
