import Foundation

/// Axial depth for rectified image coordinates. The two images have separate
/// pinhole grids, but same-frame registered rear depth shares the RGB optical axes.
struct StationaryImageDepth {
    let width: Int
    let height: Int
    let packedDepth: Data
    let rgb: StationaryVisualTracker.Camera
    let depth: StationaryVisualTracker.Camera
    let lens: CalibratedDistance.Lens?
    let poseRangeM: ClosedRange<Double>
    let maximumDepthSpanM: Double?

    init?(width: Int, height: Int, packedDepth: Data, rgb: StationaryVisualTracker.Camera,
          depth: StationaryVisualTracker.Camera, lens: CalibratedDistance.Lens?,
          poseRangeM: ClosedRange<Double> = 0.1...StationaryVisualTracker.maxPoseDepthM,
          maximumDepthSpanM: Double? = nil) {
        guard (2...4096).contains(width), (2...4096).contains(height), packedDepth.count == width*height*4,
              rgb.valid, depth.valid, abs(rgb.skew) < 1e-9, abs(depth.skew) < 1e-9,
              poseRangeM.lowerBound.isFinite, poseRangeM.upperBound.isFinite,
              poseRangeM.lowerBound > 0, poseRangeM.upperBound > poseRangeM.lowerBound,
              maximumDepthSpanM.map({ $0.isFinite && $0 > 0 }) ?? true else { return nil }
        self.width = width
        self.height = height
        self.packedDepth = packedDepth
        self.rgb = rgb
        self.depth = depth
        self.lens = lens
        self.poseRangeM = poseRangeM
        self.maximumDepthSpanM = maximumDepthSpanM
    }

    var hasCoverageDepth: Bool {
        packedDepth.withUnsafeBytes { raw in
            var count = 0
            for offset in stride(from: 0, to: raw.count, by: 4) {
                let bits = raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
                let z = Float(bitPattern: UInt32(littleEndian: bits))
                if z > 0.1, z <= SurfaceCoveragePolicy.maxDepthM { count += 1 }
                if count >= 90 { return true }
            }
            return false
        }
    }

    func axial(at pixel: SIMD2<Double>) -> Double? {
        let rx = (pixel.x-rgb.cx)/rgb.fx, ry = (pixel.y-rgb.cy)/rgb.fy
        let rectified = (depth.fx*rx+depth.cx, depth.fy*ry+depth.cy)
        let p = lens?.map(rectified.0, rectified.1, width: width, height: height, inverse: false) ?? rectified
        guard p.0 >= 0, p.0 < Double(width-1), p.1 >= 0, p.1 < Double(height-1) else { return nil }
        let x = Int(p.0), y = Int(p.1), u = p.0-Double(x), v = p.1-Double(y)
        let z: SIMD4<Double> = packedDepth.withUnsafeBytes { raw in
            func get(_ i: Int) -> Double {
                let bits = raw.loadUnaligned(fromByteOffset: 4*i, as: UInt32.self)
                return Double(Float(bitPattern: UInt32(littleEndian: bits)))
            }
            let i = y*width+x
            return SIMD4(get(i), get(i+1), get(i+width), get(i+width+1))
        }
        let low = min(z[0], z[1], z[2], z[3]), high = max(z[0], z[1], z[2], z[3])
        for i in 0..<4 where !z[i].isFinite { return nil }
        let sameSurface = maximumDepthSpanM.map { high - low <= $0 } ?? (high - low < max(0.009, 0.018 * z[0]))
        guard low > poseRangeM.lowerBound, high <= poseRangeM.upperBound, sameSurface else { return nil }
        let inverse = (1-u)*(1-v)/z[0] + u*(1-v)/z[1] + (1-u)*v/z[2] + u*v/z[3]
        return 1/inverse
    }
}
