import Foundation

// Minimal scalar equivalents of the Apple SIMD calls used by the production
// geometry. The replay runner uses these only on Linux, where simd is unavailable.
func simd_dot(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }
func simd_length_squared(_ a: SIMD3<Float>) -> Float { simd_dot(a, a) }
func simd_length_squared(_ a: SIMD4<Float>) -> Float { a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w }
func simd_length(_ a: SIMD3<Float>) -> Float { sqrt(simd_length_squared(a)) }
func simd_cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
    SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

struct simd_float4x4 {
    var columns: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
}

struct simd_quatf {
    let vector: SIMD4<Float>
    init(vector: SIMD4<Float>) { self.vector = vector }
    init(angle: Float, axis: SIMD3<Float>) {
        let v = axis * sin(angle / 2)
        vector = SIMD4(v.x, v.y, v.z, cos(angle / 2))
    }
}

struct simd_float3x3 {
    var columns: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
    init(columns: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)) { self.columns = columns }
    init(_ quaternion: simd_quatf) {
        let q = quaternion.vector
        let x = q.x, y = q.y, z = q.z, w = q.w
        columns = (SIMD3(1 - 2 * (y*y + z*z), 2 * (x*y + z*w), 2 * (x*z - y*w)),
                   SIMD3(2 * (x*y - z*w), 1 - 2 * (x*x + z*z), 2 * (y*z + x*w)),
                   SIMD3(2 * (x*z + y*w), 2 * (y*z - x*w), 1 - 2 * (x*x + y*y)))
    }

    subscript(i: Int) -> SIMD3<Float> { i == 0 ? columns.0 : i == 1 ? columns.1 : columns.2 }
    var transpose: Self {
        let (a, b, c) = columns
        return .init(columns: (SIMD3(a.x, b.x, c.x), SIMD3(a.y, b.y, c.y), SIMD3(a.z, b.z, c.z)))
    }
    static func * (a: Self, b: SIMD3<Float>) -> SIMD3<Float> { a[0] * b.x + a[1] * b.y + a[2] * b.z }
    static func * (a: Self, b: Self) -> Self { .init(columns: (a * b[0], a * b[1], a * b[2])) }
}

let matrix_identity_float3x3 = simd_float3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)))
func simd_determinant(_ m: simd_float3x3) -> Float { simd_dot(m[0], simd_cross(m[1], m[2])) }
