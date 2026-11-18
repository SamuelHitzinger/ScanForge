import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class SurfaceMeshFusionTests: XCTestCase {
    private func plane(z: Float = 0.3, hole: Bool = false, qualified: Bool = true) -> [SurfaceMeshFusion.Sample] {
        var points: [SurfaceMeshFusion.Sample] = []
        for y in -20...20 { for x in -20...20 {
            if hole && abs(x) < 6 && abs(y) < 6 { continue }
            points.append(.init(point: SIMD3(Float(x)*0.002, Float(y)*0.002, z),
                                normal: SIMD3(0,0,-1), qualified: qualified))
        } }
        return points
    }

    func testMeasuredPlaneCreatesSharedTrianglesWithoutClosingUnknownHole() {
        let fusion = SurfaceMeshFusion()
        XCTAssertTrue(fusion.integrate(plane(hole: true), camera: .zero, time: 1))
        XCTAssertEqual(fusion.mesh().triangleCount, 0)
        XCTAssertTrue(fusion.integrate(plane(hole: true), camera: .zero, time: 2))
        let mesh = fusion.mesh()
        XCTAssertGreaterThan(mesh.triangleCount, 100)
        XCTAssertLessThan(mesh.vertices.count, mesh.indices.count)
        for p in mesh.vertices { XCTAssertEqual(p.z, 0.3, accuracy: 0.00001) }
        for i in stride(from: 0, to: mesh.indices.count, by: 3) {
            let p = (mesh.vertices[Int(mesh.indices[i])] + mesh.vertices[Int(mesh.indices[i+1])]
                     + mesh.vertices[Int(mesh.indices[i+2])]) / 3
            XCTAssertFalse(abs(p.x) < 0.008 && abs(p.y) < 0.008)
        }
        XCTAssertTrue(mesh.normals.allSatisfy { $0.z < -0.99 })
    }

    func testRepeatedPixelsAndFramesCannotInventIndependentViews() {
        let fusion = SurfaceMeshFusion()
        XCTAssertTrue(fusion.integrate(plane(), camera: .zero, time: 1))
        XCTAssertFalse(fusion.integrate(plane(), camera: .zero, time: 1))
        XCTAssertTrue(fusion.integrate(plane(), camera: .zero, time: 2))
        XCTAssertFalse(fusion.mesh().states.contains(.yellow))
        XCTAssertTrue(fusion.integrate(plane(), camera: SIMD3(0.3,0,0), time: 3))
        XCTAssertTrue(fusion.integrate(plane(), camera: SIMD3(-0.3,0,0), time: 4))
        XCTAssertTrue(fusion.mesh().states.contains(.green))
    }

    func testNoiseAveragesWhileUnavailableQualityStaysUnknown() {
        let fusion = SurfaceMeshFusion()
        for i in 0..<8 {
            fusion.integrate(plane(z: 0.3 + (i % 2 == 0 ? -0.001 : 0.001), qualified: false), camera: .zero, time: Double(i))
        }
        let mesh = fusion.mesh()
        XCTAssertGreaterThan(mesh.triangleCount, 100)
        XCTAssertTrue(mesh.states.allSatisfy { $0 == .unknown })
        for p in mesh.vertices { XCTAssertEqual(p.z, 0.3, accuracy: 0.0002) }
    }

    func testCapacityAndInvalidInputsAreBounded() {
        var config = SurfaceMeshFusion.Configuration()
        config.maximumVoxels = 200; config.maximumTriangles = 20; config.maximumSamples = 2000
        let fusion = SurfaceMeshFusion(configuration: config)
        XCTAssertFalse(fusion.integrate(plane(), camera: SIMD3(.nan,0,0), time: 1))
        fusion.integrate(plane(), camera: .zero, time: 2)
        fusion.integrate(plane(), camera: .zero, time: 3)
        XCTAssertLessThanOrEqual(fusion.voxelCount, 200)
        XCTAssertLessThanOrEqual(fusion.mesh().triangleCount, 20)
        XCTAssertGreaterThan(fusion.capacityOmissions, 0)
    }

    func testFineCellsPreserveMeasuredTwelveMillimetreRelief() {
        func height(_ x: Float) -> Float { 0.3 + 0.002 * sin(x * 2 * .pi / 0.012) }
        var samples: [SurfaceMeshFusion.Sample] = []
        for y in -30...30 { for x in -40...40 {
            let xx = Float(x)*0.001, slope = 0.002 * 2 * Float.pi / 0.012 * cos(xx * 2 * .pi / 0.012)
            let normal = SIMD3(slope,0,-1) / sqrt(slope*slope+1)
            samples.append(.init(point: SIMD3(xx,Float(y)*0.001,height(xx)), normal: normal, qualified: false))
        } }
        func error(_ spacing: Float) -> Double {
            var config = SurfaceMeshFusion.Configuration(); config.voxelM = spacing
            let volume = SurfaceMeshFusion(configuration: config)
            volume.integrate(samples, camera: .zero, time: 1)
            volume.integrate(samples, camera: .zero, time: 2)
            let mesh = volume.mesh()
            XCTAssertGreaterThan(mesh.triangleCount, 100)
            let squared = mesh.vertices.map { Double(($0.z-height($0.x))*($0.z-height($0.x))) }
            return sqrt(squared.reduce(0,+)/Double(squared.count))
        }
        let fine = error(0.003), coarse = error(0.01)
        XCTAssertLessThan(fine, 0.0006)
        XCTAssertLessThan(fine, coarse*0.6)
    }

    func testFrameToModelDoesNotInventMotionOnAPlane() {
        let fusion = SurfaceMeshFusion()
        fusion.integrate(plane(), camera: .zero, time: 1)
        fusion.integrate(plane(), camera: .zero, time: 2)
        XCTAssertNil(fusion.align(plane(z: 0.302), cameraToMap: .identity))
    }

    func testOppositeFacesOfEightMillimetrePlateSurviveFusion() {
        let fusion = SurfaceMeshFusion()
        let front = plane()
        let back = plane(z: 0.308).map { SurfaceMeshFusion.Sample(point: $0.point, normal: -$0.normal, qualified: true) }
        for i in 0..<2 { fusion.integrate(front, camera: .zero, time: Double(i)) }
        for i in 2..<4 { fusion.integrate(back, camera: SIMD3(0,0,0.6), time: Double(i)) }
        let mesh = fusion.mesh()
        let inner = mesh.vertices.filter { abs($0.x) < 0.02 && abs($0.y) < 0.02 }
        XCTAssertGreaterThan(inner.count, 100)
        XCTAssertTrue(inner.contains { abs($0.z-0.3) < 0.0005 })
        XCTAssertTrue(inner.contains { abs($0.z-0.308) < 0.0005 })
        XCTAssertTrue(inner.allSatisfy { min(abs($0.z-0.3),abs($0.z-0.308)) < 0.0005 })
    }
}
