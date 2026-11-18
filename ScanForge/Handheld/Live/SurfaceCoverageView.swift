import SceneKit
import SwiftUI

private extension SurfaceCoverageState {
    var color: Color {
        switch self {
        case .unknown: return .gray
        case .red: return .red
        case .yellow: return .yellow
        case .green: return .green
        }
    }
    var label: String {
        switch self {
        case .unknown: return "Needs a sharp view"
        case .red: return "One angle"
        case .yellow: return "More angles needed"
        case .green: return "Good view diversity"
        }
    }
    var rgba: SIMD4<Float> {
        switch self {
        case .unknown: return SIMD4(0.42, 0.47, 0.54, 1)
        case .red: return SIMD4(0.96, 0.23, 0.20, 1)
        case .yellow: return SIMD4(1, 0.72, 0.12, 1)
        case .green: return SIMD4(0.14, 0.80, 0.49, 1)
        }
    }
}

/// GPU-rendered indexed triangles. Empty space stays empty, including holes.
private struct SurfaceMeshScene: UIViewRepresentable {
    let mesh: SurfaceTriangleMesh
    let time: Double?
    var interactive = false
    var wireframe = false

    final class Coordinator {
        let surface = SCNNode()
        let camera = SCNNode()
        var time: Double?
        var revision = -1
        var framed = false
    }
    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = UIColor(red: 0.035, green: 0.045, blue: 0.065, alpha: 1)
        view.scene = SCNScene()
        view.scene?.rootNode.addChildNode(context.coordinator.surface)
        context.coordinator.camera.camera = SCNCamera()
        context.coordinator.camera.camera?.zNear = 0.001
        context.coordinator.camera.camera?.zFar = 100
        view.scene?.rootNode.addChildNode(context.coordinator.camera)
        view.pointOfView = context.coordinator.camera
        let ambient = SCNNode()
        ambient.light = SCNLight(); ambient.light?.type = .ambient
        ambient.light?.intensity = 700
        view.scene?.rootNode.addChildNode(ambient)
        let light = SCNNode()
        light.light = SCNLight(); light.light?.type = .omni; light.light?.intensity = 500
        light.position = SCNVector3(-1, 2, 2)
        context.coordinator.camera.addChildNode(light)
        view.preferredFramesPerSecond = 15
        view.rendersContinuously = false
        view.antialiasingMode = .multisampling2X
        view.allowsCameraControl = interactive
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let owner = context.coordinator
        view.allowsCameraControl = interactive
        owner.surface.geometry?.firstMaterial?.fillMode = wireframe ? .lines : .fill
        guard time != owner.time || mesh.revision != owner.revision else { return }
        owner.time = time; owner.revision = mesh.revision
        guard !mesh.indices.isEmpty else {
            owner.surface.geometry = nil; owner.framed = false
            return
        }
        // Rotate optical coordinates into SceneKit's up/right/back convention.
        let positions = mesh.vertices.map { SIMD3($0.x, -$0.y, -$0.z) }
        let normals = mesh.normals.map { SIMD3($0.x, -$0.y, -$0.z) }
        let colors = mesh.states.map(\.rgba)
        func source<T>(_ array: [T], semantic: SCNGeometrySource.Semantic, components: Int) -> SCNGeometrySource {
            let data = array.withUnsafeBytes { Data($0) }
            return SCNGeometrySource(data: data, semantic: semantic, vectorCount: array.count,
                usesFloatComponents: true, componentsPerVector: components, bytesPerComponent: 4,
                dataOffset: 0, dataStride: MemoryLayout<T>.stride)
        }
        let element = SCNGeometryElement(data: mesh.indices.withUnsafeBytes { Data($0) }, primitiveType: .triangles,
            primitiveCount: mesh.triangleCount, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: [source(positions, semantic: .vertex, components: 3),
            source(normals, semantic: .normal, components: 3), source(colors, semantic: .color, components: 4)], elements: [element])
        let material = SCNMaterial()
        material.diffuse.contents = UIColor.white
        material.lightingModel = .lambert
        material.isDoubleSided = true
        material.fillMode = wireframe ? .lines : .fill
        geometry.materials = [material]
        owner.surface.geometry = geometry
        // The small live map follows its growing extent. In the expanded view,
        // preserve the user's chosen orbit and zoom through subsequent updates.
        if !interactive || !owner.framed {
            var low = positions[0], high = positions[0]
            for p in positions {
                low = SIMD3(min(low.x,p.x), min(low.y,p.y), min(low.z,p.z))
                high = SIMD3(max(high.x,p.x), max(high.y,p.y), max(high.z,p.z))
            }
            let centre = (low + high) * 0.5
            let span = max(0.04, max(high.x-low.x, high.y-low.y, high.z-low.z))
            owner.camera.simdPosition = centre + SIMD3(span * 0.55, span * 0.3, span * 2.0)
            owner.camera.look(at: SCNVector3(centre.x, centre.y, centre.z))
            view.defaultCameraController.target = SCNVector3(centre.x, centre.y, centre.z)
            owner.framed = true
        }
    }
}

struct SurfaceCoverageSummary: View {
    let snapshot: SurfaceCoverageSnapshot
    @State private var expanded = false
    @State private var wireframe = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if snapshot.mesh.triangleCount > 0 {
                Button { expanded = true } label: {
                    SurfaceMeshScene(mesh: snapshot.mesh, time: snapshot.meshTime)
                        .frame(height: 210)
                        .overlay(alignment: .topLeading) {
                            Text(snapshot.tracking ? "Scanned surface" : "Last tracked surface")
                                .font(.caption.weight(.semibold)).padding(8)
                        }
                        .overlay(alignment: .bottomTrailing) {
                            Label("Inspect mesh", systemImage: "arrow.up.left.and.arrow.down.right")
                                .font(.caption).padding(8)
                        }
                }
                .buttonStyle(.plain)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                legend
                if snapshot.meshLimited {
                    Text("Live map is full. Finish this scan and start another pass.")
                        .font(.caption).foregroundStyle(.orange)
                }
                Text("Gaps are unmeasured. Colours show view diversity, not guaranteed reconstruction.")
                    .font(.caption2).foregroundStyle(.secondary)
            } else {
                Text(snapshot.prompt).font(.caption)
                Text(snapshot.tracking ? "Hold a steady view while the first surfaces are measured."
                     : "No surface mesh has been captured yet.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
            if snapshot.mesh.triangleCount > 0 { Text(snapshot.prompt).font(.caption) }
        }
        .sheet(isPresented: $expanded) {
            NavigationStack {
                VStack(spacing: 12) {
                    SurfaceMeshScene(mesh: snapshot.mesh, time: snapshot.meshTime, interactive: true, wireframe: wireframe)
                    Toggle("Show triangle edges", isOn: $wireframe).padding(.horizontal)
                    legend.padding(.horizontal)
                    Text("Drag to rotate · Pinch to zoom").font(.caption).foregroundStyle(.secondary)
                }
                .padding(.bottom)
                .navigationTitle("Scanned surface")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { expanded = false } } }
            }
        }
    }

    private var legend: some View {
        LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)], spacing: 4) {
            ForEach([SurfaceCoverageState.red, .yellow, .green, .unknown], id: \.rawValue) { state in
                Label { Text(state.label) } icon: { Circle().fill(state.color).frame(width: 7, height: 7) }
                    .font(.caption2)
            }
        }
    }
}
