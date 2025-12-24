import SceneKit
import SwiftUI

@MainActor
struct PerceptronSceneController {
    let scene: SCNScene
    let cameraNode: SCNNode

    private var isConfigured: Bool = false

    private var pointNodesByID: [UUID: SCNNode] = [:]
    private var planeNode: SCNNode? = nil
    private var gridNode: SCNNode? = nil

    init() {
        scene = SCNScene()

        cameraNode = SCNNode()
        cameraNode.camera = SCNCamera()
        cameraNode.position = SCNVector3(2.6, 1.9, 2.6)
        cameraNode.look(at: SCNVector3(0, 0, 0))
        scene.rootNode.addChildNode(cameraNode)

        let light = SCNLight()
        light.type = .directional
        light.intensity = 1100

        let lightNode = SCNNode()
        lightNode.light = light
        lightNode.eulerAngles = SCNVector3(-Float.pi / 3, Float.pi / 4, 0)
        scene.rootNode.addChildNode(lightNode)

        let ambient = SCNLight()
        ambient.type = .ambient
        ambient.intensity = 250

        let ambientNode = SCNNode()
        ambientNode.light = ambient
        scene.rootNode.addChildNode(ambientNode)
    }

    mutating func configureIfNeeded(samples: [Sample3D]) {
        if isConfigured {
            let currentIDs = Set(pointNodesByID.keys)
            let newIDs = Set(samples.map(\.id))
            if currentIDs == newIDs { return }

            for node in pointNodesByID.values { node.removeFromParentNode() }
            pointNodesByID.removeAll()
            planeNode?.removeFromParentNode()
            planeNode = nil
            gridNode?.removeFromParentNode()
            gridNode = nil
        }

        addReferenceCube()
        addPoints(samples: samples)
        addDecisionPlane()
        isConfigured = true
    }

    mutating func apply(weights state: WeightState) {
        // ... highlight code ...

        guard let planeNode else { return }
        let w = state.weights
        guard w.count == 3 else { return }

        let normal = normalize(SCNVector3(Float(w[0]), Float(w[1]), Float(w[2])))
        let d = Float(state.bias)

        // Ensure we’re multiplying Floats (this is what fixes your error)
        let nx = Float(normal.x)
        let ny = Float(normal.y)
        let nz = Float(normal.z)

        let x0 = SCNVector3(-d * nx, -d * ny, -d * nz)
        planeNode.position = x0

        let from = SCNVector3(0, 0, 1)
        let axis = cross(from, normal)
        let axisLen = Float(length(axis))   // make sure this is Float

        if axisLen < 1e-5 {
            let dotVal = dot(from, normal)
            planeNode.rotation = dotVal < 0 ? SCNVector4(1, 0, 0, Float.pi) : SCNVector4(0, 0, 1, 0)
        } else {
            let angle = acos(clamp(dot(from, normal), -1, 1))
            let x = Float(axis.x)
            let y = Float(axis.y)
            let z = Float(axis.z)

            let unitAxis = SCNVector3(x / axisLen, y / axisLen, z / axisLen)
            planeNode.rotation = SCNVector4(unitAxis.x, unitAxis.y, unitAxis.z, CGFloat(angle))
        }
    }

    private mutating func addReferenceCube() {
        let size: CGFloat = 2.0
        let box = SCNBox(width: size, height: size, length: size, chamferRadius: 0)

        let wireMaterial = SCNMaterial()
        wireMaterial.diffuse.contents = PlatformColor.wireframe
        wireMaterial.lightingModel = .constant
        wireMaterial.isDoubleSided = true
        wireMaterial.fillMode = .lines
        box.materials = [wireMaterial]

        let boxNode = SCNNode(geometry: box)
        scene.rootNode.addChildNode(boxNode)

        let grid = makeGrid(size: 2.0, divisions: 10)
        gridNode = grid
        scene.rootNode.addChildNode(grid)
    }

    private mutating func addPoints(samples: [Sample3D]) {
        for sample in samples {
            let sphere = SCNSphere(radius: 0.03)
            sphere.segmentCount = 16

            let material = SCNMaterial()
            material.diffuse.contents = (sample.label == 1) ? PlatformColor.positive : PlatformColor.negative
            material.specular.contents = PlatformColor.specular
            material.emission.contents = PlatformColor.clear
            sphere.materials = [material]

            let node = SCNNode(geometry: sphere)
            node.position = SCNVector3(Float(sample.x), Float(sample.y), Float(sample.z))
            scene.rootNode.addChildNode(node)

            pointNodesByID[sample.id] = node
        }
    }

    private mutating func addDecisionPlane() {
        let plane = SCNPlane(width: 3.0, height: 3.0)

        let material = SCNMaterial()
        material.diffuse.contents = PlatformColor.plane
        material.isDoubleSided = true
        material.transparency = 0.35
        material.lightingModel = .physicallyBased
        plane.materials = [material]

        let node = SCNNode(geometry: plane)
        scene.rootNode.addChildNode(node)
        planeNode = node
    }

    private func makeGrid(size: Float, divisions: Int) -> SCNNode {
        let node = SCNNode()
        let half = size / 2

        let material = SCNMaterial()
        material.diffuse.contents = PlatformColor.grid
        material.lightingModel = .constant

        let lineRadius: CGFloat = 0.0015

        for i in 0...divisions {
            let t = Float(i) / Float(divisions)
            let x = -half + t * size

            let line1 = SCNCylinder(radius: lineRadius, height: CGFloat(size))
            line1.materials = [material]
            let lineNode1 = SCNNode(geometry: line1)
            lineNode1.position = SCNVector3(x, -1, 0)
            lineNode1.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
            node.addChildNode(lineNode1)

            let z = -half + t * size
            let line2 = SCNCylinder(radius: lineRadius, height: CGFloat(size))
            line2.materials = [material]
            let lineNode2 = SCNNode(geometry: line2)
            lineNode2.position = SCNVector3(0, -1, z)
            lineNode2.eulerAngles = SCNVector3(0, 0, Float.pi / 2)
            node.addChildNode(lineNode2)
        }

        return node
    }

    private func dot(_ a: SCNVector3, _ b: SCNVector3) -> Float {
        let ax = a.x
        let bx = b.x
        let ay = a.y
        let by = b.y
        let az = a.z
        let bz = b.z

        return Float((ax * bx) + (ay * by) + (az * bz))
    }

    private func cross(_ a: SCNVector3, _ b: SCNVector3) -> SCNVector3 {
        SCNVector3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
    }
    
    private func length(_ v: SCNVector3) -> Float {
        let x = v.x
        let y = v.y
        let z = v.z
        let sum = x * x + y * y + z * z
        return Float(sqrt(sum))
    }
    
    private func normalize(_ v: SCNVector3) -> SCNVector3 {
        let len = max(length(v), 1e-6)
        let x = Float(v.x)
        let y = Float(v.y)
        let z = Float(v.z)
        return SCNVector3(x/len, y/len, z/len)
    }
    
    private func clamp(_ x: Float, _ a: Float, _ b: Float) -> Float { min(max(x, a), b)
    }
}

enum PlatformColor {
#if os(macOS)
    static let positive = NSColor.systemBlue
    static let negative = NSColor.systemGray
    static let plane = NSColor.labelColor
    static let wireframe = NSColor.quaternaryLabelColor
    static let grid = NSColor.quaternaryLabelColor
    static let specular = NSColor.white
    static let clear = NSColor.clear
    static let primaryEmphasis = NSColor.systemYellow
#else
    static let positive = UIColor.tintColor
    static let negative = UIColor.systemGray
    static let plane = UIColor.label
    static let wireframe = UIColor.quaternaryLabel
    static let grid = UIColor.quaternaryLabel
    static let specular = UIColor.white
    static let clear = UIColor.clear
    static let primaryEmphasis = UIColor.systemYellow
#endif
}
