import SwiftUI
import SceneKit

struct Perceptron3DSceneKitView: View {
    @Bindable var model: TrainerModel
    @State private var controller = PerceptronSceneController()

    var body: some View {
        VStack(alignment: .leading) {
            Text("3D samples + decision plane (SceneKit)")
                .font(.headline)

            SceneView(
                scene: controller.scene,
                pointOfView: controller.cameraNode,
                options: [.allowsCameraControl]
            )
            .background(.thinMaterial)
            .clipShape(.rect(cornerRadius: 16))
            .overlay {
                RoundedRectangle(cornerRadius: 16)
                    .stroke(.quaternary, lineWidth: 1)
            }
        }
        .task {
            controller.configureIfNeeded(samples: model.samples3D)
            controller.apply(weights: model.currentState3D)
        }
        .onChange(of: model.samples3D) { _, newValue in
            controller.configureIfNeeded(samples: newValue)
            controller.apply(weights: model.currentState3D)
        }
        .onChange(of: model.currentState3D) { _, newValue in
            controller.apply(weights: newValue)
        }
    }
}
