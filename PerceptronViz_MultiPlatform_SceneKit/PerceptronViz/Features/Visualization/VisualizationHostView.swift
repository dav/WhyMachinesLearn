import SwiftUI

struct VisualizationHostView: View {
    @Bindable var model: TrainerModel

    var body: some View {
        Group {
            switch model.mode {
            case .twoD:
                Perceptron2DView(model: model)
            case .threeD:
                Perceptron3DSceneKitView(model: model)
            }
        }
        .padding()
    }
}
