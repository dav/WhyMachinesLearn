import SwiftUI

struct RootView: View {
    @State private var model = TrainerModel()

    var body: some View {
        NavigationStack {
            VStack {
                ControlPanelView(model: model)
                Divider()
                VisualizationHostView(model: model)
            }
            .navigationTitle("Perceptron Viz")
        }
    }
}
