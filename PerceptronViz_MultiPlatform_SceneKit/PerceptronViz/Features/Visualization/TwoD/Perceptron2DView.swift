import SwiftUI

struct Perceptron2DView: View {
    @Bindable var model: TrainerModel

    var body: some View {
        VStack(alignment: .leading) {
            Text("2D samples + decision boundary")
                .font(.headline)

            Plot2DCanvas(samples: model.samples2D, state: model.currentState2D)
                .frame(maxWidth: .infinity)
                #if !os(macOS)
                    .containerRelativeFrame(.vertical, count: 1, span: 1, spacing: 0)
                #endif
                .clipShape(.rect(cornerRadius: 16))
                .overlay {
                    RoundedRectangle(cornerRadius: 16)
                        .stroke(.quaternary, lineWidth: 1)
                }
        }
    }
}
