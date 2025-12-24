import SwiftUI

struct ControlPanelView: View {
    @Bindable var model: TrainerModel

    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                Picker("Mode", selection: $model.mode) {
                    ForEach(TrainerModel.Mode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)

                Picker("Dataset", selection: $model.dataset2D) {
                    ForEach(DatasetKind2D.allCases) { kind in
                        Text(kind.title).tag(kind)
                    }
                }

                Spacer()

                Button(model.isRunning ? "Pause" : "Run", systemImage: model.isRunning ? "pause.fill" : "play.fill") {
                    model.toggleRun()
                }
                .buttonStyle(.borderedProminent)

                Button("Step", systemImage: "forward.frame.fill") {
                    model.stepOnce()
                }
                .buttonStyle(.bordered)

                Button("Reset", systemImage: "arrow.counterclockwise") {
                    model.reset()
                }
                .buttonStyle(.bordered)
            }

            Grid(alignment: .leading) {
                GridRow {
                    Text("Learning rate")
                    Slider(value: $model.learningRate, in: 0.05...2.0)
                    Text(model.learningRate, format: .number.precision(.fractionLength(2)))
                        .monospacedDigit()
                }

                GridRow {
                    Text("Steps/sec")
                    Slider(value: $model.stepsPerSecond, in: 1...60)
                    Text(model.stepsPerSecond, format: .number.precision(.fractionLength(0)))
                        .monospacedDigit()
                }
            }

            HStack {
                Label("Epoch \(model.epoch)", systemImage: "number.circle")
                Text("Index \(model.currentIndex + 1)/\(model.sampleCount)")
                Text("Mistakes this epoch \(model.mistakesThisEpoch)")
                Text("Total updates \(model.totalUpdates)")
                Spacer()
                if let sample = model.lastUpdatedSampleSummary {
                    Text(sample)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .font(.callout)
        }
        .padding()
        .onChange(of: model.stepsPerSecond) { _, _ in
            model.refreshRunLoopIfNeeded()
        }
    }
}
