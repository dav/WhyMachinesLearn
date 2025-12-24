import Observation
import Foundation

@MainActor
@Observable
final class TrainerModel {

    enum Mode: String, CaseIterable, Identifiable {
        case twoD
        case threeD

        var id: String { rawValue }

        var title: String {
            switch self {
            case .twoD: "2D"
            case .threeD: "3D"
            }
        }
    }

    var dataset2D: DatasetKind2D = .tiltedLineWithNoise {
        didSet { reset() }
    }

    var mode: Mode = .twoD {
        didSet { reset() }
    }

    var learningRate: Double = 1.0 {
        didSet {
            perceptron2D.learningRate = learningRate
            perceptron3D.learningRate = learningRate
        }
    }

#if os(macOS)
    var stepsPerSecond: Double = 6
#else
    var stepsPerSecond: Double = 12
#endif

    private(set) var isRunning: Bool = false

    private(set) var currentIndex: Int = 0
    private(set) var epoch: Int = 1
    private(set) var mistakesThisEpoch: Int = 0
    private(set) var totalUpdates: Int = 0

    private(set) var samples2D: [Sample2D] = DatasetFactory.make2DSeparable()
    private(set) var samples3D: [Sample3D] = DatasetFactory.make3DTiltedPlaneSeparable()

    private(set) var currentState2D: WeightState = .init(featureCount: 2)
    private(set) var currentState3D: WeightState = .init(featureCount: 3)

    private(set) var lastUpdatedSampleSummary: String? = nil

    var sampleCount: Int {
        switch mode {
        case .twoD: samples2D.count
        case .threeD: samples3D.count
        }
    }

    private var perceptron2D = Perceptron(featureCount: 2, learningRate: 1.0)
    private var perceptron3D = Perceptron(featureCount: 3, learningRate: 1.0)
    private var runTask: Task<Void, Never>? = nil

    init() {
        syncStates()
    }

    func reset(seed2D: UInt64 = 1, seed3D: UInt64 = 2) {
        stop()

        perceptron2D = Perceptron(featureCount: 2, learningRate: learningRate)
        perceptron3D = Perceptron(featureCount: 3, learningRate: learningRate)

        samples2D = {
            switch dataset2D {
            case .diagonalBlobs:
                return DatasetFactory.make2DSeparable(seed: seed2D)

            case .tiltedLineWithNoise:
                return DatasetFactory.make2DTiltedLineSeparable(
                    count: 200,
                    seed: seed2D,
                    margin: 0.02
                )

            case .fourQuadrantSkew:
                return DatasetFactory.make2DFourQuadrantSkew(
                    seed: seed2D,
                    clusterStd: 0.16
                )

            case .ringVsCenter:
                return DatasetFactory.make2DRingVsCenter(seed: seed2D)
            }
        }()

        samples3D = DatasetFactory.make3DTiltedPlaneSeparable(seed: seed3D)

        currentIndex = 0
        epoch = 1
        mistakesThisEpoch = 0
        totalUpdates = 0

        lastUpdatedSampleSummary = nil
        currentState2D = .init(featureCount: 2)
        currentState3D = .init(featureCount: 3)
        syncStates()
    }

    func toggleRun() {
        if isRunning { stop() } else { start() }
    }

    func refreshRunLoopIfNeeded() {
        guard isRunning else { return }
        stop()
        start()
    }

    func start() {
        guard !isRunning else { return }
        isRunning = true

        runTask?.cancel()
        runTask = Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }

            while !Task.isCancelled {
                // Exit quickly if paused (don’t spin)
                let running = await MainActor.run { self.isRunning }
                if !running { break }

                await MainActor.run {
                    self.stepInternal()
                }

                let sps = await MainActor.run { self.stepsPerSecond }
                let interval = Duration.seconds(1.0 / max(1.0, sps))
                try? await Task.sleep(for: interval)
            }
        }
    }

    func stop() {
        isRunning = false
        runTask?.cancel()
        runTask = nil
    }

    func stepOnce() {
        stop()
        stepInternal()
    }

    private func stepInternal() {
        switch mode {
        case .twoD: step2D()
        case .threeD: step3D()
        }
    }

    private func step2D() {
        guard !samples2D.isEmpty else { return }
        let sample = samples2D[currentIndex]
        let wasMistake = perceptron2D.updateIfMistake(x: sample.asFeatureVector, y: sample.label)

        if wasMistake {
            mistakesThisEpoch += 1
            totalUpdates += 1
        }

        currentState2D = WeightState(
            weights: perceptron2D.weights,
            bias: perceptron2D.bias,
            lastUpdatedSampleID: sample.id,
            lastWasMistake: wasMistake
        )

        let x = sample.x
        let y = sample.y
        let label = sample.label

        let xDesc = "x=\(x)" // , format: Double.number.precision(.fractionLength(2)))"
        let yDesc = "y=\(y)" //, format: Double.number.precision(.fractionLength(2)))"
        lastUpdatedSampleSummary = "\(xDesc) \(yDesc) label=\(label) \(wasMistake ? "→ update" : "→ no update")"

        advanceIndexAndEpochIfNeeded(sampleCount: samples2D.count)
    }

    private func step3D() {
        guard !samples3D.isEmpty else { return }
        let sample = samples3D[currentIndex]
        let wasMistake = perceptron3D.updateIfMistake(x: sample.asFeatureVector, y: sample.label)

        if wasMistake {
            mistakesThisEpoch += 1
            totalUpdates += 1
        }

        currentState3D = WeightState(
            weights: perceptron3D.weights,
            bias: perceptron3D.bias,
            lastUpdatedSampleID: sample.id,
            lastWasMistake: wasMistake
        )

        let x = sample.x
        let y = sample.y
        let z = sample.z

        lastUpdatedSampleSummary = "x=\(x) " +
                                   "y=\(y) " +
                                   "z=\(z) " +
                                   "label=\(sample.label) " +
                                   (wasMistake ? "→ update" : "→ no update")

        advanceIndexAndEpochIfNeeded(sampleCount: samples3D.count)
    }

    private func advanceIndexAndEpochIfNeeded(sampleCount: Int) {
        currentIndex += 1
        if currentIndex >= sampleCount {
            currentIndex = 0
            epoch += 1

            if mistakesThisEpoch == 0 { stop() }
            mistakesThisEpoch = 0
        }
    }

    private func syncStates() {
        currentState2D = WeightState(weights: perceptron2D.weights, bias: perceptron2D.bias, lastUpdatedSampleID: nil, lastWasMistake: false)
        currentState3D = WeightState(weights: perceptron3D.weights, bias: perceptron3D.bias, lastUpdatedSampleID: nil, lastWasMistake: false)
    }
}

enum DatasetKind2D: String, CaseIterable, Identifiable {
    case diagonalBlobs
    case tiltedLineWithNoise
    case fourQuadrantSkew
    case ringVsCenter   // not linearly separable (on purpose)

    var id: String { rawValue }

    var title: String {
        switch self {
        case .diagonalBlobs: "Diagonal blobs (easy)"
        case .tiltedLineWithNoise: "Tilted line + noise (natural)"
        case .fourQuadrantSkew: "Four quadrants (harder)"
        case .ringVsCenter: "Ring vs center (not separable)"
        }
    }
}
