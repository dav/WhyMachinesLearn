import Foundation

struct WeightState: Equatable {
    var weights: [Double]
    var bias: Double
    var lastUpdatedSampleID: UUID?
    var lastWasMistake: Bool

    init(weights: [Double], bias: Double, lastUpdatedSampleID: UUID?, lastWasMistake: Bool) {
        self.weights = weights
        self.bias = bias
        self.lastUpdatedSampleID = lastUpdatedSampleID
        self.lastWasMistake = lastWasMistake
    }

    init(featureCount: Int) {
        self.weights = Array(repeating: 0.0, count: featureCount)
        self.bias = 0.0
        self.lastUpdatedSampleID = nil
        self.lastWasMistake = false
    }
}
