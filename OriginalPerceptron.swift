import Foundation

// MARK: - Perceptron (binary, original update rule)
//
// Original Rosenblatt
// Labels y ∈ {+1, -1}
// Predict: sign(w·x + b)
// Update on mistake: w ← w + η * y * x,  b ← b + η * y

struct Sample {
    let x: [Double]
    let y: Int   // +1 or -1
}

struct Perceptron {
    private(set) var weights: [Double]   // includes bias as last element
    let learningRate: Double

    // Feature Count is the number of data points in the vector
    init(featureCount: Int, learningRate: Double = 1.0) {
        precondition(featureCount > 0)

        self.learningRate = learningRate
        
        // weights[0..<featureCount] for features, weights[last] for bias
        self.weights = Array(repeating: 0.0, count: featureCount + 1)
    }

    // Raw score = w·x + b
    func score(_ x: [Double]) -> Double {
        precondition(x.count + 1 == weights.count, "Wrong feature count")
        
        var sum = 0.0
        for i in 0..<x.count {
            sum += weights[i] * x[i]
        }
        sum += weights.last! // bias

        return sum
    }

    // Prediction in {+1, -1}. (Tie goes to +1.)
    func predict(_ x: [Double]) -> Int {
        return score(x) >= 0 ? +1 : -1
    }

    mutating func train(
        samples: [Sample],
        maxEpochs: Int = 100,
        shuffleEachEpoch: Bool = true,
        verbose: Bool = true
    ) -> Int {
        precondition(!samples.isEmpty)

        let featureCount = weights.count - 1

        precondition(samples.allSatisfy { $0.x.count == featureCount && ($0.y == 1 || $0.y == -1) })

        var data = samples
        for epoch in 1...maxEpochs {
            if shuffleEachEpoch { data.shuffle() }

            var mistakes = 0
            for sample in data {
                let yHat = predict(sample.x) // standard ML notation for “ŷ” (y-hat = predicted label)
                if yHat != sample.y {
                    mistakes += 1
                    // w ← w + η * y * x
                    for i in 0..<featureCount {
                        weights[i] += learningRate * Double(sample.y) * sample.x[i]
                    }
                    // b ← b + η * y
                    weights[featureCount] += learningRate * Double(sample.y)
                }
            }

            if verbose {
                print("Epoch \(epoch): mistakes = \(mistakes), weights = \(weights)")
            }
            if mistakes == 0 {
                return epoch
            }
        }
        return maxEpochs
    }

    func accuracy(on samples: [Sample]) -> Double {
        guard !samples.isEmpty else { return 0.0 }
        let correct = samples.reduce(0) { acc, s in
            acc + (predict(s.x) == s.y ? 1 : 0)
        }
        return Double(correct) / Double(samples.count)
    }
}

// MARK: - Example data (linearly separable)
// AND-like in {0,1}²:
// only (1,1) is +1, others are -1

let training: [Sample] = [
    .init(x: [0, 0], y: -1),
    .init(x: [0, 1], y: -1),
    .init(x: [1, 0], y: -1),
    .init(x: [1, 1], y: +1),
]

// Slightly perturbed points near the corners for a simple test set.
let test: [Sample] = [
    .init(x: [0.05, 0.10], y: -1),
    .init(x: [0.10, 0.90], y: -1),
    .init(x: [0.90, 0.10], y: -1),
    .init(x: [0.95, 0.95], y: +1),
    .init(x: [0.80, 0.85], y: +1),
]

var perceptron = Perceptron(featureCount: 2, learningRate: 1.0)

print("Training…")
let epochsUsed = perceptron.train(samples: training, maxEpochs: 50, shuffleEachEpoch: true, verbose: true)

print("\nConverged (or stopped) after \(epochsUsed) epochs")
print("Train accuracy: \(String(format: "%.1f%%", 100 * perceptron.accuracy(on: training)))")
print("Test accuracy:  \(String(format: "%.1f%%", 100 * perceptron.accuracy(on: test)))")

print("\nPredictions on test set:")
for sample in test {
    let yHat = perceptron.predict(sample.x)
    print("x=\(sample.x)  y=\(sample.y)  ŷ=\(yHat)  score=\(String(format: "%.3f", perceptron.score(sample.x)))")
}
