import XCTest
@testable import PerceptronViz

final class PerceptronCoreTests: XCTestCase {
    func testConvergesOnSimpleSeparableData() {
        var model = Perceptron(featureCount: 2, learningRate: 1.0)
        let samples = DatasetFactory.make2DSeparable(countPerClass: 10, seed: 42)

        for _ in 0..<60 {
            var mistakes = 0
            for sample in samples {
                if model.updateIfMistake(x: sample.asFeatureVector, y: sample.label) {
                    mistakes += 1
                }
            }
            if mistakes == 0 { break }
        }

        let correct = samples.filter { model.predictedLabel($0.asFeatureVector) == $0.label }.count
        XCTAssertGreaterThan(Double(correct) / Double(samples.count), 0.9)
    }
}
