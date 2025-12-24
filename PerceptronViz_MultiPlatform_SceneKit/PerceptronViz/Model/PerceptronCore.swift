import Foundation

struct Perceptron {
    private(set) var weights: [Double]
    private(set) var bias: Double
    var learningRate: Double

    init(featureCount: Int, learningRate: Double = 1.0) {
        precondition(featureCount > 0)
        self.weights = Array(repeating: 0.0, count: featureCount)
        self.bias = 0.0
        self.learningRate = learningRate
    }

    func score(_ features: [Double]) -> Double {
        precondition(features.count == weights.count, "Wrong feature count")
        var total = bias
        for i in 0..<features.count {
            total += weights[i] * features[i]
        }
        return total
    }

    func predictedLabel(_ features: [Double]) -> Int {
        score(features) >= 0 ? 1 : -1
    }

    mutating func updateIfMistake(x features: [Double], y label: Int) -> Bool {
        precondition(label == 1 || label == -1)

        let isMistake = label != predictedLabel(features)
        guard isMistake else { return false }

        let yScalar = Double(label)
        let biasUpdate = learningRate * yScalar // learningRate is how far to nudge, yScalar is the direction

        // w^T x = w0*1 + sum_i(w_i * x_i)
        // aka
        // dot(w, x) = w0*1 + Σ(w_i * x_i), where x0 = 1
        
        // This is multiplying all the weights and the bias by
        
        for i in 0..<weights.count {
            weights[i] += biasUpdate * features[i]
        }
        
        bias += biasUpdate
        return true
    }
}

struct Sample2D: Identifiable {
    let id: UUID
    let x: Double
    let y: Double
    let label: Int

    init(id: UUID = UUID(), x: Double, y: Double, label: Int) {
        precondition(label == 1 || label == -1)
        self.id = id
        self.x = x
        self.y = y
        self.label = label
    }

    var asFeatureVector: [Double] { [x, y] }
}

struct Sample3D: Identifiable, Equatable {
    let id: UUID
    let x: Double
    let y: Double
    let z: Double
    let label: Int

    init(id: UUID = UUID(), x: Double, y: Double, z: Double, label: Int) {
        precondition(label == 1 || label == -1)
        self.id = id
        self.x = x
        self.y = y
        self.z = z
        self.label = label
    }

    var asFeatureVector: [Double] { [x, y, z] }
}

enum DatasetFactory {
    static func make2DSeparable(countPerClass: Int = 30, seed: UInt64 = 1) -> [Sample2D] {
        var rng = SeededGenerator(seed: seed)

        func rand(_ a: Double, _ b: Double) -> Double {
            Double.random(in: a...b, using: &rng)
        }

        var samples: [Sample2D] = []
        for _ in 0..<countPerClass {
            samples.append(.init(x: rand(-1.0, -0.2), y: rand(-1.0, -0.2), label: -1))
        }
        for _ in 0..<countPerClass {
            samples.append(.init(x: rand(0.2, 1.0), y: rand(0.2, 1.0), label: 1))
        }

        samples.shuffle(using: &rng)
        return samples
    }

    static func originalMake2DTiltedLineWithNoise(
        count: Int = 120,
        seed: UInt64 = 10,
        marginStd: Double = 0.08,   // increase for harder/longer learning
        labelFlipRate: Double = 0.00 // 0.02–0.05 makes it *not* perfectly separable
    ) -> [Sample2D] {
        var rng = SeededGenerator(seed: seed)

        // True separator: w·x + b = 0
        // Tilted line so it cuts across all quadrants.
        let w0 = 0.8
        let w1 = -1.0
        let b = 0.05

        func sign(_ v: Double) -> Int { v >= 0 ? 1 : -1 }

        var samples: [Sample2D] = []
        samples.reserveCapacity(count)

        for _ in 0..<count {
            let x = Double.random(in: -1...1, using: &rng)
            let y = Double.random(in: -1...1, using: &rng)

            // Distance-ish to the decision boundary, then add noise.
            let score = w0 * x + w1 * y + b
            let noisyScore = score + gaussian(std: marginStd, rng: &rng)

            var label = sign(noisyScore)

            // Optional label noise to slow down / prevent perfect convergence.
            if Double.random(in: 0...1, using: &rng) < labelFlipRate {
                label *= -1
            }

            samples.append(.init(x: x, y: y, label: label))
        }

        samples.shuffle(using: &rng)
        return samples
    }
    
    static func make2DTiltedLineSeparable(
        count: Int = 120,
        seed: UInt64 = 10,
        margin: Double = 0.10,          // guaranteed geometric margin
        jitterStd: Double = 0.02        // optional tiny positional jitter (kept safe)
    ) -> [Sample2D] {
        var rng = SeededGenerator(seed: seed)

        let w0 = 0.8
        let w1 = -1.0
        let b  = 0.05

        func sign(_ v: Double) -> Int { v >= 0 ? 1 : -1 }
        func score(_ x: Double, _ y: Double) -> Double { w0 * x + w1 * y + b }

        // Normalize w so "margin" is in actual distance units.
        let wNorm = (w0*w0 + w1*w1).squareRoot()
        let marginScore = margin * wNorm

        var samples: [Sample2D] = []
        samples.reserveCapacity(count)

        while samples.count < count {
            var x = Double.random(in: -1...1, using: &rng)
            var y = Double.random(in: -1...1, using: &rng)

            // Optional: small positional noise, but keep it from breaking separability.
            if jitterStd > 0 {
                x += gaussian(std: jitterStd, rng: &rng)
                y += gaussian(std: jitterStd, rng: &rng)
            }

            // If you want to keep everything inside [-1,1], clamp or resample:
            if x < -1 || x > 1 || y < -1 || y > 1 { continue }

            let s = score(x, y)

            // Enforce a margin: reject points too close to the boundary.
            if abs(s) < marginScore { continue }

            let label = sign(s)
            samples.append(.init(x: x, y: y, label: label))
        }

        samples.shuffle(using: &rng)
        return samples
    }

    static func make2DFourQuadrantSkew(
        pointsPerCluster: Int = 25,
        seed: UInt64 = 11,
        clusterStd: Double = 0.14
    ) -> [Sample2D] {
        var rng = SeededGenerator(seed: seed)

        func sampleAround(cx: Double, cy: Double, label: Int) -> [Sample2D] {
            (0..<pointsPerCluster).map { _ in
                let x = cx + gaussian(std: clusterStd, rng: &rng)
                let y = cy + gaussian(std: clusterStd, rng: &rng)
                // Clamp to plot bounds so rendering stays nice
                return Sample2D(x: min(max(x, -1), 1), y: min(max(y, -1), 1), label: label)
            }
        }

        // Label +1 clusters
        var samples: [Sample2D] = []
        samples += sampleAround(cx: 0.55, cy: 0.55, label: 1)   // top-right
        samples += sampleAround(cx: -0.55, cy: -0.10, label: 1) // left-ish / below axis

        // Label -1 clusters
        samples += sampleAround(cx: -0.55, cy: 0.55, label: -1) // top-left
        samples += sampleAround(cx: 0.55, cy: -0.55, label: -1) // bottom-right

        samples.shuffle(using: &rng)
        return samples
    }
    
    static func make2DRingVsCenter(
        count: Int = 140,
        seed: UInt64 = 12,
        innerRadius: Double = 0.35,
        outerRadius: Double = 0.75,
        noise: Double = 0.05
    ) -> [Sample2D] {
        var rng = SeededGenerator(seed: seed)

        func randAngle() -> Double { Double.random(in: 0..<(2 * .pi), using: &rng) }
        func randRadius(_ a: Double, _ b: Double) -> Double { Double.random(in: a...b, using: &rng) }

        var samples: [Sample2D] = []
        samples.reserveCapacity(count)

        for i in 0..<count {
            let isCenter = (i % 2 == 0)
            let r = isCenter ? randRadius(0, innerRadius) : randRadius(innerRadius, outerRadius)
            let t = randAngle()

            let x = r * cos(t) + gaussian(std: noise, rng: &rng)
            let y = r * sin(t) + gaussian(std: noise, rng: &rng)

            let label = isCenter ? 1 : -1
            samples.append(.init(x: min(max(x, -1), 1), y: min(max(y, -1), 1), label: label))
        }

        samples.shuffle(using: &rng)
        return samples
    }
    
    static func make3DSeparableEasy(countPerClass: Int = 40, seed: UInt64 = 2) -> [Sample3D] {
        var rng = SeededGenerator(seed: seed)

        func rand(_ a: Double, _ b: Double) -> Double {
            Double.random(in: a...b, using: &rng)
        }

        var samples: [Sample3D] = []
        for _ in 0..<countPerClass {
            samples.append(.init(x: rand(-1.0, -0.2), y: rand(-1.0, -0.2), z: rand(-1.0, -0.2), label: -1))
        }
        for _ in 0..<countPerClass {
            samples.append(.init(x: rand(0.2, 1.0), y: rand(0.2, 1.0), z: rand(0.2, 1.0), label: 1))
        }

        samples.shuffle(using: &rng)
        return samples
    }
    
    static func make3DTiltedPlaneSeparable(
        count: Int = 120,
        seed: UInt64 = 2,
        margin: Double = 0.12,       // guaranteed geometric margin
        jitterStd: Double = 0.02     // optional tiny positional jitter (kept safe)
    ) -> [Sample3D] {
        var rng = SeededGenerator(seed: seed)

        // A tilted separating plane: w·[x,y,z] + b = 0
        // Pick any nonzero vector; tweak for variety.
        let w0 = 0.7
        let w1 = -1.0
        let w2 = 0.4
        let b  = 0.05

        func sign(_ v: Double) -> Int { v >= 0 ? 1 : -1 }
        func score(_ x: Double, _ y: Double, _ z: Double) -> Double { w0*x + w1*y + w2*z + b }

        // Normalize w so "margin" is in actual distance units.
        let wNorm = (w0*w0 + w1*w1 + w2*w2).squareRoot()
        let marginScore = margin * wNorm

        var samples: [Sample3D] = []
        samples.reserveCapacity(count)

        while samples.count < count {
            var x = Double.random(in: -1...1, using: &rng)
            var y = Double.random(in: -1...1, using: &rng)
            var z = Double.random(in: -1...1, using: &rng)

            // Optional: small positional noise, but keep it from breaking separability.
            if jitterStd > 0 {
                x += gaussian(std: jitterStd, rng: &rng)
                y += gaussian(std: jitterStd, rng: &rng)
                z += gaussian(std: jitterStd, rng: &rng)
            }

            // Keep everything inside [-1, 1]
            if x < -1 || x > 1 || y < -1 || y > 1 || z < -1 || z > 1 { continue }

            let s = score(x, y, z)

            // Enforce a margin: reject points too close to the plane.
            if abs(s) < marginScore { continue }

            let label = sign(s)
            samples.append(.init(x: x, y: y, z: z, label: label))
        }

        samples.shuffle(using: &rng)
        return samples
    }

    
    private static func gaussian(mean: Double = 0, std: Double = 1, rng: inout SeededGenerator) -> Double {
        // Box–Muller
        let u1 = max(Double.random(in: 0...1, using: &rng), 1e-12)
        let u2 = Double.random(in: 0...1, using: &rng)
        let z0 = sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
        return mean + std * z0
    }
}

struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed == 0 ? 0xDEADBEEF : seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
