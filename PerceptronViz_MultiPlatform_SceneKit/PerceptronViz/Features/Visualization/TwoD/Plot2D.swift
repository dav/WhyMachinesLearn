import SwiftUI

struct Plot2D: View {
    let samples: [Sample2D]
    let state: WeightState

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let plot = PlotSpace2D(size: size)

            ZStack {
                AxesShape(plot: plot)
                    .stroke(.quaternary, lineWidth: 1)

                BoundaryShape(plot: plot, state: state)
                    .stroke(.primary, lineWidth: 2)

                PointsLayer(samples: samples, state: state, plot: plot)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background {
#if os(macOS)
            Color(.windowBackgroundColor)
#else
            .thinMaterial
#endif
        }
    }
}

private struct PointsLayer: View {
    let samples: [Sample2D]
    let state: WeightState
    let plot: PlotSpace2D

    var body: some View {
        ForEach(samples) { sample in
            let isHighlighted = sample.id == state.lastUpdatedSampleID
            let radius: CGFloat = isHighlighted ? 6 : 4
            let point = plot.toPoint(x: sample.x, y: sample.y)

            Circle()
                .fill(sample.label == 1 ? AnyShapeStyle(.tint) : AnyShapeStyle(.gray))
                .frame(width: radius * 2, height: radius * 2)
                .overlay {
                    if isHighlighted {
                        Circle().stroke(.primary, lineWidth: 1)
                    }
                }
                .position(point)
        }
    }
}

private struct AxesShape: Shape {
    let plot: PlotSpace2D

    func path(in rect: CGRect) -> Path {
        var p = Path()

        let left = plot.padding
        let right = rect.width - plot.padding
        let top = plot.padding
        let bottom = rect.height - plot.padding

        p.addRoundedRect(
            in: CGRect(x: left, y: top, width: right - left, height: bottom - top),
            cornerSize: CGSize(width: 12, height: 12)
        )

        let origin = plot.toPoint(x: 0, y: 0)
        p.move(to: CGPoint(x: origin.x, y: top))
        p.addLine(to: CGPoint(x: origin.x, y: bottom))
        p.move(to: CGPoint(x: left, y: origin.y))
        p.addLine(to: CGPoint(x: right, y: origin.y))

        return p
    }
}

private struct BoundaryShape: Shape {
    let plot: PlotSpace2D
    let state: WeightState

    func path(in rect: CGRect) -> Path {
        let w0 = state.weights[safe: 0] ?? 0
        let w1 = state.weights[safe: 1] ?? 0
        let b = state.bias
        return plot.decisionBoundaryPath(w0: w0, w1: w1, b: b)
    }
}

private struct PlotSpace2D {
    let size: CGSize
    let padding: CGFloat = 24

    func toPoint(x: Double, y: Double) -> CGPoint {
        let px = padding + (CGFloat(x + 1) / 2) * (size.width - 2 * padding)
        let py = padding + (CGFloat(1 - (y + 1) / 2)) * (size.height - 2 * padding)
        return CGPoint(x: px, y: py)
    }

    func decisionBoundaryPath(w0: Double, w1: Double, b: Double) -> Path {
        let epsilon = 1e-9 // floating point math tolerance helper
        var points: [CGPoint] = []

        if abs(w1) < epsilon {
            guard abs(w0) >= epsilon else { return Path() }
            let x = -b / w0
            if x >= -1 && x <= 1 {
                points.append(toPoint(x: x, y: -1))
                points.append(toPoint(x: x, y: 1))
            }
        } else {
            func y(forX x: Double) -> Double { -(w0 * x + b) / w1 }

            let yLeft = y(forX: -1)
            if yLeft >= -1 && yLeft <= 1 { points.append(toPoint(x: -1, y: yLeft)) }
            let yRight = y(forX: 1)
            if yRight >= -1 && yRight <= 1 { points.append(toPoint(x: 1, y: yRight)) }

            if abs(w0) >= epsilon {
                func x(forY y: Double) -> Double { -(w1 * y + b) / w0 }
                let xBottom = x(forY: -1)
                if xBottom >= -1 && xBottom <= 1 { points.append(toPoint(x: xBottom, y: -1)) }
                let xTop = x(forY: 1)
                if xTop >= -1 && xTop <= 1 { points.append(toPoint(x: xTop, y: 1)) }
            }
        }

        let unique = points.reduce(into: [CGPoint]()) { acc, p in
            if !acc.contains(where: { hypot(Double($0.x - p.x), Double($0.y - p.y)) < 1e-3 }) {
                acc.append(p)
            }
        }

        guard unique.count >= 2 else { return Path() }

        var path = Path()
        path.move(to: unique[0])
        path.addLine(to: unique[1])
        return path
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
