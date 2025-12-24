import SwiftUI

struct Plot2DCanvas: View {
    let samples: [Sample2D]
    let state: WeightState

    var body: some View {
        Canvas(rendersAsynchronously: true) { context, size in
            let plot = PlotSpace2D(size: size)
            plot.drawAxes(in: &context)

            for sample in samples {
                let point = plot.toPoint(x: sample.x, y: sample.y)
                let radius: CGFloat = (sample.id == state.lastUpdatedSampleID) ? 6 : 4
                let rect = CGRect(x: point.x - radius, y: point.y - radius, width: radius * 2, height: radius * 2)
                let circle = Path(ellipseIn: rect)

                let style: AnyShapeStyle = (sample.label == 1) ? AnyShapeStyle(.tint) : AnyShapeStyle(.gray)
                context.fill(circle, with: .style(style))

                if sample.id == state.lastUpdatedSampleID {
                    context.stroke(circle, with: .style(AnyShapeStyle(.primary)), lineWidth: 1)
                }
            }

            let w0 = state.weights[safe: 0] ?? 0
            let w1 = state.weights[safe: 1] ?? 0
            let b = state.bias

            let boundary = plot.decisionBoundaryPath(w0: w0, w1: w1, b: b)
            context.stroke(boundary, with: .style(AnyShapeStyle(.primary)), lineWidth: 2)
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

private struct PlotSpace2D {
    let size: CGSize
    let padding: CGFloat = 24

    func toPoint(x: Double, y: Double) -> CGPoint {
        let px = padding + (CGFloat(x + 1) / 2) * (size.width - 2 * padding)
        let py = padding + (CGFloat(1 - (y + 1) / 2)) * (size.height - 2 * padding)
        return CGPoint(x: px, y: py)
    }

    func drawAxes(in context: inout GraphicsContext) {
        var axes = Path()
        let left = padding
        let right = size.width - padding
        let top = padding
        let bottom = size.height - padding

        axes.addRoundedRect(in: CGRect(x: left, y: top, width: right - left, height: bottom - top), cornerSize: CGSize(width: 12, height: 12))

        let origin = toPoint(x: 0, y: 0)
        axes.move(to: CGPoint(x: origin.x, y: top))
        axes.addLine(to: CGPoint(x: origin.x, y: bottom))
        axes.move(to: CGPoint(x: left, y: origin.y))
        axes.addLine(to: CGPoint(x: right, y: origin.y))

        context.stroke(axes, with: .style(AnyShapeStyle(.quaternary)), lineWidth: 1)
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
