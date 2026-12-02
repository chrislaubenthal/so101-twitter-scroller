// Text in a photo, with where every word is: Apple's Vision framework, on this computer, no network.
// Built and called by look.py.  usage: look photo.jpg [photo.jpg ...]  -> one JSON object per photo, one per line
import Foundation
import ImageIO
import Vision

// Corners top-left, top-right, bottom-right, bottom-left, in pixels with the origin at the top left.
func corners(_ r: VNRectangleObservation, _ w: Double, _ h: Double) -> [[Int]] {
    var out: [[Int]] = []
    for p in [r.topLeft, r.topRight, r.bottomRight, r.bottomLeft] {
        let x: Double = Double(p.x) * w
        let y: Double = (1.0 - Double(p.y)) * h
        out.append([Int(x.rounded()), Int(y.rounded())])
    }
    return out
}

for path in CommandLine.arguments.dropFirst() {
    guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        print("{\"file\": \"\(path)\", \"error\": \"not an image\"}")
        continue
    }
    let started = Date()
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false   // the screen is read as it is; a "corrected" button label is a lost button
    request.recognitionLanguages = ["en-US", "de-DE"]
    request.minimumTextHeight = 0.006        // of the picture's height: the counts under a post are small
    do {
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    } catch {
        print("{\"file\": \"\(path)\", \"error\": \"text recognition failed\"}")
        continue
    }
    let w = Double(image.width), h = Double(image.height)
    var lines: [[String: Any]] = []
    for found in request.results ?? [] {
        guard let best = found.topCandidates(1).first else { continue }
        let text = best.string
        var words: [[String: Any]] = []
        var at = text.startIndex
        while at < text.endIndex {              // every run of non-space characters, with its own outline
            if text[at] == " " { at = text.index(after: at); continue }
            var end = at
            while end < text.endIndex && text[end] != " " { end = text.index(after: end) }
            if let box = try? best.boundingBox(for: at..<end) {
                words.append(["text": String(text[at..<end]), "quad": corners(box, w, h)])
            }
            at = end
        }
        let b = found.boundingBox               // 0..1, origin at the bottom left
        lines.append(["text": text, "conf": Double(best.confidence), "words": words,
                      "box": [Int(b.minX * w), Int((1 - b.maxY) * h), Int(b.maxX * w), Int((1 - b.minY) * h)]])
    }
    let out: [String: Any] = ["file": path, "seconds": Date().timeIntervalSince(started),
                              "width": image.width, "height": image.height, "lines": lines]
    print(String(data: try! JSONSerialization.data(withJSONObject: out), encoding: .utf8)!)
}
