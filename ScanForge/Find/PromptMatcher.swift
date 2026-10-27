import Foundation
import NaturalLanguage

/// Heuristic grounding of a short spoken/typed prompt ("the blue mug") to segmented instances.
/// It combines Vision classification labels, word-embedding similarity and colour words.
/// This is deliberately conservative: it reports `.ambiguous` / `.noMatch` instead of guessing,
/// and the UI always asks the user to confirm (or tap) the object.
struct PromptMatcher {
    enum Outcome: Equatable {
        case match(index: Int)
        case ambiguous([Int])
        case noMatch
    }

    struct ParsedPrompt {
        var nouns: [String]
        var colors: [String]
    }

    private let embedding = NLEmbedding.wordEmbedding(for: .english)

    static let colorHues: [String: ClosedRange<Double>] = [
        "red": 345...375, "orange": 15...45, "yellow": 45...70, "green": 70...170,
        "cyan": 170...200, "blue": 200...255, "purple": 255...290, "violet": 255...290,
        "pink": 290...345, "magenta": 290...330,
    ]
    static let neutralColors: Set<String> = ["white", "black", "gray", "grey", "silver"]
    private static let stopWords: Set<String> = ["scan", "object", "thing", "one", "please", "this", "that", "table"]

    func parse(_ prompt: String) -> ParsedPrompt {
        let text = prompt.lowercased()
        var nouns: [String] = []
        var colors: [String] = []
        let tagger = NLTagger(tagSchemes: [.lexicalClass])
        tagger.string = text
        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lexicalClass,
                             options: [.omitPunctuation, .omitWhitespace]) { tag, range in
            let word = String(text[range])
            if Self.colorHues[word] != nil || Self.neutralColors.contains(word) {
                colors.append(word)
            } else if tag == .noun, !Self.stopWords.contains(word) {
                nouns.append(word)
            }
            return true
        }
        // Fallback: if the tagger found no noun, use the last non-colour word.
        if nouns.isEmpty {
            let words = text.split(separator: " ").map(String.init)
                .filter { Self.colorHues[$0] == nil && !Self.neutralColors.contains($0) && !Self.stopWords.contains($0) }
            if let last = words.last { nouns = [last] }
        }
        return ParsedPrompt(nouns: nouns, colors: colors)
    }

    /// Scores each instance in 0...1 and decides.
    func match(prompt: String, instances: [SegmentedInstance]) -> (Outcome, [Int: Double]) {
        let parsed = parse(prompt)
        guard !instances.isEmpty, !(parsed.nouns.isEmpty && parsed.colors.isEmpty) else {
            return (.noMatch, [:])
        }
        var scores: [Int: Double] = [:]
        for instance in instances {
            let nounScore = parsed.nouns.isEmpty ? 0.5 : semanticScore(nouns: parsed.nouns, labels: instance.labels)
            let colorScore = parsed.colors.isEmpty ? 0.5 : colorMatch(parsed.colors, instance.meanColor)
            scores[instance.index] = parsed.colors.isEmpty ? nounScore
                : (parsed.nouns.isEmpty ? colorScore : 0.7 * nounScore + 0.3 * colorScore)
        }
        let ranked = scores.sorted { $0.value > $1.value }
        guard let best = ranked.first, best.value >= 0.35 else { return (.noMatch, scores) }
        if ranked.count > 1, ranked[1].value >= best.value * 0.85 {
            return (.ambiguous(ranked.prefix(2).map(\.key)), scores)
        }
        return (.match(index: best.key), scores)
    }

    private func semanticScore(nouns: [String], labels: [(label: String, confidence: Float)]) -> Double {
        var best = 0.0
        for (label, confidence) in labels {
            // Vision identifiers look like "cup", "teddy_bear", "shoes" ...
            let parts = label.lowercased().split(whereSeparator: { $0 == "_" || $0 == " " }).map(String.init)
            for noun in nouns {
                for part in parts {
                    let sim = similarity(noun, part)
                    // Confidence is weighted softly: a strong semantic hit on a lower label still counts.
                    best = max(best, sim * (0.5 + 0.5 * Double(confidence)))
                }
            }
        }
        return best
    }

    private func similarity(_ a: String, _ b: String) -> Double {
        if a == b || a + "s" == b || b + "s" == a { return 1 }
        guard let embedding, embedding.contains(a), embedding.contains(b) else { return 0 }
        let distance = embedding.distance(between: a, and: b, distanceType: .cosine) // 0...2
        return max(0, 1 - distance) // ≈ cosine similarity, clipped
    }

    private func colorMatch(_ colors: [String], _ rgb: (r: Double, g: Double, b: Double)?) -> Double {
        guard let rgb else { return 0.3 }
        let maxC = max(rgb.r, rgb.g, rgb.b), minC = min(rgb.r, rgb.g, rgb.b)
        let saturation = maxC == 0 ? 0 : (maxC - minC) / maxC
        var hue = 0.0
        if maxC != minC {
            if maxC == rgb.r { hue = 60 * ((rgb.g - rgb.b) / (maxC - minC)) }
            else if maxC == rgb.g { hue = 60 * ((rgb.b - rgb.r) / (maxC - minC) + 2) }
            else { hue = 60 * ((rgb.r - rgb.g) / (maxC - minC) + 4) }
        }
        if hue < 0 { hue += 360 }
        var best = 0.0
        for color in colors {
            switch color {
            case "white": best = max(best, saturation < 0.2 && maxC > 0.7 ? 1 : 0)
            case "black": best = max(best, maxC < 0.25 ? 1 : 0)
            case "gray", "grey", "silver": best = max(best, saturation < 0.2 && maxC >= 0.25 && maxC <= 0.8 ? 1 : 0)
            default:
                guard let range = Self.colorHues[color], saturation > 0.2 else { continue }
                let h = (range.upperBound > 360 && hue < 30) ? hue + 360 : hue
                best = max(best, range.contains(h) ? 1 : 0)
            }
        }
        return best
    }
}
