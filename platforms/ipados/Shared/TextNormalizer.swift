//
//  TextNormalizer.swift
//  NeuralSystemVoicePad & SpeechProviderExtension
//
//  Strips SSML tags, normalizes symbols/URLs for natural G2P pronunciation,
//  extracts prosody rate, and chunks text using the active LatencyProfile's
//  dual-budget strategy (short first clause for rapid TTFA).
//

import Foundation

public enum TextNormalizer {

    public static func plainText(from ssml: String) -> String {
        var text = ssml
        text = text.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)

        let entities: [(String, String)] = [
            ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
            ("&quot;", "\""), ("&apos;", "'"), ("&#39;", "'"),
        ]
        for (entity, ch) in entities {
            text = text.replacingOccurrences(of: entity, with: ch)
        }

        text = text.replacingOccurrences(
            of: #"\[([^\]]+)\]\(https?://[^\s)]+\)"#,
            with: "$1",
            options: .regularExpression
        )
        text = text.replacingOccurrences(
            of: #"https?://(?:www\.)?([a-zA-Z0-9.-]+)(?:/\S*)?"#,
            with: "$1",
            options: .regularExpression
        )

        let replacements: [(String, String)] = [
            ("-->", " to "), ("->", " to "), ("→", " to "),
            ("—", ", "), ("–", ", "),
            ("&", " and "), ("%", " percent"), ("@", " at "),
        ]
        for (from, to) in replacements {
            text = text.replacingOccurrences(of: from, with: to)
        }

        text = text.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func speedMultiplier(from ssml: String) -> Float {
        guard let prosody = ssml.range(of: "<prosody"),
              let tagEnd = ssml[prosody.upperBound...].firstIndex(of: ">") else {
            return 1.0
        }
        let tag = ssml[prosody.upperBound..<tagEnd]
        guard let rate = tag.range(of: "rate=\""),
              let valueEnd = tag[rate.upperBound...].firstIndex(of: "\"") else {
            return 1.0
        }
        let digits = tag[rate.upperBound..<valueEnd].filter { $0.isNumber || $0 == "." }
        guard let percent = Float(digits) else { return 1.0 }
        return min(max(percent / 100.0, 0.65), 1.40)
    }

    public static func chunk(_ text: String, profile: LatencyProfile) -> [String] {
        let cleaned = plainText(from: text)
        guard !cleaned.isEmpty else { return [] }

        let sentences = splitSentences(cleaned)
        var chunks: [String] = []
        var buffer = ""
        var isFirst = true

        for sentence in sentences {
            var limit = isFirst ? profile.firstChunkChars : profile.maxChunkChars
            if !buffer.isEmpty && buffer.count + 1 + sentence.count > limit {
                chunks.append(buffer)
                buffer = ""
                isFirst = false
                limit = profile.maxChunkChars
            }

            if sentence.count > limit {
                if !buffer.isEmpty {
                    chunks.append(buffer)
                    buffer = ""
                    isFirst = false
                    limit = profile.maxChunkChars
                }
                for piece in splitAtClause(sentence, maxChars: limit) {
                    chunks.append(piece)
                    isFirst = false
                }
            } else {
                buffer = buffer.isEmpty ? sentence : "\(buffer) \(sentence)"
            }
        }

        if !buffer.isEmpty {
            chunks.append(buffer)
        }
        return chunks
    }

    private static func splitSentences(_ text: String) -> [String] {
        var result: [String] = []
        text.enumerateSubstrings(in: text.startIndex..., options: .bySentences) { sub, _, _, _ in
            if let s = sub?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                result.append(s)
            }
        }
        return result.isEmpty ? [text] : result
    }

    private static func splitAtClause(_ text: String, maxChars: Int) -> [String] {
        var pieces: [String] = []
        var remaining = Substring(text)
        let delimiters: Set<Character> = [",", ";", ":", " "]

        while remaining.count > maxChars {
            let cutIndex = remaining.index(remaining.startIndex, offsetBy: maxChars)
            let window = remaining[..<cutIndex]
            if let splitIdx = window.lastIndex(where: { delimiters.contains($0) }),
               remaining.distance(from: remaining.startIndex, to: splitIdx) > maxChars / 2 {
                let end = remaining[splitIdx] == " " ? splitIdx : remaining.index(after: splitIdx)
                let piece = remaining[..<end].trimmingCharacters(in: .whitespaces)
                if !piece.isEmpty { pieces.append(piece) }
                remaining = remaining[remaining.index(after: splitIdx)...].drop(while: { $0 == " " })
            } else {
                pieces.append(String(window).trimmingCharacters(in: .whitespaces))
                remaining = remaining[cutIndex...].drop(while: { $0 == " " })
            }
        }
        let tail = remaining.trimmingCharacters(in: .whitespaces)
        if !tail.isEmpty { pieces.append(tail) }
        return pieces
    }
}
