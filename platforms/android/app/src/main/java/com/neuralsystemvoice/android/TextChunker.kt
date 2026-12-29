package com.neuralsystemvoice.android

object TextChunker {
    private val xmlTagRegex = Regex("<[^>]+>")
    private val mdLinkRegex = Regex("\\[([^\\]]+)]\\(https?://[^\\s)]+\\)")
    private val bareUrlRegex = Regex("https?://(?:www\\.)?([a-zA-Z0-9.-]+)(?:/\\S*)?")
    private val multiSpaceRegex = Regex("[ \\t]+")
    private val sentenceSplitRegex = Regex("(?<=[.!?…])\\s+")

    fun normalize(raw: String): String {
        var text = raw
            .replace(xmlTagRegex, " ")
            .replace("&amp;", " and ")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace(mdLinkRegex, "$1")
            .replace(bareUrlRegex, "$1")
            .replace("→", " to ")
            .replace("->", " to ")
            .replace("—", ", ")
            .replace("–", ", ")
            .replace("&", " and ")
            .replace("%", " percent")
            .replace("@", " at ")
            .replace(multiSpaceRegex, " ")
            .trim()

        if (text.isEmpty()) return ""
        return text
    }

    /**
     * Dual-budget streaming chunker:
     * - First chunk uses `profile.firstChunkChars` for rapid TTFA.
     * - Subsequent chunks use `profile.maxChunkChars` for richer prosody.
     */
    fun chunk(rawText: String, profile: LatencyProfile): List<String> {
        val normalized = normalize(rawText)
        if (normalized.isEmpty()) return emptyList()

        val sentences = sentenceSplitRegex.split(normalized).map { it.trim() }.filter { it.isNotEmpty() }
        val result = mutableListOf<String>()
        val current = StringBuilder()
        var isFirst = true

        for (sentence in sentences) {
            var budget = if (isFirst) profile.firstChunkChars else profile.maxChunkChars

            if (current.isNotEmpty() && current.length + 1 + sentence.length > budget) {
                result.add(current.toString())
                current.clear()
                isFirst = false
                budget = profile.maxChunkChars
            }

            if (sentence.length > budget) {
                if (current.isNotEmpty()) {
                    result.add(current.toString())
                    current.clear()
                    isFirst = false
                    budget = profile.maxChunkChars
                }
                for (piece in splitClause(sentence, budget)) {
                    result.add(piece)
                    isFirst = false
                }
            } else {
                if (current.isNotEmpty()) current.append(' ')
                current.append(sentence)
            }
        }

        if (current.isNotEmpty()) {
            result.add(current.toString())
        }
        return result
    }

    private fun splitClause(text: String, maxChars: Int): List<String> {
        val out = mutableListOf<String>()
        var start = 0
        while (start < text.length) {
            val remaining = text.length - start
            if (remaining <= maxChars) {
                out.add(text.substring(start).trim())
                break
            }
            val endLimit = start + maxChars
            var cut = -1
            for (i in endLimit downTo start + (maxChars / 2)) {
                val ch = text[i]
                if (ch == ',' || ch == ';' || ch == ':' || ch == ' ') {
                    cut = i
                    break
                }
            }
            if (cut <= start) cut = endLimit
            val includePunct = cut < text.length && text[cut] != ' '
            val piece = text.substring(start, if (includePunct) cut + 1 else cut).trim()
            if (piece.isNotEmpty()) out.add(piece)
            start = cut + 1
            while (start < text.length && text[start] == ' ') start++
        }
        return out
    }
}
