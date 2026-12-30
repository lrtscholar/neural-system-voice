//
//  TuningProfile.swift
//  KokoroVoice (Shared between Host App & AudioUnit Extension)
//
//  Latency profiles and TTS model catalog metadata aligned with
//  catalog/models.json in the neural-system-voice repository.
//

import Foundation

public enum LatencyProfile: String, CaseIterable, Identifiable, Codable {
    case ultraLow = "ultra-low"
    case balanced = "balanced"
    case studio = "studio"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .ultraLow: return "Ultra-Low"
        case .balanced: return "Balanced"
        case .studio: return "Studio"
        }
    }

    public var subtitle: String {
        switch self {
        case .ultraLow: return "<120 ms TTFA · Screen Readers & UI"
        case .balanced: return "<220 ms TTFA · Daily Default"
        case .studio: return "Full-Sentence Context · Narration"
        }
    }

    /// Opening sentence clause-split threshold (characters).
    public var firstChunkChars: Int {
        switch self {
        case .ultraLow: return 48
        case .balanced: return 90
        case .studio: return 180
        }
    }

    /// Minimum character offset before splitting an opening clause.
    public var firstClauseMinIndex: Int {
        switch self {
        case .ultraLow: return 20
        case .balanced: return 35
        case .studio: return 60
        }
    }

    /// Follow-on chunk budget (characters), safely below Kokoro's 510-token cap.
    public var maxChunkChars: Int {
        switch self {
        case .ultraLow: return 160
        case .balanced: return 240
        case .studio: return 420
        }
    }

    /// Edge silence & fade budgets (milliseconds).
    public var leadingSilenceMs: Double {
        switch self {
        case .ultraLow: return 8
        case .balanced: return 15
        case .studio: return 30
        }
    }

    public var clauseTrailingMs: Double {
        switch self {
        case .ultraLow: return 60
        case .balanced: return 110
        case .studio: return 160
        }
    }

    public var sentenceTrailingMs: Double {
        switch self {
        case .ultraLow: return 150
        case .balanced: return 240
        case .studio: return 300
        }
    }

    public var paragraphTrailingMs: Double {
        switch self {
        case .ultraLow: return 280
        case .balanced: return 420
        case .studio: return 520
        }
    }

    public var seamFadeMs: Double {
        switch self {
        case .ultraLow: return 8
        case .balanced: return 12
        case .studio: return 18
        }
    }

    public var targetTtfaMs: Int {
        switch self {
        case .ultraLow: return 120
        case .balanced: return 220
        case .studio: return 500
        }
    }
}

public enum EngineTier: String, CaseIterable {
    case native = "Native macOS"
    case ultraFastCPU = "Ultra-Fast CPU"
    case balanced = "Balanced"
    case studio = "Studio"
}

public struct TTSEngineEntry: Identifiable, Hashable {
    public let id: String               // Matches catalog/models.json `id`
    public let name: String
    public let tier: EngineTier
    public let runtimeLabel: String
    public let diskMB: Int
    public let appleSiliconRTF: Double
    public let recommendedProfile: LatencyProfile
    public let isNativeAudioUnit: Bool
    public let summary: String
}

public enum TTSEngineCatalog {
    public static let nativeDefaultID = "kokoro-82m-mlx"

    /// Mirrors key macOS-compatible entries from catalog/models.json.
    public static let engines: [TTSEngineEntry] = [
        TTSEngineEntry(
            id: "kokoro-82m-mlx",
            name: "Kokoro-82M (Native MLX)",
            tier: .native,
            runtimeLabel: "AudioUnit · MLX Metal",
            diskMB: 326,
            appleSiliconRTF: 0.04,
            recommendedProfile: .balanced,
            isNativeAudioUnit: true,
            summary: "Embedded macOS System Voice (8 voices + studio blends, 24 kHz, ~150 ms warm TTFA)."
        ),
        TTSEngineEntry(
            id: "paradee-8m-int8",
            name: "Paradee-8M (INT8 ONNX)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 9,
            appleSiliconRTF: 0.01,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "Ultra-tiny 9 MB Kokoro distillation (~50× RT on a single CPU thread)."
        ),
        TTSEngineEntry(
            id: "kittentts-nano-int8",
            name: "KittenTTS Nano (INT8)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 24,
            appleSiliconRTF: 0.04,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "15M multi-voice edge model (24 kHz, tiny RAM footprint)."
        ),
        TTSEngineEntry(
            id: "piper-vits-en-medium",
            name: "Piper VITS (Medium ONNX)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 63,
            appleSiliconRTF: 0.03,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "Battle-tested VITS with 35+ languages and deterministic espeak-ng G2P."
        ),
        TTSEngineEntry(
            id: "kokoro-82m-onnx-int8",
            name: "Kokoro-82M (INT8 ONNX)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 142,
            appleSiliconRTF: 0.07,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "CPU-portable INT8 Kokoro with full speaker-embedding voice blending."
        ),
        TTSEngineEntry(
            id: "gradium-phonon-31m-en",
            name: "Gradium Phonon 31M (EN)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · xn-ptts / GGUF",
            diskMB: 65,
            appleSiliconRTF: 0.03,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "Ultra-low-latency (~7 ms TTFA) Apache-2.0 EN hybrid AR+Flow+Mimi voice agent."
        ),
        TTSEngineEntry(
            id: "supertonic-3-onnx",
            name: "Supertonic 3 (ONNX Multilingual)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 123,
            appleSiliconRTF: 0.08,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "Compact 123 MB 44.1 kHz output across 31 languages (OpenRAIL-M; preset styles, no cloning)."
        ),
        TTSEngineEntry(
            id: "pocket-tts-100m",
            name: "Kyutai Pocket TTS (100M)",
            tier: .balanced,
            runtimeLabel: "Companion Hub · CPU/ONNX",
            diskMB: 220,
            appleSiliconRTF: 0.16,
            recommendedProfile: .balanced,
            isNativeAudioUnit: false,
            summary: "Hybrid AR+Flow streaming LM with zero-shot cloning (MIT code / CC-BY-4.0 gated weights)."
        ),
        TTSEngineEntry(
            id: "qwen3-tts-12hz-0.6b",
            name: "Qwen3-TTS-12Hz (0.6B)",
            tier: .studio,
            runtimeLabel: "Companion Hub · MLX/CPU",
            diskMB: 1250,
            appleSiliconRTF: 0.22,
            recommendedProfile: .studio,
            isNativeAudioUnit: false,
            summary: "Apache-2.0 10-language streaming Speech LLM with 3s cloning (replaces retired Chatterbox)."
        ),
        TTSEngineEntry(
            id: "qwen3-tts-12hz-1.7b",
            name: "Qwen3-TTS-12Hz (1.7B)",
            tier: .studio,
            runtimeLabel: "Companion Hub · mlx-audio",
            diskMB: 3500,
            appleSiliconRTF: 0.25,
            recommendedProfile: .studio,
            isNativeAudioUnit: false,
            summary: "Flagship Apache-2.0 dual-track Speech LLM with 3s cloning and VoiceDesign (M5 Max / 5090)."
        ),
        TTSEngineEntry(
            id: "ming-3.0-tts-tiny",
            name: "Ming-3.0-tts-tiny (7.9B MoE)",
            tier: .studio,
            runtimeLabel: "Companion Hub · mlx-audio",
            diskMB: 10500,
            appleSiliconRTF: 0.28,
            recommendedProfile: .studio,
            isNativeAudioUnit: false,
            summary: "MIT-licensed 7.9B/1.3B active MoE TTS with cloning, VoiceDesign, and multi-speaker control."
        ),
    ]

    public static func engine(forID id: String) -> TTSEngineEntry {
        engines.first(where: { $0.id == id }) ?? engines[0]
    }
}

public final class TuningStore {
    public static let shared = TuningStore()

    private static let suiteName = "com.vicnaum.kokorovoice.tuning"
    private static let profileKey = "activeLatencyProfile"
    private static let engineKey = "selectedEngineID"
    private static let hubURLKey = "companionHubURL"

    private let defaults: UserDefaults

    private init() {
        self.defaults = UserDefaults(suiteName: Self.suiteName) ?? .standard
    }

    public var activeProfile: LatencyProfile {
        get {
            if let raw = defaults.string(forKey: Self.profileKey),
               let profile = LatencyProfile(rawValue: raw) {
                return profile
            }
            return .balanced
        }
        set {
            defaults.set(newValue.rawValue, forKey: Self.profileKey)
            UserDefaults.standard.set(newValue.rawValue, forKey: Self.profileKey)
        }
    }

    public var selectedEngineID: String {
        get {
            defaults.string(forKey: Self.engineKey) ?? TTSEngineCatalog.nativeDefaultID
        }
        set {
            defaults.set(newValue, forKey: Self.engineKey)
            UserDefaults.standard.set(newValue, forKey: Self.engineKey)
        }
    }

    public var hubBaseURL: String {
        get {
            defaults.string(forKey: Self.hubURLKey) ?? "http://127.0.0.1:8765"
        }
        set {
            defaults.set(newValue, forKey: Self.hubURLKey)
        }
    }
}
