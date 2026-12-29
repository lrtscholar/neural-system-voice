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
            id: "supertonic-3-onnx",
            name: "Supertonic 3 (5-Step ONNX)",
            tier: .ultraFastCPU,
            runtimeLabel: "Companion Hub · ONNX CPU",
            diskMB: 400,
            appleSiliconRTF: 0.08,
            recommendedProfile: .ultraLow,
            isNativeAudioUnit: false,
            summary: "Native 44.1 kHz output across 31 languages with zero-shot cloning."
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
            summary: "MIT-licensed streaming audio LM with cached-KV zero-shot voice cloning."
        ),
        TTSEngineEntry(
            id: "chatterbox-turbo-350m",
            name: "Chatterbox-Turbo (350M)",
            tier: .studio,
            runtimeLabel: "Companion Hub · MLX/CPU",
            diskMB: 720,
            appleSiliconRTF: 0.15,
            recommendedProfile: .studio,
            isNativeAudioUnit: false,
            summary: "Expressive studio voice cloning with paralinguistic tags ([laugh], [sigh])."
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
            summary: "10-language streaming studio model with natural-language style prompts."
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
