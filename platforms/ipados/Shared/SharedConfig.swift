//
//  SharedConfig.swift
//  NeuralSystemVoicePad & SpeechProviderExtension
//
//  App Group shared state so click-to-switch Model, Voice Blend, and Latency
//  Profile changes in the SwiftUI host app immediately propagate to the
//  AVSpeechSynthesisProviderAudioUnit system extension.
//

import AVFoundation
import Foundation

public enum LatencyProfile: String, CaseIterable, Codable, Identifiable {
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
        case .ultraLow: return "Fastest VoiceOver & Speak Selection (~90–140 ms TTFA)"
        case .balanced: return "Natural prosody + snappy streaming (~150–200 ms TTFA)"
        case .studio: return "Longer phrasing for books & articles"
        }
    }

    public var firstChunkChars: Int {
        switch self {
        case .ultraLow: return 48
        case .balanced: return 90
        case .studio: return 180
        }
    }

    public var maxChunkChars: Int {
        switch self {
        case .ultraLow: return 160
        case .balanced: return 240
        case .studio: return 420
        }
    }

    public var leadingSilenceMs: Int {
        switch self {
        case .ultraLow: return 8
        case .balanced: return 15
        case .studio: return 30
        }
    }

    public var trailingSilenceMs: Int {
        switch self {
        case .ultraLow: return 20
        case .balanced: return 45
        case .studio: return 90
        }
    }
}

public enum ModelRuntime: String, Codable {
    case mlx = "mlx"
    case coreml = "coreml"
    case onnxCpu = "onnx-cpu"
    case lanHub = "lan-hub"
}

public struct CatalogModel: Identifiable, Hashable, Codable {
    public let id: String
    public let name: String
    public let tier: String
    public let paramsM: Double
    public let diskMb: Int
    public let ramMb: Int
    public let sampleRateHz: Double
    public let license: String
    public let runtime: ModelRuntime
    public let hardwareHint: String
    public let recommendedProfile: LatencyProfile
    public let summary: String
}

public struct VoicePreset: Identifiable, Hashable {
    public let id: String
    public let displayName: String
    public let primaryVoice: String
    public let secondaryVoice: String
    public let blendRatio: Float
    public let language: String
    public let gender: AVSpeechSynthesisVoiceGender
    public let baseSpeed: Float
}

public enum SharedCatalog {
    public static let appGroupId = "group.com.neuralsystemvoice.shared"
    public static let voiceIdentifierPrefix = "com.neuralsystemvoice.ipados."
    public static let configChangedNotification = "com.neuralsystemvoice.configDidChange"

    public static let models: [CatalogModel] = [
        CatalogModel(
            id: "kokoro-82m-mlx",
            name: "Kokoro-82M (MLX Metal)",
            tier: "balanced",
            paramsM: 82.0,
            diskMb: 195,
            ramMb: 420,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .mlx,
            hardwareHint: "Recommended default on M1–M5 iPad Pro / Air",
            recommendedProfile: .balanced,
            summary: "Human-like realism (UTMOS 4.45) at 15–36x real-time on Apple Silicon iPads."
        ),
        CatalogModel(
            id: "kokoro-82m-onnx-int8",
            name: "Kokoro-82M (INT8 ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 82.0,
            diskMb: 142,
            ramMb: 320,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "A14+ iPads (fits AudioUnit memory budget)",
            recommendedProfile: .balanced,
            summary: "Compact quantized Kokoro with multi-voice blending tuned for iPadOS extensions."
        ),
        CatalogModel(
            id: "paradee-8m-int8",
            name: "Paradee-8M (INT8 ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 7.9,
            diskMb: 9,
            ramMb: 64,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "Recommended ultra-fast default (<64 MB RAM) for A-series iPads",
            recommendedProfile: .ultraLow,
            summary: "9 MB Kokoro-distilled voice running ~50-62x RT on CPU; stays well under extension RAM caps."
        ),
        CatalogModel(
            id: "kittentts-nano-int8",
            name: "KittenTTS Nano (INT8 ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 15.0,
            diskMb: 24,
            ramMb: 110,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "Older A12/A13 iPads & instant VoiceOver",
            recommendedProfile: .ultraLow,
            summary: "24 MB INT8 multi-voice neural TTS with 8 built-in English speakers."
        ),
        CatalogModel(
            id: "piper-vits-en-medium",
            name: "Piper VITS (English Medium ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 20.0,
            diskMb: 63,
            ramMb: 140,
            sampleRateHz: 22050,
            license: "GPL-3.0 / CC0-MIT",
            runtime: .onnxCpu,
            hardwareHint: "All iPadOS 16+ devices (35+ languages)",
            recommendedProfile: .ultraLow,
            summary: "Lightweight VITS ONNX model with predictable low latency on any iPad CPU."
        ),
        CatalogModel(
            id: "chatterbox-turbo-350m",
            name: "Chatterbox-Turbo (350M Studio)",
            tier: "studio",
            paramsM: 350.0,
            diskMb: 720,
            ramMb: 2400,
            sampleRateHz: 24000,
            license: "MIT",
            runtime: .lanHub,
            hardwareHint: "16 GB M-series iPad or Desktop LAN Hub",
            recommendedProfile: .studio,
            summary: "Expressive 1-step distilled voice cloner with inline paralinguistic cues ([laugh], [sigh])."
        ),
    ]

    public static let voices: [VoicePreset] = [
        VoicePreset(
            id: voiceIdentifierPrefix + "heart_natural",
            displayName: "Neural Heart Natural",
            primaryVoice: "af_heart",
            secondaryVoice: "af_bella",
            blendRatio: 0.72,
            language: "en-US",
            gender: .female,
            baseSpeed: 0.98
        ),
        VoicePreset(
            id: voiceIdentifierPrefix + "michael_natural",
            displayName: "Neural Michael Natural",
            primaryVoice: "am_michael",
            secondaryVoice: "am_fenrir",
            blendRatio: 0.65,
            language: "en-US",
            gender: .male,
            baseSpeed: 0.98
        ),
        VoicePreset(
            id: voiceIdentifierPrefix + "emma_uk",
            displayName: "Neural Emma (UK)",
            primaryVoice: "bf_emma",
            secondaryVoice: "",
            blendRatio: 1.0,
            language: "en-GB",
            gender: .female,
            baseSpeed: 0.98
        ),
        VoicePreset(
            id: voiceIdentifierPrefix + "george_uk",
            displayName: "Neural George (UK)",
            primaryVoice: "bm_george",
            secondaryVoice: "",
            blendRatio: 1.0,
            language: "en-GB",
            gender: .male,
            baseSpeed: 0.98
        ),
    ]

    public static func model(for id: String) -> CatalogModel {
        models.first(where: { $0.id == id }) ?? models[0]
    }

    public static func providerVoices() -> [AVSpeechSynthesisProviderVoice] {
        voices.map { preset in
            let v = AVSpeechSynthesisProviderVoice(
                name: preset.displayName,
                identifier: preset.id,
                primaryLanguages: [preset.language],
                supportedLanguages: [preset.language]
            )
            v.version = "1.0"
            v.gender = preset.gender
            return v
        }
    }
}

public struct SharedEngineConfig: Codable, Equatable {
    public var activeModelId: String = "kokoro-82m-mlx"
    public var latencyProfile: LatencyProfile = .balanced
    public var primaryVoice: String = "af_heart"
    public var secondaryVoice: String = "af_bella"
    public var blendRatio: Float = 0.72
    public var speakingRate: Float = 1.0
    public var lanHubUrl: String = ""

    public init() {}
}

public final class SharedConfigStore {
    public static let shared = SharedConfigStore()

    private let defaults: UserDefaults
    private let configKey = "neural_system_voice_shared_config_v1"

    private init() {
        self.defaults = UserDefaults(suiteName: SharedCatalog.appGroupId) ?? .standard
    }

    public func load() -> SharedEngineConfig {
        guard let data = defaults.data(forKey: configKey),
              let decoded = try? JSONDecoder().decode(SharedEngineConfig.self, from: data) else {
            return SharedEngineConfig()
        }
        return decoded
    }

    public func save(_ config: SharedEngineConfig) {
        if let data = try? JSONEncoder().encode(config) {
            defaults.set(data, forKey: configKey)
            defaults.synchronize()
            postConfigChangedDarwinNotification()
        }
    }

    public func sharedModelsDirectory() -> URL {
        if let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: SharedCatalog.appGroupId) {
            let dir = container.appendingPathComponent("Models", isDirectory: true)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir
        }
        let fallback = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("NeuralSystemVoiceModels", isDirectory: true)
        try? FileManager.default.createDirectory(at: fallback, withIntermediateDirectories: true)
        return fallback
    }

    private func postConfigChangedDarwinNotification() {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let name = CFNotificationName(SharedCatalog.configChangedNotification as CFString)
        CFNotificationCenterPostNotification(center, name, nil, nil, true)
    }
}
