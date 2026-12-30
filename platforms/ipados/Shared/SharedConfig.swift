//
//  SharedConfig.swift
//  NeuralSystemVoicePad & SpeechProviderExtension
//
//  App Group shared state so click-to-switch Model, Voice Blend, and Latency
//  Profile changes in the SwiftUI host app immediately propagate to the
//  AVSpeechSynthesisProviderAudioUnit system extension.
//

import AVFoundation
import Darwin
import Foundation

/// Runtime memory & Jetsam ceiling helper using `os_proc_available_memory()`.
/// Distinguishes 4 GB iPhone 12 (strict ~1.5-1.8 GB Jetsam cap; prefer <=500 MB)
/// from 12/16 GB iPad Pro M5 (with `increased-memory-limit`).
public enum DeviceMemoryGuard {
    public static var physicalMemoryGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }

    public static var isConstrainedEdgeDevice: Bool {
        physicalMemoryGB <= 4.5
    }

    public static func availableMemoryMB() -> Int {
        Int(os_proc_available_memory() / 1_048_576)
    }

    public static func canSafelyLoadOnDevice(model: CatalogModel) -> Bool {
        if model.runtime == .lanHub { return false }
        if isConstrainedEdgeDevice && (model.runtime == .mlx || model.ramMb > 550) {
            return false
        }
        let avail = availableMemoryMB()
        if avail > 0 {
            // Keep at least 256 MB headroom below Jetsam kill ceiling.
            return model.ramMb + 256 <= avail
        }
        return !isConstrainedEdgeDevice || model.ramMb <= 500
    }

    /// Background / lock-screen Audio Unit execution invalidates Metal/MLX contexts on iOS/iPadOS.
    public static func canSafelyLoadInBackground(model: CatalogModel) -> Bool {
        if model.runtime == .mlx { return false }
        return canSafelyLoadOnDevice(model: model)
    }
}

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
            id: "gradium-phonon-31m-en",
            name: "Gradium Phonon 31M (EN)",
            tier: "ultra-fast-cpu",
            paramsM: 31.0,
            diskMb: 65,
            ramMb: 140,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "Recommended iPhone 12 & iPad lock-screen safe default (~7 ms TTFA)",
            recommendedProfile: .ultraLow,
            summary: "Hybrid AR+Flow+Mimi voice agent model (~85-140 MB peak RAM); Apache-2.0 EN variant."
        ),
        CatalogModel(
            id: "kokoro-82m-mlx",
            name: "Kokoro-82M (MLX Metal)",
            tier: "balanced",
            paramsM: 82.0,
            diskMb: 195,
            ramMb: 650,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .mlx,
            hardwareHint: "Recommended foreground default on M1–M5 iPad Pro (keep CPU fallback for lock screen)",
            recommendedProfile: .balanced,
            summary: "Human-like realism (UTMOS 4.45) at 15–36x real-time on Apple Silicon iPads (Neywa-Labs/mlx-audio-swift)."
        ),
        CatalogModel(
            id: "kokoro-82m-onnx-int8",
            name: "Kokoro-82M (INT8 ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 82.0,
            diskMb: 142,
            ramMb: 500,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "iPhone 12 & iPad Jetsam-safe CPU (sherpa-onnx INT8)",
            recommendedProfile: .balanced,
            summary: "Compact quantized Kokoro with multi-voice blending; safe on 4 GB iPhone 12 and background playback."
        ),
        CatalogModel(
            id: "pocket-tts-100m",
            name: "Kyutai Pocket TTS (100M / Distilled)",
            tier: "balanced",
            paramsM: 100.0,
            diskMb: 220,
            ramMb: 450,
            sampleRateHz: 24000,
            license: "MIT / CC-BY-4.0 weights",
            runtime: .onnxCpu,
            hardwareHint: "iPhone 12 & iPad Pro M5 (~200 ms TTFA + zero-shot cloning)",
            recommendedProfile: .balanced,
            summary: "Hybrid AR continuous LM + Flow + Mimi (distilled down to 1.9M-18.2M) with 80 ms streaming chunks."
        ),
        CatalogModel(
            id: "soprano-1.1-80m",
            name: "Soprano-1.1 (80M AR LM, 32 kHz)",
            tier: "ultra-fast-cpu",
            paramsM: 80.0,
            diskMb: 160,
            ramMb: 400,
            sampleRateHz: 32000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "iPhone 12 & iPad CPU (~20x RT, 32 kHz)",
            recommendedProfile: .ultraLow,
            summary: "Crisp 32 kHz causal AR LM with <250 ms CPU TTFA and low Jetsam footprint."
        ),
        CatalogModel(
            id: "paradee-8m-int8",
            name: "Paradee-8M (INT8 ONNX)",
            tier: "ultra-fast-cpu",
            paramsM: 7.9,
            diskMb: 9,
            ramMb: 96,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .onnxCpu,
            hardwareHint: "Ultra-low RAM (<96 MB) for older A-series iPads & iPhone 12",
            recommendedProfile: .ultraLow,
            summary: "9 MB Kokoro-distilled voice running ~50-62x RT on CPU; stays well under extension RAM caps."
        ),
        CatalogModel(
            id: "qwen3-tts-12hz-0.6b",
            name: "Qwen3-TTS-12Hz (0.6B INT8/Q4)",
            tier: "studio",
            paramsM: 600.0,
            diskMb: 1250,
            ramMb: 1500,
            sampleRateHz: 24000,
            license: "Apache-2.0",
            runtime: .mlx,
            hardwareHint: "iPad Pro M5 (12/16 GB + increased-memory-limit) or Desktop LAN Hub — NEVER on iPhone 12",
            recommendedProfile: .studio,
            summary: "10-language streaming Speech LLM (~1.2-1.5 GB INT8/Q4) with 3s zero-shot cloning (replaces retired Chatterbox)."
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
    public var activeModelId: String = DeviceMemoryGuard.isConstrainedEdgeDevice
        ? "gradium-phonon-31m-en"
        : "kokoro-82m-mlx"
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
