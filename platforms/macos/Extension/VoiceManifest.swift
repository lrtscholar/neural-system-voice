//
//  VoiceManifest.swift
//  KokoroVoiceExtension
//
//  Central place to declare which Kokoro voices the extension registers
//  with the system. Supports single-voice embeddings as well as weighted
//  multi-voice studio blends — the model is shared across all entries.
//

import AVFoundation

struct KokoroVoiceDefinition {
    /// Weighted voice components inside voices.npz (note the ".npy" suffix).
    let components: [(npzKey: String, weight: Float)]
    /// Name shown in System Settings → Spoken Content.
    let displayName: String
    /// Unique, stable identifier for the system voice.
    let identifier: String
    /// BCP-47 language code.
    let language: String
    /// Voice gender metadata advertised to macOS.
    let gender: AVSpeechSynthesisVoiceGender
    /// Calibrated speaking-rate multiplier for natural pacing.
    let baseSpeed: Float

    /// Kokoro naming: 'b' prefix = British English, 'a' prefix = US English.
    var isBritish: Bool {
        components.first?.npzKey.hasPrefix("b") == true
    }
}

enum KokoroVoiceManifest {
    static let identifierPrefix = "com.vicnaum.kokorovoice."

    /// Curated realistic voices and studio blends. First entry is the default fallback.
    static let voices: [KokoroVoiceDefinition] = [
        KokoroVoiceDefinition(
            components: [("af_heart.npy", 0.72), ("af_bella.npy", 0.28)],
            displayName: "Kokoro Heart Natural",
            identifier: identifierPrefix + "heart_natural",
            language: "en-US",
            gender: .female,
            baseSpeed: 0.98
        ),
        KokoroVoiceDefinition(
            components: [("af_heart.npy", 1.0)],
            displayName: "Kokoro Heart",
            identifier: identifierPrefix + "af_heart",
            language: "en-US",
            gender: .female,
            baseSpeed: 1.0
        ),
        KokoroVoiceDefinition(
            components: [("af_bella.npy", 1.0)],
            displayName: "Kokoro Bella",
            identifier: identifierPrefix + "af_bella",
            language: "en-US",
            gender: .female,
            baseSpeed: 0.98
        ),
        KokoroVoiceDefinition(
            components: [("am_michael.npy", 0.65), ("am_fenrir.npy", 0.35)],
            displayName: "Kokoro Michael Natural",
            identifier: identifierPrefix + "michael_natural",
            language: "en-US",
            gender: .male,
            baseSpeed: 0.98
        ),
        KokoroVoiceDefinition(
            components: [("am_michael.npy", 1.0)],
            displayName: "Kokoro Michael",
            identifier: identifierPrefix + "am_michael",
            language: "en-US",
            gender: .male,
            baseSpeed: 1.0
        ),
        KokoroVoiceDefinition(
            components: [("af_nicole.npy", 1.0)],
            displayName: "Kokoro Nicole",
            identifier: identifierPrefix + "af_nicole",
            language: "en-US",
            gender: .female,
            baseSpeed: 0.97
        ),
        KokoroVoiceDefinition(
            components: [("bf_emma.npy", 1.0)],
            displayName: "Kokoro Emma (UK)",
            identifier: identifierPrefix + "bf_emma",
            language: "en-GB",
            gender: .female,
            baseSpeed: 0.98
        ),
        KokoroVoiceDefinition(
            components: [("bm_george.npy", 1.0)],
            displayName: "Kokoro George (UK)",
            identifier: identifierPrefix + "bm_george",
            language: "en-GB",
            gender: .male,
            baseSpeed: 0.98
        ),
    ]

    static func definition(forIdentifier identifier: String) -> KokoroVoiceDefinition? {
        voices.first { $0.identifier == identifier }
    }

    static func providerVoices() -> [AVSpeechSynthesisProviderVoice] {
        voices.map { def in
            let voice = AVSpeechSynthesisProviderVoice(
                name: def.displayName,
                identifier: def.identifier,
                primaryLanguages: [def.language],
                supportedLanguages: [def.language]
            )
            voice.version = "1.4"
            voice.gender = def.gender
            return voice
        }
    }
}
