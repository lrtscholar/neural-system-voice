//
//  NeuralSystemVoicePadApp.swift
//  NeuralSystemVoicePad
//

import AVFoundation
import SwiftUI

@main
struct NeuralSystemVoicePadApp: App {
    init() {
        // Trigger iPadOS to refresh registered Speech Synthesis Provider voices on launch.
        AVSpeechSynthesisProviderVoice.updateSpeechVoices()
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
