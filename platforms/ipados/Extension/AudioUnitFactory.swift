//
//  AudioUnitFactory.swift
//  SpeechProviderExtension
//
//  Principal class of the iPadOS/iOS Speech Synthesis Provider Audio Unit Extension.
//

import AudioToolbox
import Foundation

public final class AudioUnitFactory: NSObject, AUAudioUnitFactory {

    private var audioUnit: AUAudioUnit?

    public func beginRequest(with context: NSExtensionContext) {}

    @objc
    public func createAudioUnit(with componentDescription: AudioComponentDescription) throws -> AUAudioUnit {
        let unit = try NeuralSpeechAudioUnit(componentDescription: componentDescription, options: [])
        self.audioUnit = unit
        return unit
    }
}
