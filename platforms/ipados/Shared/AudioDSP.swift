//
//  AudioDSP.swift
//  NeuralSystemVoicePad & SpeechProviderExtension
//
//  Edge silence trimming, raised-cosine seam fades (~6 ms), and smooth tanh
//  soft-clipping for click-free streaming chunk boundaries.
//

import Foundation

public enum AudioDSP {

    public static func postProcess(
        samples: [Float],
        sampleRate: Double,
        profile: LatencyProfile
    ) -> [Float] {
        guard !samples.isEmpty else { return [] }

        let threshold: Float = 0.004
        var firstActive = 0
        while firstActive < samples.count && abs(samples[firstActive]) < threshold {
            firstActive += 1
        }
        var lastActive = samples.count - 1
        while lastActive > firstActive && abs(samples[lastActive]) < threshold {
            lastActive -= 1
        }

        let leadPad = Int(sampleRate * Double(profile.leadingSilenceMs) / 1000.0)
        let trailPad = Int(sampleRate * Double(profile.trailingSilenceMs) / 1000.0)
        let start = max(0, firstActive - leadPad)
        let end = min(samples.count - 1, lastActive + trailPad)
        guard end >= start else { return [] }

        var out = Array(samples[start...end])
        let fadeSamples = min(out.count / 4, Int(sampleRate * 0.006))

        if fadeSamples > 0 {
            for i in 0..<fadeSamples {
                let gain = 0.5 * (1.0 - cos(Float.pi * Float(i) / Float(fadeSamples)))
                out[i] *= gain
                let tailIdx = out.count - 1 - i
                out[tailIdx] *= gain
            }
        }

        for i in 0..<out.count {
            out[i] = tanh(out[i])
        }
        return out
    }
}
