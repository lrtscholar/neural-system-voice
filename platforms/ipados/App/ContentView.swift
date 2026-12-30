//
//  ContentView.swift
//  NeuralSystemVoicePad
//
//  Adaptive iPadOS SwiftUI interface for click-to-switch Model selection,
//  Voice Blending, Latency Profile tuning, and live AVSpeechSynthesizer auditioning.
//  Writes directly to the App Group store so the SpeechProviderExtension picks up
//  changes on the very next utterance.
//

import AVFoundation
import SwiftUI

struct ContentView: View {
    @State private var config: SharedEngineConfig = SharedConfigStore.shared.load()
    @State private var sampleText: String = "Neural System Voice is running locally on iPadOS with natural phrasing and crisp streaming latency."
    @State private var statusText: String = "Changes sync instantaneously via App Group to Spoken Content & VoiceOver."
    @State private var synthesizer = AVSpeechSynthesizer()

    private let voiceIds = ["af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "bf_emma", "bm_george"]

    var body: some View {
        NavigationStack {
            List {
                // Activation Guide & Device Memory / Jetsam Guard Banner
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Label("Enable as System Voice on iPadOS / iOS", systemImage: "waveform.circle.fill")
                            .font(.headline)
                            .foregroundStyle(.tint)
                        Text("Open Settings → Accessibility → Spoken Content → Voices → English → Neural Heart Natural (or Neural Michael Natural) and enable Speak Selection / Speak Screen.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        let availMb = DeviceMemoryGuard.availableMemoryMB()
                        let ramText = String(format: "%.1f GB RAM", DeviceMemoryGuard.physicalMemoryGB)
                        Text(
                            DeviceMemoryGuard.isConstrainedEdgeDevice
                                ? "Device Guard: \(ramText) (Constrained Edge — ~\(availMb) MB available). Keep on-device models <=500 MB (e.g. Phonon 31M, Kokoro INT8) or use LAN Hub."
                                : "Device Guard: \(ramText) (~\(availMb) MB available via os_proc_available_memory). Keep a CPU/CoreML fallback for lock-screen audio."
                        )
                        .font(.caption)
                        .foregroundStyle(DeviceMemoryGuard.isConstrainedEdgeDevice ? .orange : .secondary)
                        Button("Refresh System Voice Registry") {
                            AVSpeechSynthesisProviderVoice.updateSpeechVoices()
                            statusText = "Refreshed AVSpeechSynthesisProviderVoice registry."
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    .padding(.vertical, 4)
                }

                // Latency Profile Picker
                Section("Latency Profile") {
                    Picker("Latency Profile", selection: $config.latencyProfile) {
                        ForEach(LatencyProfile.allCases) { profile in
                            Text(profile.displayName).tag(profile)
                        }
                    }
                    .pickerStyle(.segmented)

                    Text(config.latencyProfile.subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                // Click-to-Switch Model Picker
                Section("Click-to-Switch Neural Model") {
                    ForEach(SharedCatalog.models) { model in
                        Button {
                            config.activeModelId = model.id
                            statusText = "Active model switched to \(model.name)."
                        } label: {
                            HStack(alignment: .top, spacing: 12) {
                                Image(systemName: config.activeModelId == model.id ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(config.activeModelId == model.id ? Color.accentColor : Color.secondary)
                                    .font(.title3)

                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text(model.name)
                                            .font(.headline)
                                            .foregroundStyle(.primary)
                                        Spacer()
                                        Text(DeviceMemoryGuard.canSafelyLoadOnDevice(model: model) ? "On-Device" : "LAN Hub")
                                            .font(.caption2.weight(.semibold))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(
                                                DeviceMemoryGuard.canSafelyLoadOnDevice(model: model)
                                                    ? Color.green.opacity(0.18)
                                                    : Color.orange.opacity(0.18)
                                            )
                                            .clipShape(Capsule())
                                        Text("\(model.diskMb) MB")
                                            .font(.caption.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text("\(model.hardwareHint) • \(Int(model.paramsM))M params • \(model.ramMb) MB RAM")
                                        .font(.caption)
                                        .foregroundStyle(.tint)
                                    Text(model.summary)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }

                // Voice Blender & Rate
                Section("Voice Blend & Pacing") {
                    Picker("Primary Voice", selection: $config.primaryVoice) {
                        ForEach(voiceIds, id: \.self) { id in
                            Text(id).tag(id)
                        }
                    }
                    Picker("Secondary Voice", selection: $config.secondaryVoice) {
                        Text("None").tag("")
                        ForEach(voiceIds, id: \.self) { id in
                            Text(id).tag(id)
                        }
                    }
                    VStack(alignment: .leading) {
                        Text("Blend Ratio: \(Int(config.blendRatio * 100))% primary")
                            .font(.subheadline)
                        Slider(value: $config.blendRatio, in: 0...1)
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Speaking Rate: %.2fx", config.speakingRate))
                            .font(.subheadline)
                        Slider(value: $config.speakingRate, in: 0.65...1.40)
                    }
                }

                // Optional LAN Hub Offload
                Section("Optional Desktop LAN Hub") {
                    TextField("http://192.168.1.10:8765", text: $config.lanHubUrl)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Text("Leave blank for pure on-device CoreML/MLX/ONNX synthesis, or point to your Mac/PC Neural System Voice Hub for studio models.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                // Live Audition
                Section("Live Audition") {
                    TextEditor(text: $sampleText)
                        .frame(minHeight: 72)

                    HStack {
                        Button("Speak via System Extension") {
                            speakAudition()
                        }
                        .buttonStyle(.borderedProminent)

                        Button("Stop") {
                            synthesizer.stopSpeaking(at: .immediate)
                        }
                        .buttonStyle(.bordered)
                    }

                    Text(statusText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Neural System Voice")
            .onChange(of: config) { newValue in
                SharedConfigStore.shared.save(newValue)
            }
        }
    }

    private func speakAudition() {
        synthesizer.stopSpeaking(at: .immediate)
        let utterance = AVSpeechUtterance(string: sampleText)
        let targetId = SharedCatalog.voices.first?.id ?? ""
        if let voice = AVSpeechSynthesisVoice(identifier: targetId) {
            utterance.voice = voice
            statusText = "Speaking with \(voice.name) (\(config.activeModelId), \(config.latencyProfile.displayName))."
        } else {
            statusText = "Extension voice not yet registered; using fallback preview."
        }
        synthesizer.speak(utterance)
    }
}
