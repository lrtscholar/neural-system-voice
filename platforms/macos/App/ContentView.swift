//
//  ContentView.swift
//  KokoroVoice
//
//  Model & Latency Profile Switcher + verification & live benchmark UI
//  for macOS Native System Voices (Kokoro-82M MLX + Companion CPU Hub).
//

import AVFoundation
import SwiftUI

final class SpeechBenchmarkController: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published var isBenchmarking = false
    @Published var benchmarkResult: String = ""
    @Published var hubStatus: String = "Checking local Hub…"
    @Published var hubOnline = false
    @Published var hubInstalledModelIDs: Set<String> = []

    private let synthesizer = AVSpeechSynthesizer()
    private var audioPlayer: AVAudioPlayer?

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    func speak(text: String, voice: AVSpeechSynthesisVoice?, rateMultiplier: Double) {
        synthesizer.stopSpeaking(at: .immediate)
        audioPlayer?.stop()
        guard let voice else { return }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voice
        utterance.rate = Self.mappedRate(multiplier: rateMultiplier)
        synthesizer.speak(utterance)
    }

    func speakViaHub(text: String, engineID: String, profile: LatencyProfile, rateMultiplier: Double) {
        synthesizer.stopSpeaking(at: .immediate)
        audioPlayer?.stop()
        let baseURL = TuningStore.shared.hubBaseURL
        guard let url = URL(string: "\(baseURL)/v1/audio/speech") else { return }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload: [String: Any] = [
            "model": engineID,
            "input": text,
            "voice": "af_heart",
            "speed": rateMultiplier,
            "profile": profile.rawValue
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)

        URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
            guard let data, err == nil, !data.isEmpty else {
                DispatchQueue.main.async {
                    self?.benchmarkResult = "Hub request failed — start neural-system-voice/hub or select Kokoro-82M Native MLX."
                }
                return
            }
            DispatchQueue.main.async {
                do {
                    self?.audioPlayer = try AVAudioPlayer(data: data)
                    self?.audioPlayer?.play()
                } catch {
                    self?.benchmarkResult = "Hub audio playback failed: \(error.localizedDescription)"
                }
            }
        }.resume()
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
        audioPlayer?.stop()
    }

    func runBenchmark(voice: AVSpeechSynthesisVoice?, rateMultiplier: Double, profile: LatencyProfile) {
        guard !isBenchmarking, let voice else { return }
        isBenchmarking = true
        benchmarkResult = "Benchmarking \(voice.name) (\(profile.displayName))…"

        let sample = "Kokoro is running locally on Apple Silicon with tuned studio voices. Because the opening clause streams early, playback starts quickly while keeping natural human phrasing."
        let utterance = AVSpeechUtterance(string: sample)
        utterance.voice = voice
        utterance.rate = Self.mappedRate(multiplier: rateMultiplier)

        let start = CFAbsoluteTimeGetCurrent()
        var firstAudioTime: CFAbsoluteTime?
        var totalFrames: AVAudioFrameCount = 0
        var sampleRate: Double = 24_000
        var peak: Float = 0

        synthesizer.write(utterance) { [weak self] buffer in
            guard let pcm = buffer as? AVAudioPCMBuffer else { return }
            let frames = pcm.frameLength
            if frames > 0 {
                if firstAudioTime == nil {
                    firstAudioTime = CFAbsoluteTimeGetCurrent()
                }
                sampleRate = pcm.format.sampleRate
                totalFrames += frames
                if let ch = pcm.floatChannelData?[0] {
                    for i in 0..<Int(frames) {
                        let a = abs(ch[i])
                        if a > peak { peak = a }
                    }
                }
            } else {
                let wall = CFAbsoluteTimeGetCurrent() - start
                let ttfaMs = ((firstAudioTime ?? CFAbsoluteTimeGetCurrent()) - start) * 1000.0
                let duration = Double(totalFrames) / max(sampleRate, 1)
                let rtf = wall / max(duration, 0.001)
                DispatchQueue.main.async {
                    self?.isBenchmarking = false
                    self?.benchmarkResult = String(
                        format: "[%@] TTFA: %.0f ms · Audio: %.2f s · RTF: %.3f · Peak: %.2f · %.0f Hz",
                        profile.displayName, ttfaMs, duration, rtf, peak, sampleRate
                    )
                }
            }
        }
    }

    func refreshHubStatus() {
        let baseURL = TuningStore.shared.hubBaseURL
        guard let url = URL(string: "\(baseURL)/api/models") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        URLSession.shared.dataTask(with: req) { [weak self] data, response, error in
            guard let data, error == nil,
                  let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                DispatchQueue.main.async {
                    self?.hubOnline = false
                    self?.hubStatus = "Companion CPU Hub offline (\(baseURL)) — Native MLX ready"
                }
                return
            }
            var ids: Set<String> = []
            if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let models = json["models"] as? [[String: Any]] {
                for m in models {
                    if let id = m["id"] as? String { ids.insert(id) }
                }
            }
            DispatchQueue.main.async {
                self?.hubOnline = true
                self?.hubInstalledModelIDs = ids
                self?.hubStatus = "Companion CPU Hub connected (\(ids.count) catalog models)"
            }
        }.resume()
    }

    func syncSelectionToHub(engineID: String, profile: LatencyProfile) {
        guard hubOnline else { return }
        let baseURL = TuningStore.shared.hubBaseURL
        guard let url = URL(string: "\(baseURL)/api/select") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload: [String: Any] = [
            "model_id": engineID,
            "profile_id": profile.rawValue
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        URLSession.shared.dataTask(with: req).resume()
    }

    private static func mappedRate(multiplier: Double) -> Float {
        let base = Double(AVSpeechUtteranceDefaultSpeechRate)
        let scaled = Float(base * multiplier)
        return min(max(scaled, AVSpeechUtteranceMinimumSpeechRate), AVSpeechUtteranceMaximumSpeechRate)
    }
}

struct ContentView: View {
    private static let identifierPrefix = "com.vicnaum.kokorovoice."
    private static let preferredVoiceSuffix = ".heart_natural"

    @StateObject private var controller = SpeechBenchmarkController()
    @State private var kokoroVoices: [AVSpeechSynthesisVoice] = []
    @State private var selectedIdentifier: String = ""
    @State private var selectedProfile: LatencyProfile = TuningStore.shared.activeProfile
    @State private var selectedEngineID: String = TuningStore.shared.selectedEngineID
    @State private var rateMultiplier: Double = 1.0
    @State private var text = "Hello! I am Kokoro Heart Natural, tuned for low latency and lifelike speech running entirely on your Mac."

    private var selectedVoice: AVSpeechSynthesisVoice? {
        kokoroVoices.first(where: { $0.identifier == selectedIdentifier })
    }

    private var selectedEngine: TTSEngineEntry {
        TTSEngineCatalog.engine(forID: selectedEngineID)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .firstTextBaseline) {
                    Text("Kokoro Voice")
                        .font(.largeTitle.bold())
                    Text("v1.4 · Neural System Voice")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Refresh") {
                        reloadVoices()
                        controller.refreshHubStatus()
                    }
                }

                // System & Hub Status
                GroupBox("System Status") {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Image(systemName: kokoroVoices.isEmpty ? "xmark.circle.fill" : "checkmark.circle.fill")
                                .foregroundStyle(kokoroVoices.isEmpty ? .red : .green)
                            Text(kokoroVoices.isEmpty
                                 ? "No Kokoro voices registered yet. Click Refresh."
                                 : "\(kokoroVoices.count) Kokoro MLX system voice(s) active in macOS.")
                            Spacer()
                        }
                        HStack {
                            Image(systemName: controller.hubOnline ? "bolt.horizontal.circle.fill" : "circle.dashed")
                                .foregroundStyle(controller.hubOnline ? .green : .secondary)
                            Text(controller.hubStatus)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                        }
                    }
                    .padding(4)
                }

                // Click-to-Switch Latency Profile Pills
                GroupBox("Latency Profile") {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            ForEach(LatencyProfile.allCases) { profile in
                                Button {
                                    selectedProfile = profile
                                    TuningStore.shared.activeProfile = profile
                                    controller.syncSelectionToHub(engineID: selectedEngineID, profile: profile)
                                } label: {
                                    VStack(spacing: 2) {
                                        Text(profile.displayName)
                                            .font(.subheadline.weight(.semibold))
                                        Text("≤\(profile.targetTtfaMs) ms")
                                            .font(.caption2)
                                            .foregroundStyle(selectedProfile == profile ? .white.opacity(0.9) : .secondary)
                                    }
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 8)
                                    .padding(.horizontal, 10)
                                    .background(selectedProfile == profile ? Color.accentColor : Color.secondary.opacity(0.12))
                                    .foregroundStyle(selectedProfile == profile ? .white : .primary)
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                }
                                .buttonStyle(.plain)
                            }
                        }

                        Text("\(selectedProfile.subtitle) · First clause: \(selectedProfile.firstChunkChars) chars · Max chunk: \(selectedProfile.maxChunkChars) chars · Seam fade: \(Int(selectedProfile.seamFadeMs)) ms")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(4)
                }

                // Click-to-Switch TTS Engine & Model Picker
                GroupBox("TTS Engine & Model Switcher") {
                    VStack(alignment: .leading, spacing: 8) {
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            ForEach(TTSEngineCatalog.engines) { engine in
                                let isSelected = (selectedEngineID == engine.id)
                                let isAvailable = engine.isNativeAudioUnit || controller.hubOnline
                                Button {
                                    selectedEngineID = engine.id
                                    TuningStore.shared.selectedEngineID = engine.id
                                    controller.syncSelectionToHub(engineID: engine.id, profile: selectedProfile)
                                } label: {
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack {
                                            Text(engine.name)
                                                .font(.caption.weight(.semibold))
                                                .lineLimit(1)
                                            Spacer()
                                            Text(engine.isNativeAudioUnit ? "Installed" : (isAvailable ? "Hub" : "Catalog"))
                                                .font(.caption2.weight(.medium))
                                                .padding(.horizontal, 5)
                                                .padding(.vertical, 1)
                                                .background(engine.isNativeAudioUnit ? Color.green.opacity(0.18) : Color.secondary.opacity(0.15))
                                                .foregroundStyle(engine.isNativeAudioUnit ? .green : .secondary)
                                                .clipShape(Capsule())
                                        }
                                        Text("\(engine.runtimeLabel) · \(engine.diskMB) MB · ~\(String(format: "%.2f", engine.appleSiliconRTF)) RTF")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(8)
                                    .background(isSelected ? Color.accentColor.opacity(0.16) : Color.secondary.opacity(0.06))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8)
                                            .stroke(isSelected ? Color.accentColor : Color.secondary.opacity(0.2), lineWidth: isSelected ? 1.5 : 1)
                                    )
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                }
                                .buttonStyle(.plain)
                            }
                        }

                        Text(selectedEngine.summary)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(4)
                }

                // Voice Preview & Benchmark
                GroupBox("Test & Benchmark") {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("macOS Voice", selection: $selectedIdentifier) {
                            ForEach(kokoroVoices, id: \.identifier) { voice in
                                Text(voice.name).tag(voice.identifier)
                            }
                        }
                        .disabled(kokoroVoices.isEmpty)

                        HStack {
                            Text("Rate")
                                .frame(width: 44, alignment: .leading)
                            Slider(value: $rateMultiplier, in: 0.75...1.35, step: 0.05)
                            Text(String(format: "%.2f×", rateMultiplier))
                                .monospacedDigit()
                                .frame(width: 48, alignment: .trailing)
                        }

                        TextEditor(text: $text)
                            .font(.body)
                            .frame(height: 76)
                            .overlay(RoundedRectangle(cornerRadius: 4).stroke(.quaternary))

                        HStack {
                            Button(selectedEngine.isNativeAudioUnit ? "Speak (Native MLX)" : "Speak via Hub") {
                                if selectedEngine.isNativeAudioUnit {
                                    controller.speak(text: text, voice: selectedVoice, rateMultiplier: rateMultiplier)
                                } else {
                                    controller.speakViaHub(text: text, engineID: selectedEngine.id, profile: selectedProfile, rateMultiplier: rateMultiplier)
                                }
                            }
                            .keyboardShortcut(.defaultAction)
                            .disabled(selectedEngine.isNativeAudioUnit ? kokoroVoices.isEmpty : !controller.hubOnline)

                            Button("Stop") { controller.stop() }

                            Button("Benchmark Native MLX") {
                                controller.runBenchmark(voice: selectedVoice, rateMultiplier: rateMultiplier, profile: selectedProfile)
                            }
                            .disabled(kokoroVoices.isEmpty || controller.isBenchmarking)

                            Spacer()
                        }

                        if !controller.benchmarkResult.isEmpty {
                            Text(controller.benchmarkResult)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(4)
                }

                // System Voice Shortcut
                GroupBox("Set as macOS System Voice") {
                    HStack {
                        Text("System Settings → Accessibility → Spoken Content → System voice → Kokoro Heart Natural")
                            .font(.caption)
                        Spacer()
                        Button("Open Spoken Content") {
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.universalaccess?TextToSpeech") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                    }
                    .padding(4)
                }
            }
            .padding(20)
        }
        .onAppear {
            reloadVoices()
            controller.refreshHubStatus()
        }
    }

    private func reloadVoices() {
        kokoroVoices = AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.identifier.hasPrefix(Self.identifierPrefix) }
        if selectedIdentifier.isEmpty || !kokoroVoices.contains(where: { $0.identifier == selectedIdentifier }) {
            selectedIdentifier = kokoroVoices.first(where: { $0.identifier.hasSuffix(Self.preferredVoiceSuffix) })?.identifier
                ?? kokoroVoices.first?.identifier
                ?? ""
        }
    }
}

#Preview {
    ContentView()
}
