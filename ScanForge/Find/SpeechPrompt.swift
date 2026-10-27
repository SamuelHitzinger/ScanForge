import AVFoundation
import Observation
import Speech

/// On-device speech-to-text for the object prompt. Never falls back to server recognition:
/// if on-device recognition is unavailable the UI offers typing instead.
@MainActor
@Observable
final class SpeechPrompt {
    private(set) var isListening = false
    private(set) var isStarting = false
    private(set) var transcript = ""
    private(set) var errorMessage: String?

    @ObservationIgnored private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    @ObservationIgnored private let audioEngine = AVAudioEngine()
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    /// Bumped by every start and stop. A start (which awaits permissions) or a recognition
    /// callback only proceeds while its generation is still current.
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var tapInstalled = false
    @ObservationIgnored private var audioSessionActive = false

    var isAvailable: Bool {
        guard let recognizer else { return false }
        return recognizer.isAvailable && recognizer.supportsOnDeviceRecognition
    }

    func toggle() async {
        if isListening || isStarting { stop() } else { await start() }
    }

    func start() async {
        guard !isListening, !isStarting else { return }
        generation += 1
        let current = generation
        isStarting = true
        defer { if generation == current { isStarting = false } }
        errorMessage = nil

        guard isAvailable else {
            errorMessage = "On-device speech recognition isn't available. Type the object name instead."
            return
        }
        let speechStatus = await withCheckedContinuation { (cont: CheckedContinuation<SFSpeechRecognizerAuthorizationStatus, Never>) in
            SFSpeechRecognizer.requestAuthorization { cont.resume(returning: $0) }
        }
        guard generation == current else { return } // stopped / left while asking
        guard speechStatus == .authorized else {
            errorMessage = "Speech recognition permission denied. Type the object name instead."
            return
        }
        let micAllowed = await AVAudioApplication.requestRecordPermission()
        guard generation == current else { return }
        guard micAllowed else {
            errorMessage = "Microphone permission denied. Type the object name instead."
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)
            audioSessionActive = true

            let request = SFSpeechAudioBufferRecognitionRequest()
            request.requiresOnDeviceRecognition = true
            request.shouldReportPartialResults = true
            request.taskHint = .search
            self.request = request

            let input = audioEngine.inputNode
            let format = input.outputFormat(forBus: 0)
            input.removeTap(onBus: 0)
            input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                request.append(buffer)
            }
            tapInstalled = true
            audioEngine.prepare()
            try audioEngine.start()
            transcript = ""
            isListening = true

            task = recognizer?.recognitionTask(with: request) { [weak self] result, error in
                let text = result?.bestTranscription.formattedString
                let isFinal = result?.isFinal ?? false
                Task { @MainActor in
                    guard let self, self.generation == current else { return }
                    if let text { self.transcript = text }
                    if error != nil || isFinal { self.stop() }
                }
            }
        } catch {
            errorMessage = "Couldn't start listening: \(error.localizedDescription)"
            stop()
        }
    }

    /// Always safe to call: invalidates any pending start and releases whatever was set up.
    func stop() {
        generation += 1
        isStarting = false
        if audioEngine.isRunning { audioEngine.stop() }
        if tapInstalled {
            audioEngine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        request?.endAudio()
        task?.cancel()
        request = nil
        task = nil
        isListening = false
        if audioSessionActive {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            audioSessionActive = false
        }
    }
}
