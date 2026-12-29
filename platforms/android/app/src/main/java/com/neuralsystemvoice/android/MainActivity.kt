package com.neuralsystemvoice.android

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = EnginePreferences(applicationContext)
        val engine = OnnxTtsEngine(applicationContext)

        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    NeuralVoiceDashboard(
                        prefs = prefs,
                        engine = engine,
                        onOpenSystemTtsSettings = {
                            val intent = Intent("com.android.settings.TTS_SETTINGS").apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                            }
                            startActivity(intent)
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun NeuralVoiceDashboard(
    prefs: EnginePreferences,
    engine: OnnxTtsEngine,
    onOpenSystemTtsSettings: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var selectedModelId by remember { mutableStateOf(prefs.activeModelId) }
    var selectedProfile by remember { mutableStateOf(prefs.latencyProfile) }
    var primaryVoice by remember { mutableStateOf(prefs.primaryVoice) }
    var secondaryVoice by remember { mutableStateOf(prefs.secondaryVoice) }
    var blendRatio by remember { mutableFloatStateOf(prefs.blendRatio) }
    var speakingRate by remember { mutableFloatStateOf(prefs.speakingRate) }
    var lanHubUrl by remember { mutableStateOf(prefs.lanHubUrl) }
    var statusMessage by remember { mutableStateOf("Ready — changes apply instantly to Android System TTS.") }
    var isTesting by remember { mutableStateOf(false) }

    Scaffold { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp, vertical = 12.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text(
                text = "Neural System Voice",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = "Click-to-Switch On-Device Neural TTS Engine for TalkBack, Select to Speak & Read Aloud",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            // One-tap Android System TTS Default Settings button
            Button(
                onClick = onOpenSystemTtsSettings,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Set as Default Android TTS Engine (System Settings)")
            }

            // Latency Profile selector
            Text("Latency Profile", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                LatencyProfile.entries.forEach { profile ->
                    FilterChip(
                        selected = selectedProfile == profile,
                        onClick = {
                            selectedProfile = profile
                            prefs.latencyProfile = profile
                            statusMessage = "Switched latency profile to ${profile.label} (first chunk ${profile.firstChunkChars} chars)."
                        },
                        label = { Text(profile.label) },
                        modifier = Modifier.weight(1f)
                    )
                }
            }
            Text(
                text = selectedProfile.subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            // Click-to-Switch Model Picker
            Text("Click-to-Switch TTS Model", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            ModelCatalog.models.forEach { model ->
                val isSelected = model.id == selectedModelId
                val installed = remember(model.id) { engine.isModelDownloaded(model) }
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable {
                            selectedModelId = model.id
                            prefs.activeModelId = model.id
                            statusMessage = "Active model set to ${model.name}."
                        },
                    border = if (isSelected) BorderStroke(2.dp, MaterialTheme.colorScheme.primary) else null,
                    colors = CardDefaults.cardColors(
                        containerColor = if (isSelected) {
                            MaterialTheme.colorScheme.primaryContainer
                        } else {
                            MaterialTheme.colorScheme.surfaceVariant
                        }
                    )
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text(model.name, fontWeight = FontWeight.SemiBold)
                            Text(
                                text = if (installed) "Installed" else "Weights: ${model.diskMb} MB",
                                style = MaterialTheme.typography.labelSmall
                            )
                        }
                        Text(
                            text = "${model.tier.displayLabel} • ${model.paramsM}M params • ${model.ramMb} MB RAM • ${model.license}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(model.summary, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }

            // Voice Blender
            Text("Voice Blender", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ModelCatalog.voices.take(4).forEach { v ->
                    FilterChip(
                        selected = primaryVoice == v.id,
                        onClick = {
                            primaryVoice = v.id
                            prefs.primaryVoice = v.id
                        },
                        label = { Text(v.displayName.substringBefore(" ")) }
                    )
                }
            }
            Text("Blend: ${(blendRatio * 100).roundToInt()}% $primaryVoice / ${((1f - blendRatio) * 100).roundToInt()}% $secondaryVoice")
            Slider(
                value = blendRatio,
                onValueChange = {
                    blendRatio = it
                    prefs.blendRatio = it
                },
                valueRange = 0f..1f
            )

            Text("Speaking Rate: ${"%.2f".format(speakingRate)}x")
            Slider(
                value = speakingRate,
                onValueChange = {
                    speakingRate = it
                    prefs.speakingRate = it
                },
                valueRange = 0.65f..1.40f
            )

            // Optional LAN Hub offload
            OutlinedTextField(
                value = lanHubUrl,
                onValueChange = {
                    lanHubUrl = it
                    prefs.lanHubUrl = it
                },
                label = { Text("Optional LAN Hub URL (e.g. http://192.168.1.10:8765)") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            // Live synthesis test
            OutlinedButton(
                enabled = !isTesting,
                onClick = {
                    isTesting = true
                    statusMessage = "Synthesizing live test sample..."
                    scope.launch {
                        val spec = ModelCatalog.byId(selectedModelId)
                        val startNs = System.nanoTime()
                        val pcm = withContext(Dispatchers.IO) {
                            engine.synthesizeChunkPcm16(
                                chunkText = "Neural System Voice is running smoothly on Android.",
                                spec = spec,
                                profile = selectedProfile,
                                primaryVoice = primaryVoice,
                                secondaryVoice = secondaryVoice,
                                blendRatio = blendRatio,
                                speakingRate = speakingRate,
                                lanHubUrl = lanHubUrl
                            )
                        }
                        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000
                        withContext(Dispatchers.IO) {
                            playPcm16(pcm, spec.sampleRateHz)
                        }
                        statusMessage = "Played ${pcm.size / 2} samples @ ${spec.sampleRateHz} Hz (TTFA ${elapsedMs} ms). Model dir: ${engine.modelsDir().absolutePath}"
                        isTesting = false
                    }
                },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(if (isTesting) "Synthesizing..." else "Test Active Voice & Measure TTFA")
            }

            Text(
                text = statusMessage,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.secondary
            )
            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

private fun playPcm16(pcm: ByteArray, sampleRateHz: Int) {
    if (pcm.isEmpty()) return
    val minBuf = AudioTrack.getMinBufferSize(
        sampleRateHz,
        AudioFormat.CHANNEL_OUT_MONO,
        AudioFormat.ENCODING_PCM_16BIT
    )
    val track = AudioTrack.Builder()
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        )
        .setAudioFormat(
            AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRateHz)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()
        )
        .setBufferSizeInBytes(maxOf(minBuf, pcm.size))
        .setTransferMode(AudioTrack.MODE_STATIC)
        .build()

    track.write(pcm, 0, pcm.size)
    track.play()
    val durationMs = ((pcm.size / 2.0) / sampleRateHz * 1000.0).toLong() + 120L
    Thread.sleep(durationMs)
    track.stop()
    track.release()
}
