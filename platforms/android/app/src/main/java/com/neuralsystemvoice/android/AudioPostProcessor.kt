package com.neuralsystemvoice.android

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.tanh

object AudioPostProcessor {
    /**
     * Trims excessive leading/trailing silence, applies raised-cosine seam fades
     * (~6 ms) to eliminate chunk-boundary clicks, and runs a smooth tanh soft-clipper.
     */
    fun processAndEncodePcm16(
        samples: FloatArray,
        sampleRateHz: Int,
        profile: LatencyProfile
    ): ByteArray {
        if (samples.isEmpty()) return ByteArray(0)

        val threshold = 0.004f
        var firstActive = 0
        while (firstActive < samples.size && abs(samples[firstActive]) < threshold) {
            firstActive++
        }
        var lastActive = samples.size - 1
        while (lastActive > firstActive && abs(samples[lastActive]) < threshold) {
            lastActive--
        }

        val leadPad = (sampleRateHz * profile.leadingSilenceMs) / 1000
        val trailPad = (sampleRateHz * profile.trailingSilenceMs) / 1000

        val start = (firstActive - leadPad).coerceAtLeast(0)
        val end = (lastActive + trailPad).coerceAtMost(samples.size - 1)
        val length = (end - start + 1).coerceAtLeast(0)
        if (length == 0) return ByteArray(0)

        val fadeSamples = min(length / 4, (sampleRateHz * 6) / 1000)
        val pcm = ByteArray(length * 2)

        for (i in 0 until length) {
            var s = samples[start + i]

            if (fadeSamples > 0) {
                if (i < fadeSamples) {
                    val gain = 0.5f * (1f - cos(PI * i / fadeSamples).toFloat())
                    s *= gain
                } else if (i >= length - fadeSamples) {
                    val rem = length - 1 - i
                    val gain = 0.5f * (1f - cos(PI * rem / fadeSamples).toFloat())
                    s *= gain
                }
            }

            // Smooth soft-clipper prevents harsh digital saturation
            s = tanh(s.toDouble()).toFloat()
            val int16 = (s * 32767f).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
            pcm[i * 2] = (int16 and 0xFF).toByte()
            pcm[i * 2 + 1] = ((int16 shr 8) and 0xFF).toByte()
        }

        return pcm
    }
}
