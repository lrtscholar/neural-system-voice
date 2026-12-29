using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using Microsoft.Win32;

namespace NeuralSystemVoice.Sapi5;

/// <summary>
/// Runtime configuration loaded from %LOCALAPPDATA%\NeuralSystemVoice\config.json
/// (updated live by the Click-to-Switch Hub or Windows Tray/CLI controller).
/// </summary>
public sealed class EngineConfig
{
    public string HubUrl { get; set; } = "http://127.0.0.1:8765";
    public string ActiveModelId { get; set; } = "kokoro-82m-onnx-int8";
    public string LatencyProfile { get; set; } = "balanced";
    public string PrimaryVoice { get; set; } = "af_heart";
    public string SecondaryVoice { get; set; } = "af_bella";
    public double BlendRatio { get; set; } = 0.72;
    public double SpeakingRate { get; set; } = 1.0;
    public int SampleRateHz { get; set; } = 24000;

    public static string ConfigPath =>
        Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "NeuralSystemVoice",
            "config.json");

    public static EngineConfig Load()
    {
        try
        {
            if (File.Exists(ConfigPath))
            {
                var json = File.ReadAllText(ConfigPath);
                var opts = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
                var parsed = JsonSerializer.Deserialize<EngineConfig>(json, opts);
                if (parsed is not null)
                    return parsed;
            }
        }
        catch
        {
            // Fall back to defaults if config is momentarily being rewritten.
        }
        return new EngineConfig();
    }
}

/// <summary>
/// Dual-budget streaming chunker ensuring ultra-low TTFA on first clause
/// while feeding balanced sentence chunks thereafter.
/// </summary>
public static class StreamingChunker
{
    private static readonly Regex WhitespaceRe = new(@"\s+", RegexOptions.Compiled);
    private static readonly Regex SentenceSplitRe = new(@"(?<=[.!?…])\s+", RegexOptions.Compiled);

    public static (int FirstChunkMax, int SubsequentMax) BudgetsForProfile(string profile) =>
        profile.ToLowerInvariant() switch
        {
            "ultra-low" => (48, 160),
            "studio" => (180, 420),
            _ => (90, 240),
        };

    public static IEnumerable<string> Chunk(string rawText, string latencyProfile)
    {
        var text = WhitespaceRe.Replace(rawText.Trim(), " ");
        if (string.IsNullOrEmpty(text))
            yield break;

        var (firstMax, nextMax) = BudgetsForProfile(latencyProfile);
        var sentences = SentenceSplitRe.Split(text);
        var buffer = new StringBuilder();
        bool isFirst = true;

        foreach (var sentence in sentences)
        {
            var s = sentence.Trim();
            if (s.Length == 0) continue;

            int limit = isFirst ? firstMax : nextMax;
            if (buffer.Length > 0 && buffer.Length + 1 + s.Length > limit)
            {
                yield return buffer.ToString();
                buffer.Clear();
                isFirst = false;
                limit = nextMax;
            }

            if (s.Length > limit)
            {
                if (buffer.Length > 0)
                {
                    yield return buffer.ToString();
                    buffer.Clear();
                    isFirst = false;
                }
                foreach (var piece in SplitAtClauseOrSpace(s, limit))
                {
                    yield return piece;
                    isFirst = false;
                }
            }
            else
            {
                if (buffer.Length > 0) buffer.Append(' ');
                buffer.Append(s);
            }
        }

        if (buffer.Length > 0)
            yield return buffer.ToString();
    }

    private static IEnumerable<string> SplitAtClauseOrSpace(string text, int maxChars)
    {
        int start = 0;
        while (start < text.Length)
        {
            int remaining = text.Length - start;
            if (remaining <= maxChars)
            {
                yield return text.Substring(start).Trim();
                yield break;
            }

            int cut = text.LastIndexOfAny(new[] { ',', ';', ':', ' ' }, start + maxChars, maxChars);
            if (cut <= start) cut = start + maxChars;

            yield return text.Substring(start, cut - start + (text[cut] == ' ' ? 0 : 1)).Trim();
            start = cut + 1;
            while (start < text.Length && text[start] == ' ') start++;
        }
    }
}

/// <summary>
/// Native Windows SAPI 5 COM TTS Engine backed by the Neural System Voice local CPU Hub
/// (with zero-drop chunk streaming, raised-cosine seam fades, and instant interruption).
/// </summary>
[ComVisible(true)]
[Guid(SapiGuids.EngineClsid)]
[ClassInterface(ClassInterfaceType.None)]
public sealed class NeuralTtsComEngine : ISpTTSEngine, ISpObjectWithToken
{
    private static readonly HttpClient Http = new()
    {
        Timeout = TimeSpan.FromSeconds(15)
    };

    private ISpObjectToken? _token;
    private string? _tokenVoiceOverride;

    public int SetObjectToken(ISpObjectToken pToken)
    {
        _token = pToken;
        if (pToken.GetId(out var tokenId) == 0 && !string.IsNullOrEmpty(tokenId))
        {
            _tokenVoiceOverride = ReadVoiceOverrideFromRegistry(tokenId);
        }
        return 0; // S_OK
    }

    public int GetObjectToken(out ISpObjectToken? ppToken)
    {
        ppToken = _token;
        return _token is not null ? 0 : unchecked((int)0x8004503A); // SPERR_NOT_FOUND
    }

    public int GetOutputFormat(
        ref Guid pTargetFmtId,
        IntPtr pTargetWaveFormatEx,
        out Guid pOutputFormatId,
        out IntPtr ppCoMemOutputWaveFormatEx)
    {
        var cfg = EngineConfig.Load();
        uint sampleRate = (uint)(cfg.SampleRateHz > 0 ? cfg.SampleRateHz : 24000);

        pOutputFormatId = SapiGuids.SpdfIdWaveFormatEx;
        var wfx = new WaveFormatEx
        {
            wFormatTag = 1, // WAVE_FORMAT_PCM
            nChannels = 1,
            nSamplesPerSec = sampleRate,
            nAvgBytesPerSec = sampleRate * 2,
            nBlockAlign = 2,
            wBitsPerSample = 16,
            cbSize = 0
        };

        int size = Marshal.SizeOf<WaveFormatEx>();
        ppCoMemOutputWaveFormatEx = Marshal.AllocCoTaskMem(size);
        Marshal.StructureToPtr(wfx, ppCoMemOutputWaveFormatEx, false);
        return 0; // S_OK
    }

    public int Speak(
        uint dwSpeakFlags,
        ref Guid rguidFormatId,
        IntPtr pWaveFormatEx,
        IntPtr pTextFragList,
        ISpTTSEngineSite pOutputSite)
    {
        if (pTextFragList == IntPtr.Zero || pOutputSite is null)
            return unchecked((int)0x80070057); // E_INVALIDARG

        var fullText = ExtractTextFragments(pTextFragList);
        if (string.IsNullOrWhiteSpace(fullText))
            return 0;

        var cfg = EngineConfig.Load();
        double rateMultiplier = cfg.SpeakingRate;
        if (pOutputSite.GetRate(out int sapiRate) == 0)
        {
            // SAPI rate is [-10, +10]; map smoothly to [0.65, 1.40]
            rateMultiplier *= Math.Clamp(Math.Pow(1.045, sapiRate), 0.65, 1.40);
        }

        ushort sapiVolume = 100;
        _ = pOutputSite.GetVolume(out sapiVolume);
        float volumeScale = Math.Clamp(sapiVolume / 100.0f, 0.0f, 1.0f);

        string voice = !string.IsNullOrEmpty(_tokenVoiceOverride)
            ? _tokenVoiceOverride
            : cfg.PrimaryVoice;

        foreach (var chunk in StreamingChunker.Chunk(fullText, cfg.LatencyProfile))
        {
            if (((SpvActions)pOutputSite.GetActions()).HasFlag(SpvActions.Abort))
                return 0;

            byte[]? pcmBytes = SynthesizeChunkViaHub(cfg, chunk, voice, rateMultiplier);
            if (pcmBytes is null || pcmBytes.Length == 0)
                continue;

            ApplyVolumeAndSeamFade(pcmBytes, volumeScale);
            if (!WritePcmToSite(pOutputSite, pcmBytes))
                return 0; // Aborted mid-chunk
        }

        return 0; // S_OK
    }

    private static string ExtractTextFragments(IntPtr pFirstFrag)
    {
        var sb = new StringBuilder();
        IntPtr cur = pFirstFrag;
        int guard = 0;

        while (cur != IntPtr.Zero && guard++ < 4096)
        {
            var frag = Marshal.PtrToStructure<SpvTextFrag>(cur);
            if (frag.pTextStart != IntPtr.Zero && frag.ulTextLen > 0)
            {
                string piece = Marshal.PtrToStringUni(frag.pTextStart, (int)frag.ulTextLen);
                if (!string.IsNullOrWhiteSpace(piece))
                {
                    if (sb.Length > 0) sb.Append(' ');
                    sb.Append(piece.Trim());
                }
            }
            cur = frag.pNext;
        }
        return sb.ToString();
    }

    private static byte[]? SynthesizeChunkViaHub(EngineConfig cfg, string text, string voice, double speed)
    {
        try
        {
            var payload = new
            {
                model = cfg.ActiveModelId,
                input = text,
                voice,
                secondary_voice = cfg.SecondaryVoice,
                blend_ratio = cfg.BlendRatio,
                speed,
                profile = cfg.LatencyProfile,
                response_format = "pcm"
            };
            var json = JsonSerializer.Serialize(payload);
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{cfg.HubUrl.TrimEnd('/')}/v1/audio/speech")
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
            using var resp = Http.Send(req, CancellationToken.None);
            if (!resp.IsSuccessStatusCode)
                return null;

            using var stream = resp.Content.ReadAsStream();
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            byte[] raw = ms.ToArray();

            // Strip 44-byte WAV header if the server returned RIFF/WAVE instead of raw PCM
            if (raw.Length > 44 && raw[0] == 'R' && raw[1] == 'I' && raw[2] == 'F' && raw[3] == 'F')
            {
                int dataOffset = FindWavDataOffset(raw);
                byte[] pcm = new byte[raw.Length - dataOffset];
                Buffer.BlockCopy(raw, dataOffset, pcm, 0, pcm.Length);
                return pcm;
            }
            return raw;
        }
        catch
        {
            return null;
        }
    }

    private static int FindWavDataOffset(byte[] wav)
    {
        for (int i = 12; i < wav.Length - 8; i++)
        {
            if (wav[i] == 'd' && wav[i + 1] == 'a' && wav[i + 2] == 't' && wav[i + 3] == 'a')
                return i + 8;
        }
        return 44;
    }

    private static void ApplyVolumeAndSeamFade(byte[] pcm16, float volumeScale)
    {
        int sampleCount = pcm16.Length / 2;
        if (sampleCount == 0) return;
        int fadeSamples = Math.Min(sampleCount / 4, 144); // ~6 ms at 24 kHz

        for (int i = 0; i < sampleCount; i++)
        {
            short s = BitConverter.ToInt16(pcm16, i * 2);
            float sample = (s / 32768.0f) * volumeScale;

            if (i < fadeSamples)
            {
                float gain = 0.5f * (1.0f - MathF.Cos(MathF.PI * i / fadeSamples));
                sample *= gain;
            }
            else if (i >= sampleCount - fadeSamples)
            {
                int rem = sampleCount - 1 - i;
                float gain = 0.5f * (1.0f - MathF.Cos(MathF.PI * rem / fadeSamples));
                sample *= gain;
            }

            // Smooth tanh soft-clipper prevents harsh digital clipping
            sample = MathF.Tanh(sample);
            short outSample = (short)Math.Clamp((int)(sample * 32767.0f), short.MinValue, short.MaxValue);
            pcm16[i * 2] = (byte)(outSample & 0xFF);
            pcm16[i * 2 + 1] = (byte)((outSample >> 8) & 0xFF);
        }
    }

    private static bool WritePcmToSite(ISpTTSEngineSite site, byte[] pcmBytes)
    {
        const int sliceBytes = 4800; // 100 ms chunks for responsive interruption
        int offset = 0;
        var handle = GCHandle.Alloc(pcmBytes, GCHandleType.Pinned);
        try
        {
            IntPtr basePtr = handle.AddrOfPinnedObject();
            while (offset < pcmBytes.Length)
            {
                if (((SpvActions)site.GetActions()).HasFlag(SpvActions.Abort))
                    return false;

                int toWrite = Math.Min(sliceBytes, pcmBytes.Length - offset);
                int hr = site.Write(IntPtr.Add(basePtr, offset), (uint)toWrite, out _);
                if (hr < 0) return false;
                offset += toWrite;
            }
        }
        finally
        {
            handle.Free();
        }
        return true;
    }

    private static string? ReadVoiceOverrideFromRegistry(string tokenId)
    {
        try
        {
            // tokenId looks like: HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\NeuralSystemVoice_HeartNatural
            int slash = tokenId.IndexOf('\\');
            if (slash < 0) return null;
            string hive = tokenId.Substring(0, slash).ToUpperInvariant();
            string subPath = tokenId.Substring(slash + 1);

            using RegistryKey? root = hive == "HKEY_CURRENT_USER" ? Registry.CurrentUser : Registry.LocalMachine;
            using RegistryKey? key = root.OpenSubKey(subPath);
            return key?.GetValue("NeuralVoiceId") as string;
        }
        catch
        {
            return null;
        }
    }
}
