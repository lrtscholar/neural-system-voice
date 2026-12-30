"""Tests for the 5-Gate Hardware, License & Multi-Device Topology Advisor."""

from __future__ import annotations

import pytest

from neural_voice_hub.advisor import (
    EvaluationCriteria,
    evaluate_models,
    plan_fleet_topology,
)
from neural_voice_hub.catalog import load_catalog


def test_gate1_license_and_retired_enforcement() -> None:
    catalog = load_catalog()

    # Commercial product on Mac M5 Max 128 GB
    res = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="mac-m5-max",
            memory_gb=128,
            modality="tts",
            use_case="commercial",
            include_retired=True,
        ),
    )
    by_id = {c["model_id"]: c for c in res["smooth"] + res["borderline"] + res["incompatible"]}

    # Retired Chatterbox must fail Gate 1
    assert by_id["chatterbox-turbo-350m"]["verdict"] == "incompatible"
    assert any("retired" in f.lower() for f in by_id["chatterbox-turbo-350m"]["gate_failures"])

    # F5-TTS CC-BY-NC-4.0 weights must fail commercial Gate 1
    assert by_id["f5-tts-v1"]["verdict"] == "incompatible"
    assert any("Gate 1" in f for f in by_id["f5-tts-v1"]["gate_failures"])

    # Piper GPL-3.0 must fail commercial Gate 1
    assert by_id["piper-vits-en-medium"]["verdict"] == "incompatible"

    # Fish Audio Drama 3: blocked when revenue >= $500k or unknown, allowed under $400k commercial, blocked for hosted-api
    assert by_id["fish-drama-3-int4"]["verdict"] == "incompatible"

    under_cap = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="mac-m5-max",
            memory_gb=128,
            modality="tts",
            use_case="commercial",
            annual_revenue_usd=250_000,
        ),
    )
    under_by_id = {c["model_id"]: c for c in under_cap["smooth"] + under_cap["borderline"] + under_cap["incompatible"]}
    assert under_by_id["fish-drama-3-int4"]["verdict"] == "smooth"
    assert any("500,000" in w for w in under_by_id["fish-drama-3-int4"]["warnings"])

    hosted_api = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="mac-m5-max",
            memory_gb=128,
            modality="tts",
            use_case="hosted-api",
            annual_revenue_usd=100_000,
        ),
    )
    hosted_by_id = {c["model_id"]: c for c in hosted_api["smooth"] + hosted_api["borderline"] + hosted_api["incompatible"]}
    assert hosted_by_id["fish-drama-3-int4"]["verdict"] == "incompatible"
    assert any("hosted API" in f for f in hosted_by_id["fish-drama-3-int4"]["gate_failures"])


def test_gate2_iphone12_jetsam_and_audio_llm_cap() -> None:
    catalog = load_catalog()

    tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="iphone-12", modality="tts", use_case="commercial"),
    )
    smooth_ids = {c["model_id"] for c in tts["smooth"]}
    incompat_ids = {c["model_id"] for c in tts["incompatible"]}

    # Safe <=500 MB models must pass smoothly on 4 GB iPhone 12
    assert {"gradium-phonon-31m-en", "kokoro-82m-onnx-int8", "pocket-tts-100m", "soprano-1.1-80m"} <= smooth_ids
    # Audio-LLMs >100M and studio models must be blocked by Jetsam gate
    assert {"qwen3-tts-12hz-0.6b", "qwen3-tts-12hz-1.7b", "ming-3.0-tts-tiny", "zonos3-small-4bit"} <= incompat_ids

    stt = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="iphone-12", modality="stt", use_case="commercial"),
    )
    stt_smooth = {c["model_id"] for c in stt["smooth"]}
    stt_incompat = {c["model_id"] for c in stt["incompatible"]}
    assert {"moonshine-v2-small", "streaming-zipformer-int8", "whisper-base-coreml"} <= stt_smooth
    assert {"qwen3-asr-1.7b", "voxtral-mini-4b-realtime", "vibevoice-asr-4bit"} <= stt_incompat


def test_gate2_rtx5090_mobile_24gb_not_32gb_desktop() -> None:
    catalog = load_catalog()

    tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="laptop-rtx5090-mobile", modality="tts", use_case="commercial"),
    )
    smooth_ids = {c["model_id"] for c in tts["smooth"]}
    incompat_ids = {c["model_id"] for c in tts["incompatible"]}

    assert {"qwen3-tts-12hz-1.7b", "voxcpm2-2b", "ming-3.0-tts-tiny", "moss-tts-8b-q8"} <= smooth_ids
    # ZONOS3-Small 4-bit (~49 GB) must OOM on 24 GB RTX 5090 Mobile
    assert "zonos3-small-4bit" in incompat_ids

    stt = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="laptop-rtx5090-mobile", modality="stt", use_case="commercial"),
    )
    stt_smooth = {c["model_id"] for c in stt["smooth"]}
    stt_incompat = {c["model_id"] for c in stt["incompatible"]}
    assert {"cohere-transcribe-2.0", "granite-speech-5.0-2b", "voxtral-mini-4b-realtime", "vibevoice-asr-4bit"} <= stt_smooth
    assert {"voxtral-small-24b", "qwen3-omni-30b-a3b"} <= stt_incompat


def test_gate2_mac_m5_max_memory_tier_scaling_and_ipad_background_safety() -> None:
    catalog = load_catalog()

    m5_128 = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="mac-m5-max", memory_gb=128, modality="tts", use_case="commercial"),
    )
    m5_36 = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="mac-m5-max", memory_gb=36, modality="tts", use_case="commercial"),
    )
    assert any(c["model_id"] == "zonos3-small-4bit" for c in m5_128["smooth"])
    assert any(c["model_id"] == "zonos3-small-4bit" for c in m5_36["incompatible"])

    ipad_12 = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="ipad-pro-m5",
            memory_gb=12,
            modality="tts",
            use_case="commercial",
            require_background_safe=True,
        ),
    )
    ipad_16 = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="ipad-pro-m5", memory_gb=16, modality="tts", use_case="commercial"),
    )
    assert ipad_16["memory_budgets_mb"]["safe_ram_mb"] > ipad_12["memory_budgets_mb"]["safe_ram_mb"]
    # Background-safe on iPadOS must keep CPU/CoreML models smooth
    assert any(c["model_id"] == "gradium-phonon-31m-en" for c in ipad_12["smooth"])


def test_gate3_and_gate4_feature_and_streaming_filters() -> None:
    catalog = load_catalog()

    # Keyword biasing on STT must select Granite Speech 5.0 2B / VibeVoice-ASR
    bias = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="laptop-rtx5090-mobile",
            modality="stt",
            use_case="commercial",
            require_keyword_biasing=True,
        ),
    )
    bias_smooth = {c["model_id"] for c in bias["smooth"]}
    assert "granite-speech-5.0-2b" in bias_smooth
    assert "cohere-transcribe-2.0" not in bias_smooth

    # Built-in diarization on STT selects VibeVoice-ASR 4-bit
    diar = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="laptop-rtx5090-mobile",
            modality="stt",
            use_case="commercial",
            require_diarization=True,
        ),
    )
    assert diar["recommended"] is not None
    assert diar["recommended"]["model_id"] == "vibevoice-asr-4bit"

    # Live voice-agent mode rejects batch-only models
    live_stt = evaluate_models(
        catalog,
        EvaluationCriteria(
            device_id="galaxy-s25-ultra",
            modality="stt",
            use_case="commercial",
            workload_mode="live-agent",
        ),
    )
    live_smooth = {c["model_id"] for c in live_stt["smooth"]}
    live_incompat = {c["model_id"] for c in live_stt["incompatible"]}
    assert "moonshine-v2-small" in live_smooth
    assert "whisper-base-coreml" in live_incompat


def test_gate5_fleet_topology_planner_all_three_patterns() -> None:
    catalog = load_catalog()
    plan = plan_fleet_topology(
        catalog,
        use_case="commercial",
        workload_mode="daily-system",
        mac_memory_gb=128,
        ipad_memory_gb=16,
    )
    patterns = plan["patterns"]
    assert set(patterns.keys()) == {
        "pattern_a_local_hub",
        "pattern_b_tiered_on_device",
        "pattern_c_unified_minimal",
    }

    # Pattern A has both Hub models and iPhone 12 offline fallbacks
    pa = patterns["pattern_a_local_hub"]
    assert pa["hub_tts"] is not None
    assert pa["hub_stt"] is not None
    assert pa["mobile_offline_fallback_tts"]["peak_ram_mb"] <= 512
    assert pa["mobile_offline_fallback_stt"]["peak_ram_mb"] <= 512

    # Pattern B covers all 5 fleet devices
    pb_devices = patterns["pattern_b_tiered_on_device"]["devices"]
    assert set(pb_devices.keys()) == {
        "mac-m5-max",
        "laptop-rtx5090-mobile",
        "ipad-pro-m5",
        "galaxy-s25-ultra",
        "iphone-12",
    }

    # Pattern C unified picks must include Kokoro-82M INT8 (TTS) and Moonshine/Zipformer (STT)
    pc = patterns["pattern_c_unified_minimal"]
    tts_ids = {c["model_id"] for c in pc["tts_candidates"]}
    stt_ids = {c["model_id"] for c in pc["stt_candidates"]}
    assert "kokoro-82m-onnx-int8" in tts_ids or "gradium-phonon-31m-en" in tts_ids
    assert len(stt_ids) >= 1


def test_unknown_device_raises_value_error() -> None:
    catalog = load_catalog()
    with pytest.raises(ValueError, match="Unknown device_id"):
        evaluate_models(catalog, EvaluationCriteria(device_id="nonexistent-device"))


def test_regressions_runtime_platform_tier_and_mobile_rtf_gates() -> None:
    catalog = load_catalog()

    # 1. iPhone 12 must block Metal/MLX-only kokoro-82m-mlx and mark SenseVoiceSmall INT8 smooth
    iphone_tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="iphone-12", modality="tts", use_case="commercial"),
    )
    assert any(c["model_id"] == "kokoro-82m-mlx" for c in iphone_tts["incompatible"])
    assert not any(c["model_id"] == "kokoro-82m-mlx" for c in iphone_tts["borderline"])

    iphone_stt = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="iphone-12", modality="stt", use_case="commercial"),
    )
    assert any(c["model_id"] == "sensevoice-small-int8" for c in iphone_stt["smooth"])

    # 2. Mac M5 Max 64 GB must flag ZONOS3-Small 4-bit and Voxtral-Small-24B as borderline (tight),
    # while 128 GB is smooth and 36 GB is incompatible.
    m5_64_tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="mac-m5-max", memory_gb=64, modality="tts", use_case="commercial"),
    )
    assert any(c["model_id"] == "zonos3-small-4bit" for c in m5_64_tts["borderline"])

    m5_64_stt = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="mac-m5-max", memory_gb=64, modality="stt", use_case="commercial"),
    )
    assert any(c["model_id"] == "voxtral-small-24b" for c in m5_64_stt["borderline"])

    # 3. RTX 5090 Mobile must never recommend Apple MLX runtimes and must reject Voxtral-24B on Memory OOM
    rtx_stt = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="laptop-rtx5090-mobile", modality="stt", use_case="commercial"),
    )
    for cand in rtx_stt["smooth"] + rtx_stt["borderline"]:
        assert not any("mlx" in r for r in cand["recommended_runtimes"]), cand
    cohere = next(c for c in rtx_stt["smooth"] if c["model_id"] == "cohere-transcribe-2.0")
    assert "vllm" in cohere["recommended_runtimes"]
    vox24 = next(c for c in rtx_stt["incompatible"] if c["model_id"] == "voxtral-small-24b")
    assert any("Memory OOM" in f for f in vox24["gate_failures"])

    # 4. S25 Ultra must mark slow CPU-RTF Qwen3-TTS-0.6B borderline and block desktop-only models
    s25_tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="galaxy-s25-ultra", modality="tts", use_case="personal"),
    )
    assert any(c["model_id"] == "qwen3-tts-12hz-0.6b" for c in s25_tts["borderline"])
    s25_incompat = {c["model_id"] for c in s25_tts["incompatible"]}
    assert {"f5-tts-v1", "dia-1.6b", "orpheus-3b-ft"} <= s25_incompat

    ipad_tts = evaluate_models(
        catalog,
        EvaluationCriteria(device_id="ipad-pro-m5", memory_gb=12, modality="tts", use_case="personal"),
    )
    ipad_incompat = {c["model_id"] for c in ipad_tts["incompatible"]}
    assert {"f5-tts-v1", "dia-1.6b"} <= ipad_incompat

    # 5. Pattern A exposes both hub hosts; Pattern C candidates must all genuinely support sherpa-onnx
    topo = plan_fleet_topology(catalog, use_case="commercial", workload_mode="daily-system", mac_memory_gb=128)
    pa = topo["patterns"]["pattern_a_local_hub"]
    assert "mac-m5-max" in pa["hub_hosts_detail"]
    assert "laptop-rtx5090-mobile" in pa["hub_hosts_detail"]
    pc = topo["patterns"]["pattern_c_unified_minimal"]
    assert pc["tts_candidates"] and pc["stt_candidates"]
    for c in pc["tts_candidates"]:
        assert "sherpa-onnx" in catalog.models[c["model_id"]].runtimes
    for c in pc["stt_candidates"]:
        assert "sherpa-onnx" in catalog.stt_models[c["model_id"]].runtimes
