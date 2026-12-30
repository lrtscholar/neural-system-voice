"""5-Gate TTS & STT Hardware, License, and Multi-Device Topology Advisor.

Implements the strict evaluation order from the December 2026 Open-Source
TTS & STT Model Decision Guide across the 5-device target fleet:
  1. License Compliance Gate (code + weights, retired status, revenue/API caps)
  2. Hard Device Memory / Jetsam Gate (usable app RAM/VRAM, NOT sticker RAM)
  3. Architecture Fit Gate (Speech LLM vs Hybrid vs Non-LLM + feature fit)
  4. Latency / Streaming vs. Batch Gate (live voice agent vs offline batch)
  5. Multi-Device Topology Planner (Pattern A / Pattern B / Pattern C)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .catalog import DeviceProfile, ModelCatalog, ModelSpec, STTModelSpec

UseCase = Literal["commercial", "hosted-api", "internal", "personal"]
WorkloadMode = Literal["daily-system", "live-agent", "offline-batch"]
Modality = Literal["tts", "stt"]
Verdict = Literal["smooth", "borderline", "incompatible"]


@dataclass(frozen=True)
class EvaluationCriteria:
    """User constraints evaluated in strict 5-gate order."""

    device_id: str
    modality: Modality = "tts"
    memory_gb: int | None = None
    use_case: UseCase = "commercial"
    annual_revenue_usd: int | None = None
    workload_mode: WorkloadMode = "daily-system"
    require_cloning: bool = False
    require_multi_speaker: bool = False
    require_diarization: bool = False
    require_keyword_biasing: bool = False
    require_background_safe: bool = False
    prefer_non_llm: bool = False
    include_retired: bool = False


@dataclass(frozen=True)
class CandidateEvaluation:
    """Result of passing a single TTS or STT model through all gates."""

    model_id: str
    model_name: str
    modality: Modality
    tier: str
    architecture_category: str
    streaming_mode: str
    status: str
    verdict: Verdict
    score: float
    peak_ram_mb: float
    safe_budget_mb: int
    hard_budget_mb: int
    license: str
    commercial_safe: bool
    gate_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommended_runtimes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_license_gate(
    model: ModelSpec | STTModelSpec,
    criteria: EvaluationCriteria,
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []

    if model.status == "retired":
        failures.append(
            f"Gate 1 (Lifecycle): Model '{model.id}' is retired/unmaintained — do not plan new deployments."
        )

    lic_low = f"{model.license} {model.code_license} {model.weight_license}".lower()

    if criteria.use_case in ("commercial", "hosted-api"):
        if not model.commercial_safe:
            # Check if only blocked by revenue cap and user qualifies below cap
            if (
                model.revenue_cap_usd is not None
                and criteria.use_case == "commercial"
                and not (model.forbids_hosted_api and criteria.use_case == "hosted-api")
                and criteria.annual_revenue_usd is not None
                and criteria.annual_revenue_usd < model.revenue_cap_usd
            ):
                warnings.append(
                    f"Gate 1 (License): Permitted under USD {model.revenue_cap_usd:,} revenue cap ({model.license})."
                )
            else:
                failures.append(
                    f"Gate 1 (License): '{model.license}' is not cleared for '{criteria.use_case}' use."
                )
        if criteria.use_case == "hosted-api" and model.forbids_hosted_api:
            failures.append(
                f"Gate 1 (License): '{model.license}' strictly prohibits hosted API resale."
            )
        if "gpl-3" in lic_low and criteria.use_case in ("commercial", "hosted-api"):
            if not any("Gate 1 (License)" in f for f in failures):
                failures.append("Gate 1 (License): GPL-3.0 copyleft requires source disclosure / compliance review.")
    elif criteria.use_case == "internal":
        if "cc-by-nc" in lic_low or "non-commercial" in lic_low:
            warnings.append(
                f"Gate 1 (License): Non-commercial weights ({model.weight_license}) — verify internal business use compliance."
            )

    if model.license_caveats and not failures:
        warnings.append(f"Gate 1 (Caveat): {model.license_caveats}")

    return failures, warnings


def _check_memory_gate(
    model: ModelSpec | STTModelSpec,
    device: DeviceProfile,
    criteria: EvaluationCriteria,
) -> tuple[list[str], list[str], bool]:
    """Return (failures, warnings, is_borderline)."""
    failures: list[str] = []
    warnings: list[str] = []
    is_borderline = False

    prefer_mb, safe_mb, hard_mb = device.effective_budgets(criteria.memory_gb)
    peak_mb = float(model.worst_case_ram_mb)

    # Hard Audio-LLM parameter cap enforced across ALL fleet devices (not just iPhone 12)
    if (
        model.architecture_category in ("speech-llm", "omni-llm")
        and model.params_m > device.max_audio_llm_params_m
    ):
        failures.append(
            f"Gate 2 ({device.name} Audio-LLM Cap): Audio-LLM '{model.id}' ({model.params_m:.0f}M params) "
            f"exceeds {device.name} limit (max ~{device.max_audio_llm_params_m:.0f}M)."
        )

    # Strict runtime & platform compatibility gate
    shared_runtimes = [r for r in model.runtimes if r in device.primary_runtimes]
    if not shared_runtimes:
        failures.append(
            f"Gate 2 (Runtime): No supported runtime overlap for {device.name} "
            f"(model: {', '.join(model.runtimes)})."
        )
    elif device.platform not in model.platforms:
        # Allow iPadOS-tagged CPU/CoreML models on iPhone 12 only when runtime overlaps (still subject to Jetsam cap).
        # Desktop-only models (macos/windows only) must NOT leak onto mobile/tablet targets.
        allow_ios_from_ipados = (
            device.platform == "ios"
            and "ipados" in model.platforms
            and bool(set(shared_runtimes) & {"sherpa-onnx", "onnx-cpu", "xn-ptts", "fluidaudio-coreml", "whisper-cpp-coreml"})
        )
        if not allow_ios_from_ipados:
            failures.append(
                f"Gate 2 (Platform): '{model.id}' targets {', '.join(model.platforms)} "
                f"and is not supported on {device.name} ({device.platform})."
            )

    if peak_mb > hard_mb:
        failures.append(
            f"Gate 2 (Memory OOM): Peak working memory (~{peak_mb:.0f} MB) exceeds {device.name} "
            f"hard usable ceiling ({hard_mb} MB)."
        )
    elif peak_mb > safe_mb:
        is_borderline = True
        warnings.append(
            f"Gate 2 (Memory Tight): Peak working memory (~{peak_mb:.0f} MB) sits between safe "
            f"({safe_mb} MB) and hard ({hard_mb} MB) ceiling on {device.name}; quantize or offload."
        )
    elif device.id == "iphone-12" and peak_mb > prefer_mb:
        is_borderline = True
        warnings.append(
            f"Gate 2 (iPhone 12 Thermal/Jetsam): Peak ~{peak_mb:.0f} MB exceeds preferred <= {prefer_mb} MB "
            f"headroom on 4 GB iPhone 12; test real-device thermals and close background apps."
        )

    # Device-specific runtime traps
    if device.id == "laptop-rtx5090-mobile" and peak_mb >= 12000:
        warnings.append(
            "Gate 2 (RTX 5090 Mobile sm_120): Use FA2-Triton/FlashInfer (not upstream FlashAttention-4) "
            "and leave 2-4 GB VRAM headroom within the 24 GB GDDR7 ceiling."
        )
    if device.id == "ipad-pro-m5" and peak_mb >= 3500:
        warnings.append(
            "Gate 2 (iPad Pro M5): Enable com.apple.developer.kernel.increased-memory-limit, "
            "tune MLX.Memory.cacheLimit, and monitor os_proc_available_memory()."
        )
    if device.id == "galaxy-s25-ultra" and "litert-qnn" in model.runtimes:
        warnings.append(
            "Gate 2 (S25 Ultra QNN HTP): Hexagon NPU requires static fixed-shape context binaries + upstream VAD."
        )

    return failures, warnings, is_borderline


def _check_architecture_and_latency_gates(
    model: ModelSpec | STTModelSpec,
    device: DeviceProfile,
    criteria: EvaluationCriteria,
) -> tuple[list[str], list[str], bool]:
    failures: list[str] = []
    warnings: list[str] = []
    is_borderline = False

    # Gate 3: Architecture Fit
    if isinstance(model, ModelSpec):
        if criteria.require_cloning and not model.supports_voice_cloning:
            failures.append("Gate 3 (Architecture): Zero-shot voice cloning required, but model does not support it.")
        if criteria.require_multi_speaker and not model.supports_multi_speaker:
            failures.append("Gate 3 (Architecture): Multi-speaker dialogue required, but model does not support it.")
    else:
        if criteria.require_diarization and not model.supports_diarization:
            failures.append(
                "Gate 3 (Architecture): Built-in diarization required (or pair with sherpa-onnx WeSpeaker diarization)."
            )
        if criteria.require_keyword_biasing and not model.supports_keyword_biasing:
            failures.append("Gate 3 (Architecture): Domain keyword biasing required, but model does not support it.")

    if criteria.require_background_safe and not device.supports_background_metal:
        metal_only = set(model.runtimes).issubset({"mlx", "mlx-audio", "mlx-audio-swift"})
        if metal_only:
            failures.append(
                f"Gate 3 (Background Safety): '{model.id}' requires Metal/MLX, which invalidates on "
                f"{device.name} lock screen; pick a CPU/CoreML model."
            )
        elif any("mlx" in r for r in model.runtimes):
            warnings.append(
                "Gate 3 (Background Safety): Keep CPU (sherpa-onnx/xn-ptts) or CoreML/ANE fallback active for lock-screen playback."
            )

    # Mobile CPU speed / thermal guardrail (slower-than-real-time TTS on phone CPU -> borderline)
    if (
        isinstance(model, ModelSpec)
        and device.id in ("galaxy-s25-ultra", "iphone-12")
        and model.cpu_rtf_est > 1.0
    ):
        is_borderline = True
        warnings.append(
            f"Gate 4 (Mobile Thermal/RTF): Estimated CPU RTF (~{model.cpu_rtf_est:.2f}x) exceeds real-time on "
            f"{device.name}; expect slower synthesis or offload to LAN Hub."
        )

    # Gate 4: Latency / Streaming vs Batch
    if criteria.workload_mode == "live-agent":
        if model.streaming_mode == "batch":
            failures.append(
                f"Gate 4 (Streaming): Live voice agent requires causal/chunked streaming, but '{model.id}' is batch-only."
            )
        elif model.streaming_mode == "chunked-streaming":
            warnings.append(
                "Gate 4 (Streaming): Chunked streaming works with dual-budget chunking, though causal-streaming yields lower TTFA."
            )
        if isinstance(model, ModelSpec) and model.ttfa_ms_est is not None and model.ttfa_ms_est > 250:
            is_borderline = True
            warnings.append(
                f"Gate 4 (Latency): Estimated TTFA (~{model.ttfa_ms_est:.0f} ms) exceeds 250 ms live voice-agent target."
            )
        if isinstance(model, STTModelSpec) and model.latency_ms_est is not None and model.latency_ms_est > 500:
            is_borderline = True
            warnings.append(
                f"Gate 4 (Latency): Estimated chunk latency (~{model.latency_ms_est:.0f} ms) exceeds 500 ms live-agent target."
            )

    return failures, warnings, is_borderline


def _score_candidate(
    model: ModelSpec | STTModelSpec,
    device: DeviceProfile,
    criteria: EvaluationCriteria,
    verdict: Verdict,
) -> float:
    if verdict == "incompatible":
        return 0.0

    score = 50.0 if verdict == "smooth" else 25.0
    prefer_mb, safe_mb, _ = device.effective_budgets(criteria.memory_gb)

    # Quality proxy
    if isinstance(model, ModelSpec):
        if model.utmos_est is not None:
            score += (model.utmos_est - 3.5) * 20.0
        if model.ttfa_ms_est is not None and criteria.workload_mode in ("live-agent", "daily-system"):
            score += max(0.0, (250.0 - model.ttfa_ms_est) / 20.0)
    else:
        if model.wer_pct_est is not None:
            score += max(0.0, (12.0 - model.wer_pct_est) * 3.5)
        if model.latency_ms_est is not None and criteria.workload_mode == "live-agent":
            score += max(0.0, (500.0 - model.latency_ms_est) / 35.0)

    # Architecture fit bonus
    if criteria.prefer_non_llm and model.architecture_category == "non-llm":
        score += 12.0
    if criteria.workload_mode == "live-agent" and model.streaming_mode == "causal-streaming":
        score += 10.0

    # Memory headroom bonus on constrained mobile devices
    if device.id in ("iphone-12", "galaxy-s25-ultra", "ipad-pro-m5"):
        if model.worst_case_ram_mb <= prefer_mb:
            score += 8.0
        elif model.worst_case_ram_mb > safe_mb:
            score -= 8.0

    # Commercial license cleanliness bonus
    if model.commercial_safe and not model.license_caveats:
        score += 4.0

    return round(score, 2)


def evaluate_models(
    catalog: ModelCatalog,
    criteria: EvaluationCriteria,
) -> dict[str, Any]:
    """Run all catalog models for a modality through the 5-gate evaluator."""
    device = catalog.get_device(criteria.device_id)
    if device is None:
        valid = sorted(catalog.hardware_fleet.keys())
        raise ValueError(f"Unknown device_id: {criteria.device_id!r}. Valid devices: {valid}")

    prefer_mb, safe_mb, hard_mb = device.effective_budgets(criteria.memory_gb)
    pool: dict[str, ModelSpec] | dict[str, STTModelSpec] = (
        catalog.models if criteria.modality == "tts" else catalog.stt_models
    )

    evaluations: list[CandidateEvaluation] = []
    for model in pool.values():
        if model.status == "retired" and not criteria.include_retired:
            continue

        lic_fail, lic_warn = _check_license_gate(model, criteria)
        mem_fail, mem_warn, mem_border = _check_memory_gate(model, device, criteria)
        arch_fail, arch_warn, arch_border = _check_architecture_and_latency_gates(model, device, criteria)

        all_failures = lic_fail + mem_fail + arch_fail
        all_warnings = lic_warn + mem_warn + arch_warn

        if all_failures:
            verdict: Verdict = "incompatible"
        elif mem_border or arch_border:
            verdict = "borderline"
        else:
            verdict = "smooth"

        score = _score_candidate(model, device, criteria, verdict)
        matched_runtimes = [r for r in model.runtimes if r in device.primary_runtimes]

        evaluations.append(
            CandidateEvaluation(
                model_id=model.id,
                model_name=model.name,
                modality=criteria.modality,
                tier=model.tier,
                architecture_category=model.architecture_category,
                streaming_mode=model.streaming_mode,
                status=model.status,
                verdict=verdict,
                score=score,
                peak_ram_mb=model.worst_case_ram_mb,
                safe_budget_mb=safe_mb,
                hard_budget_mb=hard_mb,
                license=model.license,
                commercial_safe=model.commercial_safe,
                gate_failures=all_failures,
                warnings=all_warnings,
                recommended_runtimes=matched_runtimes,
            )
        )

    verdict_order = {"smooth": 0, "borderline": 1, "incompatible": 2}
    evaluations.sort(key=lambda e: (verdict_order[e.verdict], -e.score, e.peak_ram_mb))

    smooth = [e.to_dict() for e in evaluations if e.verdict == "smooth"]
    borderline = [e.to_dict() for e in evaluations if e.verdict == "borderline"]
    incompatible = [e.to_dict() for e in evaluations if e.verdict == "incompatible"]

    return {
        "device": device.to_dict(),
        "effective_memory_gb": criteria.memory_gb or device.default_memory_gb,
        "memory_budgets_mb": {
            "prefer_ram_mb": prefer_mb,
            "safe_ram_mb": safe_mb,
            "hard_ram_mb": hard_mb,
        },
        "criteria": asdict(criteria),
        "recommended": smooth[0] if smooth else (borderline[0] if borderline else None),
        "smooth": smooth,
        "borderline": borderline,
        "incompatible": incompatible,
    }


def plan_fleet_topology(
    catalog: ModelCatalog,
    *,
    use_case: UseCase = "commercial",
    annual_revenue_usd: int | None = None,
    workload_mode: WorkloadMode = "daily-system",
    mac_memory_gb: int = 64,
    ipad_memory_gb: int = 12,
    s25_memory_gb: int = 12,
) -> dict[str, Any]:
    """Generate Pattern A / B / C deployment blueprints across all 5 fleet devices."""
    memory_by_device = {
        "mac-m5-max": mac_memory_gb,
        "laptop-rtx5090-mobile": 24,
        "ipad-pro-m5": ipad_memory_gb,
        "galaxy-s25-ultra": s25_memory_gb,
        "iphone-12": 4,
    }

    per_device_on_device: dict[str, dict[str, Any]] = {}
    for did, mem_gb in memory_by_device.items():
        if did not in catalog.hardware_fleet:
            continue
        tts_eval = evaluate_models(
            catalog,
            EvaluationCriteria(
                device_id=did,
                modality="tts",
                memory_gb=mem_gb,
                use_case=use_case,
                annual_revenue_usd=annual_revenue_usd,
                workload_mode=workload_mode,
                require_background_safe=(did == "iphone-12"),
            ),
        )
        stt_eval = evaluate_models(
            catalog,
            EvaluationCriteria(
                device_id=did,
                modality="stt",
                memory_gb=mem_gb,
                use_case=use_case,
                annual_revenue_usd=annual_revenue_usd,
                workload_mode=workload_mode,
            ),
        )
        per_device_on_device[did] = {
            "device_name": catalog.hardware_fleet[did].name,
            "memory_gb": mem_gb,
            "tts": tts_eval["recommended"],
            "stt": stt_eval["recommended"],
        }

    # Pattern A: Local Hub (M5 Max or RTX 5090 Laptop) + Mobile Thin-Client w/ iPhone 12 offline fallback
    mac_entry = per_device_on_device.get("mac-m5-max", {})
    gpu_entry = per_device_on_device.get("laptop-rtx5090-mobile", {})
    hub_tts = mac_entry.get("tts") or gpu_entry.get("tts")
    hub_stt = mac_entry.get("stt") or gpu_entry.get("stt")
    edge_fallback_tts = per_device_on_device.get("iphone-12", {}).get("tts")
    edge_fallback_stt = per_device_on_device.get("iphone-12", {}).get("stt")

    # Pattern C: Unified Minimal Cross-Platform (models smooth on ALL 5 devices using shared sherpa-onnx INT8 runtime)
    def _common_smooth(modality: Modality) -> list[dict[str, Any]]:
        common_ids: set[str] | None = None
        eval_by_id: dict[str, dict[str, Any]] = {}
        pool = catalog.models if modality == "tts" else catalog.stt_models
        for did, mem_gb in memory_by_device.items():
            if did not in catalog.hardware_fleet:
                continue
            ev = evaluate_models(
                catalog,
                EvaluationCriteria(
                    device_id=did,
                    modality=modality,
                    memory_gb=mem_gb,
                    use_case=use_case,
                    annual_revenue_usd=annual_revenue_usd,
                    workload_mode=workload_mode,
                    prefer_non_llm=True,
                ),
            )
            ids = {
                c["model_id"]
                for c in ev["smooth"]
                if "sherpa-onnx" in pool[c["model_id"]].runtimes
            }
            common_ids = ids if common_ids is None else (common_ids & ids)
            for c in ev["smooth"]:
                if c["model_id"] in ids:
                    eval_by_id[c["model_id"]] = c
        if not common_ids:
            return []
        ranked = [eval_by_id[mid] for mid in common_ids]
        ranked.sort(key=lambda x: (-x["score"], x["peak_ram_mb"]))
        return ranked

    unified_tts = _common_smooth("tts")
    unified_stt = _common_smooth("stt")

    return {
        "use_case": use_case,
        "workload_mode": workload_mode,
        "patterns": {
            "pattern_a_local_hub": {
                "name": "Pattern A — Local-Hub + Thin-Client Hybrid (Highest Quality Everywhere)",
                "hub_hosts": ["mac-m5-max (mlx-audio)", "laptop-rtx5090-mobile (vLLM-Omni / SGLang-Omni)"],
                "hub_hosts_detail": {
                    "mac-m5-max": {
                        "memory_gb": mac_memory_gb,
                        "tts": mac_entry.get("tts"),
                        "stt": mac_entry.get("stt"),
                    },
                    "laptop-rtx5090-mobile": {
                        "memory_gb": 24,
                        "tts": gpu_entry.get("tts"),
                        "stt": gpu_entry.get("stt"),
                    },
                },
                "endpoints": ["/v1/audio/speech", "/v1/audio/transcriptions", "/v1/realtime"],
                "hub_tts": hub_tts,
                "hub_stt": hub_stt,
                "mobile_offline_fallback_tts": edge_fallback_tts,
                "mobile_offline_fallback_stt": edge_fallback_stt,
                "summary": (
                    "Serves frontier TTS & STT over LAN/Tailscale to iPhone 12, S25 Ultra, and iPad Pro M5 "
                    "with zero mobile battery drain, falling back to Jetsam-safe on-device models when offline."
                ),
            },
            "pattern_b_tiered_on_device": {
                "name": "Pattern B — Tiered Fully On-Device Stack (100% Offline, Best UX per Device)",
                "devices": per_device_on_device,
                "summary": "Abstracts TTSEngine/STTEngine behind one interface and deploys tier-matched models per device.",
            },
            "pattern_c_unified_minimal": {
                "name": "Pattern C — Unified Minimal Cross-Platform Stack (Lowest Maintenance)",
                "shared_runtime": "sherpa-onnx INT8",
                "tts_candidates": unified_tts[:3],
                "stt_candidates": unified_stt[:3],
                "summary": (
                    "Single model family running smoothly on every device including 4 GB iPhone 12; "
                    "single license audit and lowest maintenance, leaving frontier GPU/M5 Max headroom unused."
                ),
            },
        },
    }
