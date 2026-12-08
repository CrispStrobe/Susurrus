"""Configuration and constants"""

import os
import platform

APP_NAME = "Susurrus"
APP_VERSION = "2.11.0"
APP_ORG = "CrispStrobe"

# ---------------------------------------------------------------------------
# Transcription backend → model map
# Each entry: (model_id_or_path, canonical_display_name)
# For CrispASR sub-backends, "auto" triggers auto-download from the registry.
# ---------------------------------------------------------------------------
BACKEND_MODEL_MAP = {
    # --- Whisper-family backends ---
    "mlx-whisper": [
        ("mlx-community/whisper-large-v3-turbo", "openai/whisper-large-v3-turbo"),
        ("mlx-community/whisper-large-v3-turbo-q4", "openai/whisper-large-v3-turbo"),
        ("mlx-community/whisper-tiny-mlx-4bit", "openai/whisper-tiny"),
        ("mlx-community/whisper-base-mlx-4bit", "openai/whisper-base"),
        ("mlx-community/whisper-small-mlx-q4", "openai/whisper-small"),
        ("mlx-community/whisper-medium-mlx-4bit", "openai/whisper-medium"),
        ("mlx-community/whisper-large-v3-mlx-4bit", "openai/whisper-large-v3"),
        ("mlx-community/whisper-large-v3-mlx", "openai/whisper-large-v3"),
    ],
    "faster-batched": [
        ("cstr/whisper-large-v3-turbo-german-int8_float32", "openai/whisper-large-v3-turbo"),
        ("cstr/whisper-large-v3-turbo-int8_float32", "openai/whisper-large-v3-turbo"),
        ("SYSTRAN/faster-whisper-large-v1", "openai/whisper-large-v2"),
        ("GalaktischeGurke/primeline-whisper-large-v3-german-ct2", "openai/whisper-large-v3"),
    ],
    "faster-sequenced": [
        ("cstr/whisper-large-v3-turbo-german-int8_float32", "openai/whisper-large-v3-turbo"),
        ("cstr/whisper-large-v3-turbo-int8_float32", "openai/whisper-large-v3-turbo"),
        ("SYSTRAN/faster-whisper-large-v1", "openai/whisper-large-v2"),
        ("GalaktischeGurke/primeline-whisper-large-v3-german-ct2", "openai/whisper-large-v3"),
    ],
    "transformers": [
        ("openai/whisper-large-v3", "openai/whisper-large-v3"),
        ("openai/whisper-large-v2", "openai/whisper-large-v2"),
        ("openai/whisper-medium", "openai/whisper-medium"),
        ("openai/whisper-small", "openai/whisper-small"),
    ],
    "OpenAI Whisper": [
        ("large-v2", "openai/whisper-large-v2"),
        ("medium", "openai/whisper-medium"),
        ("small", "openai/whisper-small"),
        ("base", "openai/whisper-base"),
        ("tiny", "openai/whisper-tiny"),
    ],
    "whisper.cpp": [
        ("large-v3-turbo-q5_0", "openai/whisper-large-v3"),
        ("large-v3-turbo", "openai/whisper-large-v3"),
        ("small", "openai/whisper-small"),
        ("large-v3-q5_0", "openai/whisper-large-v3"),
        ("medium-q5_0", "openai/whisper-medium"),
        ("small-q5_1", "openai/whisper-small"),
        ("base", "openai/whisper-base"),
        ("tiny", "openai/whisper-tiny"),
        ("tiny-q5_1", "openai/whisper-tiny"),
        ("tiny.en", "openai/whisper-tiny.en"),
    ],
    "ctranslate2": [
        ("cstr/whisper-large-v3-turbo-german-int8_float32", "openai/whisper-large-v3-turbo"),
        ("cstr/whisper-large-v3-turbo-int8_float32", "openai/whisper-large-v3"),
        ("SYSTRAN/faster-whisper-large-v1", "openai/whisper-large-v2"),
        ("GalaktischeGurke/primeline-whisper-large-v3-german-ct2", "openai/whisper-large-v3"),
    ],
    "whisper-jax": [
        ("openai/whisper-tiny", "openai/whisper-tiny"),
        ("openai/whisper-medium", "openai/whisper-medium"),
        ("tiny.en", "openai/whisper-tiny.en"),
        ("base.en", "openai/whisper-base.en"),
        ("small.en", "openai/whisper-small.en"),
        ("medium.en", "openai/whisper-medium.en"),
        ("large-v2", "openai/whisper-large-v2"),
    ],
    "insanely-fast-whisper": [
        ("openai/whisper-large-v3", "openai/whisper-large-v3"),
        ("openai/whisper-medium", "openai/whisper-medium"),
        ("openai/whisper-small", "openai/whisper-small"),
        ("openai/whisper-base", "openai/whisper-base"),
        ("openai/whisper-tiny", "openai/whisper-tiny"),
    ],
    # --- Voxtral ---
    "voxtral-local": [
        ("mistralai/Voxtral-Mini-3B-2507", "mistralai/Voxtral-Mini-3B-2507"),
    ],
    "voxtral-api": [
        ("voxtral-mini-latest", "voxtral-mini-latest"),
    ],
    # --- CrispASR: unified GGML/GGUF multi-backend engine ---
    # "auto" triggers auto-download; "auto:q8_0" specifies preferred quant
    "crispasr": [
        ("auto", "Auto-detect (default whisper model)"),
    ],
    # CrispASR FFI (in-process via Python bindings — faster, no subprocess)
    "crispasr-ffi": [
        ("auto", "Auto-detect (FFI — requires libcrispasr)"),
    ],
    # CrispASR ASR sub-backends (names match `crispasr --list-backends`)
    "crispasr:whisper": [
        ("auto", "Whisper (auto-download)"),
        ("auto:q5_0", "Whisper Q5_0"),
    ],
    "crispasr:parakeet": [
        ("auto", "NVIDIA Parakeet TDT 0.6B"),
        ("auto:q8_0", "Parakeet Q8_0"),
    ],
    "crispasr:canary": [
        ("auto", "NVIDIA Canary 1B v2"),
        ("auto:q8_0", "Canary Q8_0"),
    ],
    "crispasr:cohere": [
        ("auto", "Cohere ASR"),
        ("auto:q4_0", "Cohere Q4_0"),
    ],
    "crispasr:qwen3": [
        ("auto", "Qwen3 ASR 0.6B"),
        ("auto:q4_0", "Qwen3 Q4_0"),
    ],
    "crispasr:qwen3-1.7b": [
        ("auto", "Qwen3 ASR 1.7B"),
    ],
    "crispasr:mega-asr": [
        ("auto", "Mega-ASR 1.7B (robust)"),
    ],
    "crispasr:voxtral": [
        ("auto", "Voxtral Mini 3B GGUF"),
        ("auto:q4_0", "Voxtral Q4_0"),
    ],
    "crispasr:voxtral4b": [
        ("auto", "Voxtral 4B (realtime)"),
        ("auto:q4_0", "Voxtral4B Q4_0"),
    ],
    "crispasr:granite": [
        ("auto", "IBM Granite Speech 4.0 1B"),
        ("auto:q4_0", "Granite Q4_0"),
    ],
    "crispasr:granite-4.1": [
        ("auto", "IBM Granite Speech 4.1 2B"),
    ],
    "crispasr:granite-4.1-plus": [
        ("auto", "IBM Granite Speech 4.1 Plus"),
    ],
    "crispasr:granite-4.1-nar": [
        ("auto", "IBM Granite Speech 4.1 NAR"),
    ],
    "crispasr:moonshine": [
        ("auto", "Moonshine Tiny"),
        ("auto:q8_0", "Moonshine Q8_0"),
    ],
    "crispasr:moonshine-streaming": [
        ("auto", "Moonshine Streaming Tiny"),
    ],
    "crispasr:kyutai-stt": [
        ("auto", "Kyutai STT 1B"),
        ("auto:q8_0", "Kyutai Q8_0"),
    ],
    "crispasr:fastconformer-ctc": [
        ("auto", "FastConformer CTC"),
        ("auto:q8_0", "FastConformer Q8_0"),
    ],
    "crispasr:wav2vec2": [
        ("auto", "Wav2Vec2 XLSR (English)"),
        ("auto:q8_0", "Wav2Vec2 Q8_0"),
    ],
    "crispasr:hubert": [
        ("auto", "HuBERT Large (LS960)"),
    ],
    "crispasr:data2vec": [
        ("auto", "data2vec Audio (960h)"),
    ],
    "crispasr:vibevoice": [
        ("auto", "VibeVoice ASR"),
        ("auto:q4_0", "VibeVoice Q4_0"),
    ],
    "crispasr:firered-asr": [
        ("auto", "FireRed ASR2 AED"),
        ("auto:q8_0", "FireRed Q8_0"),
    ],
    "crispasr:funasr": [
        ("auto", "FunASR Nano"),
        ("auto:q8_0", "FunASR Q8_0"),
    ],
    "crispasr:fun-asr-mlt-nano": [
        ("auto", "Fun-ASR MLT Nano"),
    ],
    "crispasr:paraformer": [
        ("auto", "Paraformer (zh)"),
    ],
    "crispasr:sensevoice": [
        ("auto", "SenseVoice Small"),
    ],
    "crispasr:glm-asr": [
        ("auto", "GLM ASR Nano"),
        ("auto:q4_0", "GLM Q4_0"),
    ],
    "crispasr:omniasr": [
        ("auto", "OmniASR CTC 1B"),
        ("auto:q8_0", "OmniASR Q8_0"),
    ],
    "crispasr:omniasr-300m": [
        ("auto", "OmniASR CTC 300M"),
    ],
    "crispasr:omniasr-llm": [
        ("auto", "OmniASR LLM"),
    ],
    "crispasr:omniasr-llm-1b": [
        ("auto", "OmniASR LLM 1B"),
    ],
    "crispasr:mimo-asr": [
        ("auto", "MiMo ASR"),
    ],
    "crispasr:moss-audio": [
        ("auto", "MOSS-Audio 4B Instruct"),
    ],
    "crispasr:gemma4-e2b": [
        ("auto", "Gemma4 E2B (ASR+MT)"),
        ("auto:q4_0", "Gemma4 Q4_0"),
    ],
    "crispasr:nemotron": [
        ("auto", "NVIDIA Nemotron 3.5 ASR 0.6B"),
        ("auto:q8_0", "Nemotron Q8_0"),
    ],
    "crispasr:mini-omni2": [
        ("auto", "Mini-Omni2 (ASR+TTS+S2S)"),
    ],
    "crispasr:ark-asr": [
        ("auto", "ARK-ASR-3B (19 languages)"),
        ("auto:q4_0", "ARK-ASR Q4_0"),
    ],
    "crispasr:higgs-stt": [
        ("auto", "Higgs Audio v3 STT"),
    ],
    "crispasr:moss-transcribe": [
        ("auto", "MOSS-Transcribe-preview-2B"),
    ],
    "crispasr:gemma4-e4b": [
        ("auto", "Gemma4 E4B (ASR+MT, large)"),
        ("auto:q4_0", "Gemma4-E4B Q4_0"),
    ],
    "crispasr:parakeet-ctc-ja": [
        ("auto", "Parakeet CTC 1.1B (Japanese)"),
    ],
    "crispasr:reazonspeech": [
        ("auto", "ReazonSpeech NeMo v2 (Japanese)"),
    ],
    "crispasr:canary-ctc": [
        ("auto", "Canary CTC (alignment-only)"),
    ],
    "crispasr:qwen3-ja-anime": [
        ("auto", "Qwen3 ASR 1.7B JA Anime"),
    ],
    "crispasr:canary-qwen": [
        ("auto", "Canary-Qwen 2.5B (FastConformer + Qwen3 SALM)"),
    ],
    "crispasr:cohere-ar": [
        ("auto", "Cohere Transcribe Arabic"),
    ],
    "crispasr:kyutai-stt-2.6b": [
        ("auto", "Kyutai STT 2.6B (English)"),
    ],
    "crispasr:moss-diarize": [
        ("auto", "MOSS-Transcribe-Diarize 0.9B"),
    ],
    # CrispASR Translation backends (text-to-text)
    "crispasr:m2m100": [
        ("auto", "M2M100 418M Translation"),
        ("auto:q4_0", "M2M100 Q4_0"),
    ],
    "crispasr:m2m100-wmt21": [
        ("auto", "WMT21 Dense 24-wide (en↔x)"),
    ],
    "crispasr:madlad": [
        ("auto", "MadLad 400 (419 languages)"),
        ("auto:q4_0", "MadLad Q4_0"),
    ],
    "crispasr:m2m100-f16": [
        ("auto", "M2M100 418M F16 (exact HF parity)"),
    ],
}

# ---------------------------------------------------------------------------
# TTS backend configuration
# ---------------------------------------------------------------------------
TTS_BACKEND_MAP = {
    # CrispASR-based TTS backends
    "crispasr:kokoro": {
        "models": [("auto", "Kokoro TTS"), ("auto:q8_0", "Kokoro Q8_0")],
        "voices": ["af_heart", "af_sky", "am_adam", "bf_emma", "bm_george"],
        "default_voice": "af_heart",
    },
    "crispasr:orpheus": {
        "models": [("auto", "Orpheus TTS"), ("auto:q4_0", "Orpheus Q4_0")],
        "voices": ["Anton", "Sophie", "Tara", "Leo", "Leah"],
        "default_voice": "Tara",
    },
    "crispasr:qwen3-tts": {
        "models": [("auto", "Qwen3 TTS"), ("auto:q4_0", "Qwen3 TTS Q4_0")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:qwen3-tts-customvoice": {
        "models": [("auto", "Qwen3 TTS CustomVoice")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:qwen3-tts-1.7b-base": {
        "models": [("auto", "Qwen3 TTS 1.7B Base")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:qwen3-tts-1.7b-customvoice": {
        "models": [("auto", "Qwen3 TTS 1.7B CustomVoice")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:qwen3-tts-1.7b-voicedesign": {
        "models": [("auto", "Qwen3 TTS 1.7B VoiceDesign")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:miotts": {
        "models": [("auto", "MioTTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:chatterbox": {
        "models": [("auto", "Chatterbox TTS"), ("auto:q8_0", "Chatterbox Q8_0")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:chatterbox-turbo": {
        "models": [("auto", "Chatterbox Turbo TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:kartoffelbox-turbo": {
        "models": [("auto", "Kartoffelbox Turbo TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:lahgtna-chatterbox": {
        "models": [("auto", "Lahgtna Chatterbox TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:vibevoice": {
        "models": [("auto", "VibeVoice TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:indextts": {
        "models": [("auto", "IndexTTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:voxcpm2-tts": {
        "models": [("auto", "VoxCPM2 TTS 48kHz")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:melotts": {
        "models": [("auto", "MeloTTS (VITS2)")],
        "voices": ["EN-US", "EN-BR", "EN-AU", "EN-Default"],
        "default_voice": "EN-US",
    },
    "crispasr:piper": {
        "models": [("auto", "Piper (VITS)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:bark": {
        "models": [("auto", "Bark (multilingual)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:bark-tts": {
        "models": [("auto", "Bark TTS (multilingual)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:dia": {
        "models": [("auto", "Dia (dialogue)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:dia-tts": {
        "models": [("auto", "Dia TTS (dialogue)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:zonos": {
        "models": [("auto", "Zonos v0.1 (cloning)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:zonos-tts": {
        "models": [("auto", "Zonos TTS (cloning)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:csm": {
        "models": [("auto", "Sesame CSM-1B")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:csm-tts": {
        "models": [("auto", "CSM TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:sesame": {
        "models": [("auto", "Sesame CSM")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:cosyvoice3-tts": {
        "models": [("auto", "CosyVoice3 0.5B")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:f5-tts": {
        "models": [("auto", "F5-TTS")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:fastpitch": {
        "models": [("auto", "FastPitch (en)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:parler-tts": {
        "models": [("auto", "Parler-TTS Mini")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:outetts": {
        "models": [("auto", "OuteTTS 0.3 1B")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:pocket-tts": {
        "models": [("auto", "Pocket-TTS (Kyutai)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:speecht5": {
        "models": [("auto", "SpeechT5")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:kugelaudio": {
        "models": [("auto", "KugelAudio 0 (open)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:lex-au-orpheus-de": {
        "models": [("auto", "Lex AU Orpheus German")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:kartoffel-orpheus-de-natural": {
        "models": [("auto", "Kartoffel Orpheus German Natural")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:kartoffel-orpheus-de-synthetic": {
        "models": [("auto", "Kartoffel Orpheus German Synthetic")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:lfm2-audio": {
        "models": [("auto", "LFM2-Audio 1.5B (ASR+TTS+S2S)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:mini-omni2": {
        "models": [("auto", "Mini-Omni2 (ASR+TTS+S2S)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:vibevoice-1.5b": {
        "models": [("auto", "VibeVoice 1.5B TTS (cloning)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:tada": {
        "models": [("auto", "TADA 1B (flow matching)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:tada-1b": {
        "models": [("auto", "TADA 1B (flow matching)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:tada-tts-1b": {
        "models": [("auto", "TADA TTS 1B")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:tada-3b-ml": {
        "models": [("auto", "TADA 3B Multilingual")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:dots-tts": {
        "models": [("auto", "DOTS-TTS 2B (48 kHz)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:bananamind-tts": {
        "models": [("auto", "BananaMind TTS V2.1")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:voxtral-tts": {
        "models": [("auto", "Voxtral TTS 4B")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:omnivoice": {
        "models": [("auto", "OmniVoice (k2-fsa)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:omnivoice-singing": {
        "models": [("auto", "OmniVoice Singing")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:irodori-tts": {
        "models": [("auto", "Irodori TTS (zero-shot cloning)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:irodori-tts-voicedesign": {
        "models": [("auto", "Irodori TTS VoiceDesign")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:moss-tts": {
        "models": [("auto", "MOSS TTS v1.5")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:moss-tts-local": {
        "models": [("auto", "MOSS TTS Local 4B (F16)")],
        "voices": [],
        "default_voice": None,
    },
    "crispasr:bananamind-tts-de": {
        "models": [("auto", "BananaMind TTS German")],
        "voices": [],
        "default_voice": None,
    },
    # Python-native TTS backends (from CrispTTS)
    "edge-tts": {
        "models": [("edge-tts", "Microsoft Edge TTS (cloud)")],
        "voices": [
            "de-DE-KatjaNeural",
            "de-DE-ConradNeural",
            "de-DE-AmalaNeural",
            "de-DE-BerndNeural",
            "de-DE-ChristophNeural",
            "de-DE-ElkeNeural",
            "de-DE-GiselaNeural",
            "de-DE-KasperNeural",
            "en-US-JennyNeural",
            "en-US-GuyNeural",
            "en-GB-SoniaNeural",
            "en-GB-RyanNeural",
            "fr-FR-DeniseNeural",
            "fr-FR-HenriNeural",
            "es-ES-ElviraNeural",
            "es-ES-AlvaroNeural",
        ],
        "default_voice": "de-DE-KatjaNeural",
    },
    "piper": {
        "models": [("piper", "Piper ONNX TTS (local)")],
        "voices": [
            "de_DE-thorsten-medium",
            "de_DE-thorsten-high",
            "de_DE-thorsten-low",
            "de_DE-eva_k-x_low",
            "de_DE-karlsson-low",
            "de_DE-kerstin-low",
            "de_DE-pavoque-low",
            "de_DE-ramona-low",
            "en_US-lessac-medium",
            "en_US-amy-medium",
            "en_GB-alba-medium",
        ],
        "default_voice": "de_DE-thorsten-medium",
    },
    "kokoro-onnx": {
        "models": [("kokoro-onnx", "Kokoro ONNX TTS (local)")],
        "voices": [
            "af_heart",
            "af_sky",
            "af_bella",
            "af_nicole",
            "af_sarah",
            "am_adam",
            "am_michael",
            "bf_emma",
            "bf_isabella",
            "bm_george",
            "bm_lewis",
        ],
        "default_voice": "af_heart",
    },
    "chatterbox": {
        "models": [("chatterbox", "Chatterbox TTS (local)")],
        "voices": [],
        "default_voice": None,
    },
    "speecht5": {
        "models": [
            ("microsoft/speecht5_tts", "SpeechT5 TTS"),
        ],
        "voices": [],
        "default_voice": None,
    },
}

# All CrispASR ASR sub-backend names for listing (must match the binary's
# `--list-backends` names; the runtime probe in crispasr_utils refines this to
# what the installed binary actually supports). Synced with CrispASR 0.8.57.
CRISPASR_SUB_BACKENDS = [
    "whisper",
    "parakeet",
    "canary",
    "canary-ctc",
    "cohere",
    "qwen3",
    "qwen3-1.7b",
    "qwen3-ja-anime",
    "mega-asr",
    "voxtral",
    "voxtral4b",
    "granite",
    "granite-4.1",
    "granite-4.1-plus",
    "granite-4.1-nar",
    "moonshine",
    "moonshine-streaming",
    "kyutai-stt",
    "fastconformer-ctc",
    "wav2vec2",
    "hubert",
    "data2vec",
    "vibevoice",
    "firered-asr",
    "funasr",
    "fun-asr-mlt-nano",
    "paraformer",
    "sensevoice",
    "glm-asr",
    "omniasr",
    "omniasr-300m",
    "omniasr-llm",
    "omniasr-llm-1b",
    "mimo-asr",
    "moss-audio",
    "moss-transcribe",
    "gemma4-e2b",
    "gemma4-e4b",
    "nemotron",
    "mini-omni2",
    "ark-asr",
    "higgs-stt",
    "parakeet-ctc-ja",
    "reazonspeech",
    "canary-qwen",
    "cohere-ar",
    "kyutai-stt-2.6b",
    "moss-diarize",
    "cohere_v2",
    "dolphin",
    "gigaam",
    "hojo-asr",
    "index-echo",
    "hikari",
    "jais-asr",
    "moonshine-onnx",
    "moonshine-streaming-small-de-onnx",
    "moonshine-streaming-tiny-de-onnx",
    "moonshine-tiny-de-dattazigzag",
    "moonshine-tiny-de-phreak87-onnx",
    "phonon2",
    "quds-fa",
    "raon-speech",
    "vibevoice-streaming",
    "xasr",
]

# Companion models required by certain TTS backends (auto-download)
# Maps backend → list of (companion_role, registry_name)
CRISPASR_COMPANION_MODELS = {
    "qwen3-tts": [("codec", "qwen3-tts-tokenizer-12hz")],
    "orpheus": [("codec", "orpheus-snac-codec")],
    "mimo-asr": [("codec", "mimo-tokenizer")],
    "vibevoice": [("voice", "vibevoice-default-voice")],
    "mini-omni2": [("codec", "snac-24khz")],
    "chatterbox": [("codec", "chatterbox-s3gen")],
    "dots-tts": [("speaker", "dots-tts-soar-spk")],
    "tada": [("encoder", "tada-encoder"), ("aligner", "tada-aligner")],
}

CRISPASR_TTS_BACKENDS = [
    "kokoro",
    "orpheus",
    "qwen3-tts",
    "qwen3-tts-customvoice",
    "qwen3-tts-1.7b-base",
    "qwen3-tts-1.7b-customvoice",
    "qwen3-tts-1.7b-voicedesign",
    "miotts",
    "chatterbox",
    "chatterbox-turbo",
    "kartoffelbox-turbo",
    "lahgtna-chatterbox",
    "vibevoice",
    "vibevoice-1.5b",
    "indextts",
    "voxcpm2-tts",
    "melotts",
    "piper",
    "bark",
    "bark-tts",
    "dia",
    "dia-tts",
    "zonos",
    "zonos-tts",
    "csm",
    "csm-tts",
    "sesame",
    "cosyvoice3-tts",
    "f5-tts",
    "fastpitch",
    "parler-tts",
    "outetts",
    "pocket-tts",
    "speecht5",
    "kugelaudio",
    "lex-au-orpheus-de",
    "kartoffel-orpheus-de-natural",
    "kartoffel-orpheus-de-synthetic",
    "lfm2-audio",
    "mini-omni2",
    "tada",
    "tada-1b",
    "tada-tts-1b",
    "tada-3b-ml",
    "dots-tts",
    "bananamind-tts",
    "voxtral-tts",
    "omnivoice",
    "omnivoice-singing",
    "irodori-tts",
    "irodori-tts-voicedesign",
    "moss-tts",
    "moss-tts-local",
    "bananamind-tts-de",
    "arktts",
    "audio8-tts",
    "bt2-tts",
    "chatterbox-finnish-nano",
    "chatterbox-nano",
    "confucius4-tts",
    "cosyvoice3-tts-rl",
    "fireredtts3",
    "pocket-tts-de",
    "pocket-tts-es",
    "pocket-tts-fr",
    "pocket-tts-it",
    "pocket-tts-pt",
    "raon",
    "supertonic",
    "supertonic-tts",
    "vibevoice-bitnet",
    "zonos3",
    "zonos3-mini",
]

CRISPASR_TRANSLATION_BACKENDS = [
    "m2m100",
    "m2m100-f16",
    "m2m100-wmt21",
    "marian",
    "madlad",
    "gemma4-e2b",
]

# Device fallbacks for backends
DEVICE_FALLBACKS = {
    "faster-batched": [("mps", "cpu")],
    "faster-sequenced": [("mps", "cpu")],
    "faster-whisper": [("mps", "cpu")],
    "openai-whisper": [("mps", "cpu")],
    "whisper-jax": [("mps", "cpu")],
    "ctranslate2": [("mps", "cpu"), ("cuda", "cpu")],
    "voxtral-local": [],
    "voxtral-api": [],
    "crispasr": [],
    "crispasr-ffi": [],
}

# Cohere Transcribe 2 checkpoints use explicit Hugging Face files in 0.8.57.
COHERE_V2_MODELS = {
    f"cohere-transcribe-2{size}-{quant}.gguf": repo
    for size, repo, quants in (
        (
            "-nano",
            "cstr/cohere-transcribe-2.0-nano-GGUF",
            ("q4_k", "q5_0", "q5_k", "q6_k", "q8_0", "f16"),
        ),
        (
            "",
            "cstr/cohere-transcribe-2.0-GGUF",
            ("q4_k", "q4_k-down-q5_k", "q5_0", "q5_k", "q6_k", "q8_0", "f16"),
        ),
    )
    for quant in quants
}
CANARY_FLASH_MODELS = {
    f"canary-180m-flash-{quant}.gguf": "handy-computer/canary-180m-flash-gguf"
    for quant in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
}
CRISPASR_HOSTED_MODELS = {**COHERE_V2_MODELS, **CANARY_FLASH_MODELS}
for _prefix in ("crispasr", "crispasr-ffi"):
    BACKEND_MODEL_MAP[f"{_prefix}:cohere_v2"] = [
        (filename, filename) for filename in COHERE_V2_MODELS
    ]
    BACKEND_MODEL_MAP.setdefault(f"{_prefix}:canary", []).extend(
        (filename, filename) for filename in CANARY_FLASH_MODELS
    )

# Native registry variants use the engine's downloader and license gate.
CRISPASR_REGISTRY_MODELS = {
    "gigaam": ("gigaam-v4", "gigaam-multilingual-v2"),
    "parakeet": (
        "parakeet-ultra",
        "parakeet-redux",
        "haas",
        "fluid-speech-pro",
        "fluid-speech-pro-clean",
    ),
    "granite": ("granite-speech-5.0-2b-q4_k.gguf", "granite-speech-5.0-2b-f16.gguf"),
    "qwen3": ("rumble-2-flash",),
}
for _family, _variants in CRISPASR_REGISTRY_MODELS.items():
    BACKEND_MODEL_MAP.setdefault(f"crispasr:{_family}", [("auto", "Auto (default)")]).extend(
        (_model, _model) for _model in _variants
    )

for _backend in CRISPASR_SUB_BACKENDS + CRISPASR_TRANSLATION_BACKENDS:
    BACKEND_MODEL_MAP.setdefault(f"crispasr:{_backend}", [("auto", "Auto (default)")])
for _backend in CRISPASR_TTS_BACKENDS:
    TTS_BACKEND_MAP.setdefault(
        f"crispasr:{_backend}",
        {
            "models": [("auto", "Auto (default)")],
            "voices": [],
            "default_voice": None,
        },
    )

# Available diarization models (PyAnnote-based, for Susurrus's own diarization)
DIARIZATION_MODELS = ["Default", "Legacy", "English", "Chinese", "German", "Spanish", "Japanese"]

# CrispASR diarization methods (via the binary)
CRISPASR_DIARIZE_METHODS = [
    "energy",
    "xcorr",
    "vad-turns",
    "pyannote",
    "sherpa",
    "ecapa",
]

# CrispASR LID methods
CRISPASR_LID_BACKENDS = ["whisper", "silero", "firered", "ecapa", "off"]

# Supported languages for various features
SUPPORTED_LANGUAGES = {
    "voxtral": ["en", "fr", "es", "de", "it", "pt", "pl", "nl"],
    "crispasr": [
        "auto",
        "en",
        "zh",
        "de",
        "es",
        "ru",
        "ko",
        "fr",
        "ja",
        "pt",
        "tr",
        "pl",
        "ca",
        "nl",
        "ar",
        "sv",
        "it",
        "id",
        "hi",
        "fi",
        "vi",
        "he",
        "uk",
        "el",
        "ms",
        "cs",
        "ro",
        "da",
        "hu",
        "ta",
        "no",
        "th",
        "ur",
        "hr",
        "bg",
        "lt",
        "la",
        "mi",
        "ml",
        "cy",
        "sk",
        "te",
        "fa",
        "lv",
        "bn",
        "sr",
        "az",
        "sl",
        "kn",
        "et",
        "mk",
        "br",
        "eu",
        "is",
        "hy",
        "ne",
        "mn",
        "bs",
        "kk",
        "sq",
        "sw",
        "gl",
        "mr",
        "pa",
        "si",
        "km",
        "sn",
        "yo",
        "so",
        "af",
        "oc",
        "ka",
        "be",
        "tg",
        "sd",
        "gu",
        "am",
        "yi",
        "lo",
        "uz",
        "fo",
        "ht",
        "ps",
        "tk",
        "nn",
        "mt",
        "sa",
        "lb",
        "my",
        "bo",
        "tl",
        "mg",
        "as",
        "tt",
        "haw",
        "ln",
        "ha",
        "ba",
        "jw",
        "su",
        "yue",
    ],
}


def get_settings():
    """Get QSettings instance (only available when PyQt6 is installed)."""
    from PyQt6.QtCore import QSettings

    return QSettings(APP_ORG, APP_NAME)


def get_default_backend():
    """Get default backend based on platform"""
    system = platform.system().lower()

    if system == "darwin":
        try:
            return "mlx-whisper"
        except ImportError:
            return "faster-batched"
    elif system == "windows":
        from utils.device_detection import check_cuda

        if check_cuda():
            return "faster-batched"
        else:
            return "whisper.cpp"
    else:  # Linux
        from utils.device_detection import check_cuda

        if check_cuda():
            return "faster-batched"
        else:
            return "crispasr"


def get_default_model_for_backend(backend):
    """Get default model for a backend"""
    defaults = {
        "mlx-whisper": "mlx-community/whisper-tiny-mlx-4bit",
        "faster-batched": "cstr/whisper-large-v3-turbo-int8_float32",
        "faster-sequenced": "cstr/whisper-large-v3-turbo-int8_float32",
        "whisper.cpp": "tiny",
        "transformers": "openai/whisper-tiny",
        "OpenAI Whisper": "tiny",
        "ctranslate2": "cstr/whisper-large-v3-turbo-int8_float32",
        "whisper-jax": "openai/whisper-tiny",
        "insanely-fast-whisper": "openai/whisper-tiny",
        "voxtral-local": "mistralai/Voxtral-Mini-3B-2507",
        "voxtral-api": "voxtral-mini-latest",
        "crispasr": "auto",
        "crispasr-ffi": "auto",
    }
    if backend.endswith(":cohere_v2"):
        return next(iter(COHERE_V2_MODELS))
    # Handle crispasr/crispasr-ffi sub-backends
    if backend.startswith("crispasr:") or backend.startswith("crispasr-ffi:"):
        return "auto"
    return defaults.get(backend, "auto")


def get_supported_device(backend, device):
    """Get supported device for backend with fallbacks"""
    if backend in DEVICE_FALLBACKS:
        for unsupported, fallback in DEVICE_FALLBACKS[backend]:
            if device.lower() == unsupported.lower():
                import logging

                logging.warning(
                    f"Device '{device}' not supported by '{backend}'. Using '{fallback}'."
                )
                return fallback
    return device


def get_resource_path(filename):
    """Get path to resource file"""
    return os.path.join(os.path.dirname(__file__), "resources", filename)
