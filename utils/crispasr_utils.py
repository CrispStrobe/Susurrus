"""Shared utilities for locating, downloading, and probing the CrispASR binary."""

import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile

_CRISPASR_RELEASE = "v0.8.57"
_GITHUB_RELEASE_URL = (
    f"https://github.com/CrispStrobe/CrispASR/releases/download/{_CRISPASR_RELEASE}"
)
_RELEASE_SHA256 = {
    "crispasr-linux-arm64.tar.gz": "d4fd9a8e3dc8e3e7901ae8c456fe04681b4c2185f70285692902b7e22c31cb22",
    "crispasr-linux-x86_64.tar.gz": "fbe7f34ce647eb0c76e020bc2295c37d17ae8f166a3a9f009c16877aaec838d4",
    "crispasr-macos-arm64.tar.gz": "b66466005a270ed7b1a2cb43c98e8815d6de74fbe0e9f4b735dc7a102494e02a",
    "crispasr-macos-x86_64.tar.gz": "28702f6b1f13306506a534049d7ee792fabd0ee6bef3f0e90860af4d9dd28759",
    "crispasr-windows-x86_64-cpu.zip": "08beddf6eb2fed9e4c099211945e0ddb591c16b8825edee46b664a2b2d04807e",
}
_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "susurrus", "crispasr")

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Binary discovery & download
# --------------------------------------------------------------------------


def _release_asset():
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "linux":
        if machine in ("aarch64", "arm64"):
            return "crispasr-linux-arm64.tar.gz"
        if machine in ("x86_64", "amd64"):
            return "crispasr-linux-x86_64.tar.gz"
    elif system == "darwin":
        if machine in ("arm64", "aarch64"):
            return "crispasr-macos-arm64.tar.gz"
        if machine == "x86_64":
            return "crispasr-macos-x86_64.tar.gz"
    elif system == "windows" and machine in ("amd64", "x86_64"):
        return "crispasr-windows-x86_64-cpu.zip"
    return None


def _cached_executable(directory):
    exe_name = "crispasr.exe" if os.name == "nt" else "crispasr"
    for root, _, files in os.walk(directory):
        if exe_name in files:
            candidate = os.path.join(root, exe_name)
            if os.access(candidate, os.X_OK):
                return candidate
    return None


def download_crispasr():
    """Install the supported CrispASR release in a platform-specific cache."""
    import tarfile
    import urllib.request
    import zipfile

    asset = _release_asset()
    if not asset:
        logger.warning(
            "No pre-built CrispASR binary for %s/%s", platform.system(), platform.machine()
        )
        return None

    cache = os.path.join(_CACHE_DIR, _CRISPASR_RELEASE, asset)
    if cached := _cached_executable(cache):
        return cached

    os.makedirs(os.path.dirname(cache), exist_ok=True)
    url = f"{_GITHUB_RELEASE_URL}/{asset}"
    logger.info("Downloading CrispASR from %s", url)
    try:
        with tempfile.TemporaryDirectory(dir=os.path.dirname(cache)) as temporary:
            archive = os.path.join(temporary, asset)
            urllib.request.urlretrieve(url, archive)
            if not verify_sha256(archive, _RELEASE_SHA256[asset]):
                raise ValueError(f"CrispASR release checksum mismatch for {asset}")
            unpacked = os.path.join(temporary, "unpacked")
            if asset.endswith(".tar.gz"):
                with tarfile.open(archive, "r:gz") as source:
                    if hasattr(tarfile, "data_filter"):
                        source.extractall(unpacked, filter="data")
                    else:
                        source.extractall(unpacked)  # nosec B202: pinned archive verified above.
            else:
                with zipfile.ZipFile(archive) as source:
                    source.extractall(unpacked)  # noqa: S202
            if not _cached_executable(unpacked):
                raise ValueError("CrispASR executable missing from release archive")
            try:
                os.rename(unpacked, cache)
            except OSError:
                if not _cached_executable(cache):
                    raise
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        logger.warning("Failed to install CrispASR: %s", exc)
        return None
    return _cached_executable(cache)


def find_crispasr(download=True):
    """Locate the crispasr binary — search PATH, common locations, then auto-download.

    Args:
        download: Fetch a release when nothing local matches. Pass False from
            anything that is *asking a question* rather than doing the work the
            user requested — a provenance lookup that silently starts a
            multi-hundred-megabyte download is the kind of surprise this project
            keeps having to remove.
    """
    env = os.environ.get("CRISPASR_EXECUTABLE")
    if env and os.path.isfile(env):
        return env

    candidates = [
        "crispasr",
        os.path.expanduser("~/.local/bin/crispasr"),
        "/usr/local/bin/crispasr",
    ]

    # Walk up from this file's directory to find sibling whisper.cpp / CrispASR checkouts
    _here = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_here)  # susurrus repo root
    for ancestor in [os.path.dirname(_parent), os.path.dirname(os.path.dirname(_parent))]:
        for name in ("whisper.cpp", "CrispASR"):
            candidates.append(os.path.join(ancestor, name, "build", "bin", "crispasr"))

    for base in [
        os.path.expanduser("~/whisper.cpp"),
        os.path.expanduser("~/CrispASR"),
    ]:
        candidates.append(os.path.join(base, "build", "bin", "crispasr"))

    asset = _release_asset()
    if asset:
        cached = _cached_executable(os.path.join(_CACHE_DIR, _CRISPASR_RELEASE, asset))
        if cached:
            candidates.append(cached)

    for c in candidates:
        if c == "crispasr":
            found = shutil.which(c)
            if found:
                return os.path.normpath(found)
        elif os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.normpath(c)

    if not download:
        return None

    logger.info("CrispASR not found locally, attempting to download the supported release...")
    return download_crispasr()


# --------------------------------------------------------------------------
# Backend probing (like CrisperWeaver's availableBackends() check)
# --------------------------------------------------------------------------

_cached_backends = None
_cached_backend_caps = {}
_cached_version = None


def probe_backends(exe=None):
    """Probe which backends the CrispASR binary was built with.

    Returns a list of backend name strings, or an empty list on failure.
    Results are cached for the lifetime of the process.
    """
    global _cached_backends
    if _cached_backends is not None:
        return _cached_backends

    if exe is None:
        exe = find_crispasr()
    if not exe:
        _cached_backends = []
        return _cached_backends

    try:
        import json

        result = subprocess.run(
            [exe, "--list-backends-json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout.strip())
            if isinstance(data, list):
                # Rich format: [{"name": "whisper", "caps": [...], ...}, ...]
                if data and isinstance(data[0], dict):
                    _cached_backends = [entry["name"] for entry in data if "name" in entry]
                    # Also cache the full capability info
                    _cached_backend_caps = {
                        entry["name"]: entry.get("caps", []) for entry in data if "name" in entry
                    }
                else:
                    _cached_backends = data
            elif isinstance(data, dict) and "backends" in data:
                entries = data["backends"]
                if entries and isinstance(entries[0], dict):
                    _cached_backends = [entry["name"] for entry in entries if "name" in entry]
                    _cached_backend_caps = {
                        entry["name"]: entry.get("caps", []) for entry in entries if "name" in entry
                    }
                else:
                    _cached_backends = entries
            else:
                _cached_backends = []
        else:
            # Fallback: try --list-backends (plain text)
            result = subprocess.run(
                [exe, "--list-backends"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                _cached_backends = [
                    line.strip()
                    for line in result.stdout.splitlines()
                    if line.strip() and not line.startswith("Available")
                ]
            else:
                _cached_backends = []
    except Exception as e:
        logger.warning("Failed to probe CrispASR backends: %s", e)
        _cached_backends = []

    return _cached_backends


def probe_version(exe=None):
    """Get CrispASR version string. Cached."""
    global _cached_version
    if _cached_version is not None:
        return _cached_version

    if exe is None:
        exe = find_crispasr()
    if not exe:
        _cached_version = "unknown"
        return _cached_version

    try:
        result = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            _cached_version = result.stdout.strip().split("\n")[0]
        else:
            _cached_version = "unknown"
    except Exception:
        _cached_version = "unknown"

    return _cached_version


def is_backend_available(backend_name, exe=None):
    """Check if a specific backend is available in the binary."""
    backends = probe_backends(exe)
    return backend_name in backends


def backend_capabilities(backend_name, exe=None):
    """Return the capability list for a backend, or empty list.

    Capabilities are strings like 'timestamps-native', 'word-timestamps',
    'auto-download', 'temperature', 'translate', etc.
    """
    probe_backends(exe)  # Ensure cache is populated
    return list(_cached_backend_caps.get(backend_name, []))


# --------------------------------------------------------------------------
# SHA-256 verification for downloaded files
# --------------------------------------------------------------------------


def verify_sha256(filepath, expected_hash):
    """Verify SHA-256 hash of a file.

    Returns True if the hash matches, False otherwise.
    """
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    actual = sha256.hexdigest()
    if actual != expected_hash:
        logger.warning(
            "SHA-256 mismatch for %s: expected %s, got %s",
            filepath,
            expected_hash,
            actual,
        )
        return False
    return True


def hosted_model_source(model, backend=None):
    """Return the public repo and filename for an app-listed checkpoint."""
    from config import COHERE_V2_MODELS, CRISPASR_HOSTED_MODELS

    if model is not None:
        model = os.fspath(model)
    if model and os.path.isfile(model):
        return None
    if backend == "cohere_v2" and (not model or model == "auto"):
        model = next(iter(COHERE_V2_MODELS))
    elif backend == "cohere_v2" and model.startswith("auto:"):
        model = f"cohere-transcribe-2-nano-{model[5:]}.gguf"
    repo = CRISPASR_HOSTED_MODELS.get(model)
    return (repo, model) if repo else None


def download_model(url, filename, sha256=None, cache_dir=None):
    """Download a model file to the cache directory with optional SHA-256 verification.

    Returns the local path to the downloaded file, or None on failure.
    """
    import urllib.request

    dest_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "susurrus", "models")
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, filename)

    # Already cached and verified
    if os.path.isfile(dest_path):
        if sha256 is None or verify_sha256(dest_path, sha256):
            return dest_path
        logger.warning("Cached file %s failed SHA-256 check, re-downloading", filename)

    logger.info("Downloading %s from %s", filename, url)
    try:
        with tempfile.TemporaryDirectory(dir=dest_dir) as temporary:
            pending = os.path.join(temporary, filename)
            urllib.request.urlretrieve(url, pending)
            if sha256 and not verify_sha256(pending, sha256):
                logger.error("Downloaded %s failed SHA-256 verification", filename)
                return None
            os.replace(pending, dest_path)
    except OSError as exc:
        logger.warning("Failed to download %s: %s", filename, exc)
        return None

    return dest_path


# --------------------------------------------------------------------------
# Companion model resolution (like CrisperWeaver's companions)
# --------------------------------------------------------------------------

# Maps TTS backends to their required companion models
COMPANION_MODELS = {
    "qwen3-tts": {
        "codec": {
            "name": "qwen3-tts-tokenizer-12hz",
            "flag": "--codec-model",
            "kwarg": "tts_codec_model",
        },
    },
    "orpheus": {
        "codec": {
            "name": "orpheus-snac-codec",
            "flag": "--codec-model",
            "kwarg": "tts_codec_model",
        },
    },
    "mimo-asr": {
        "codec": {
            "name": "mimo-tokenizer",
            "flag": "--codec-model",
            "kwarg": "tts_codec_model",
        },
    },
    "mini-omni2": {
        "codec": {
            "name": "snac-24khz",
            "flag": "--codec-model",
            "kwarg": "tts_codec_model",
        },
    },
    "chatterbox": {
        "codec": {
            "name": "chatterbox-s3gen",
            "flag": "--codec-model",
            "kwarg": "tts_codec_model",
        },
    },
    "dots-tts": {
        "speaker": {
            "name": "dots-tts-soar-spk",
            "flag": "--voice",
            "kwarg": "tts_voice",
        },
    },
    "tada": {
        "encoder": {
            "name": "tada-encoder",
            "flag": "--make-ref-encoder",
            "kwarg": "make_ref_encoder",
        },
        "aligner": {
            "name": "tada-aligner",
            "flag": "--make-ref-aligner",
            "kwarg": "make_ref_aligner",
        },
    },
}


def resolve_companions(backend_name):
    """Return companion model metadata for a backend, or empty dict."""
    return COMPANION_MODELS.get(backend_name, {})


# --------------------------------------------------------------------------
# Performance metrics
# --------------------------------------------------------------------------


def compute_metrics(audio_seconds, elapsed_seconds, word_count=0):
    """Compute performance metrics like CrisperWeaver.

    Returns a dict with:
        rtf: Real-Time Factor (audio_s / wall_s — higher = faster)
        wps: Words per second
        audio_s: Audio duration
        wall_s: Wall-clock time
    """
    rtf = audio_seconds / elapsed_seconds if elapsed_seconds > 0 else 0
    wps = word_count / elapsed_seconds if elapsed_seconds > 0 else 0
    return {
        "rtf": round(rtf, 2),
        "wps": round(wps, 1),
        "audio_s": round(audio_seconds, 1),
        "wall_s": round(elapsed_seconds, 1),
    }
