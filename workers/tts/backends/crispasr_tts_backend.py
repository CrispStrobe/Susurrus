# workers/tts/backends/crispasr_tts_backend.py
"""CrispASR-based TTS backend — wraps the crispasr binary with --tts."""

import logging
import os
import subprocess

from .base import TTSBackend


class CrispasrTTSBackend(TTSBackend):
    """TTS via the CrispASR binary.

    Supports kokoro, orpheus, qwen3-tts, qwen3-tts-customvoice,
    chatterbox, chatterbox-turbo, vibevoice, vibevoice-1.5b, miotts,
    indextts, voxcpm2-tts, melotts, piper, bark, dia, zonos, csm,
    mini-omni2, lfm2-audio, and more engines depending on the model loaded.

    Kwargs:
        crispasr_backend: str — force a TTS engine (e.g. "kokoro")
        voice: str — voice file or preset name
        ref_text: str — reference text for voice cloning
        ref_asr: str — ASR backend for auto-transcribing reference audio
        instruct: str — natural-language voice description (qwen3-tts)
        codec_model: str — codec/companion GGUF
        codec_quant: str — preferred quant for registry companion resolution
        tts_steps: int — diffusion/CFM steps
        tts_cfg_scale: float — classifier-free guidance scale
        tts_speed: float — speaking-rate multiplier
        tts_trim_silence: bool — trim leading silence from output
        g2p_dict: str — G2P dictionary ('olaph', 'open-dict', or path)
        auto_download: bool — auto-download model
        i_have_rights: bool — attest voice-cloning consent (required for .wav clone)
        no_spoken_disclaimer: bool — skip the audible AI-disclosure prefix
        watermark_model: str — AudioSeal GGUF for neural watermarking
        tts_play: bool — play audio on local speaker after synthesis
        tts_play_device: int — audio device index for local playback
    """

    def __init__(self, model_id=None, device="cpu", language=None, **kwargs):
        super().__init__(model_id, device, language, **kwargs)
        self.crispasr_backend = kwargs.get("crispasr_backend")
        self.voice = kwargs.get("voice")
        self.ref_text = kwargs.get("ref_text")
        self.ref_asr = kwargs.get("ref_asr")
        self.instruct = kwargs.get("instruct")
        self.codec_model = kwargs.get("codec_model")
        self.codec_quant = kwargs.get("codec_quant") or kwargs.get("tts_codec_quant")
        self.tts_steps = kwargs.get("tts_steps")
        self.tts_cfg_scale = kwargs.get("tts_cfg_scale")
        self.tts_speed = kwargs.get("tts_speed")
        self.tts_trim_silence = kwargs.get("tts_trim_silence", False)
        self.tts_max_input_chars = kwargs.get("tts_max_input_chars")
        self.g2p_dict = kwargs.get("g2p_dict")
        self.voice_dir = kwargs.get("voice_dir")
        self.make_ref = kwargs.get("make_ref", False)
        self.make_ref_output = kwargs.get("make_ref_output")
        self.make_ref_encoder = kwargs.get("make_ref_encoder")
        self.make_ref_aligner = kwargs.get("make_ref_aligner")
        self.auto_download = kwargs.get("auto_download", True)
        self.i_have_rights = kwargs.get("i_have_rights", False)
        self.accept_license = kwargs.get("accept_license")
        self.no_spoken_disclaimer = kwargs.get("no_spoken_disclaimer", False)
        self.watermark_model = kwargs.get("watermark_model")
        self.cache_dir = kwargs.get("cache_dir")
        self.tts_play = kwargs.get("tts_play", False)
        self.tts_play_device = kwargs.get("tts_play_device")
        self.no_watermark = kwargs.get("no_watermark", False)
        self.no_c2pa = kwargs.get("no_c2pa", False)
        self.accept_marking_responsibility = kwargs.get("accept_marking_responsibility", False)
        self.c2pa_cert = kwargs.get("c2pa_cert")
        self.c2pa_key = kwargs.get("c2pa_key")

    def synthesize(self, text, output_path="tts_output.wav", voice=None):
        from utils.crispasr_utils import find_crispasr

        # Gate cloning before the binary is even located. The binary enforces
        # --i-have-rights itself, but that made this the one cloning route
        # whose consent check lived entirely outside Susurrus: a build or
        # version without the check would clone silently. A path-like voice is
        # reference audio; a preset name is not.
        self.require_clone_consent(self.resolve_reference_audio(voice))

        exe = find_crispasr()
        if not exe:
            raise FileNotFoundError(
                "crispasr binary not found. Set CRISPASR_EXECUTABLE or "
                "install from https://github.com/CrispStrobe/CrispASR"
            )

        model = self.model_id or "auto"
        cmd = [exe, "-m", model, "--tts", text, "--tts-output", output_path]
        cmd.extend(["-t", str(min(os.cpu_count() or 4, 8))])

        if self.crispasr_backend:
            cmd.extend(["--backend", self.crispasr_backend])

        if self.language:
            cmd.extend(["-l", self.language])

        voice_to_use = voice or self.voice
        if self.crispasr_backend == "kokoro" and voice_to_use in ("af_heart", "df_victoria"):
            if not os.path.isfile(voice_to_use):
                voice_to_use = None
        if voice_to_use:
            cmd.extend(["--voice", voice_to_use])
        if self.ref_text:
            cmd.extend(["--ref-text", self.ref_text])
        if self.ref_asr:
            cmd.extend(["--ref-asr", self.ref_asr])
        if self.instruct:
            cmd.extend(["--instruct", self.instruct])
        if self.codec_model:
            cmd.extend(["--codec-model", self.codec_model])
        if self.codec_quant:
            cmd.extend(["--codec-quant", self.codec_quant])
        if self.tts_steps is not None:
            cmd.extend(["--tts-steps", str(self.tts_steps)])
        if self.tts_cfg_scale is not None:
            cmd.extend(["--tts-cfg-scale", str(self.tts_cfg_scale)])
        if self.tts_speed is not None:
            cmd.extend(["--tts-speed", str(self.tts_speed)])
        if self.tts_trim_silence:
            cmd.append("--tts-trim-silence")
        if self.tts_max_input_chars is not None:
            cmd.extend(["--tts-max-input-chars", str(self.tts_max_input_chars)])
        if self.g2p_dict:
            cmd.extend(["--g2p-dict", self.g2p_dict])
        if self.voice_dir:
            cmd.extend(["--voice-dir", self.voice_dir])
        if self.make_ref:
            cmd.append("--make-ref")
        if self.make_ref_output:
            cmd.extend(["--make-ref-output", self.make_ref_output])
        if self.make_ref_encoder:
            cmd.extend(["--make-ref-encoder", self.make_ref_encoder])
        if self.make_ref_aligner:
            cmd.extend(["--make-ref-aligner", self.make_ref_aligner])
        if self.watermark_model:
            cmd.extend(["--watermark-model", self.watermark_model])
        # Provenance / EU AI Act controls for voice cloning
        # Watermark + C2PA signing are ON by default in CrispASR.
        # Only --no-watermark opts out (with operator responsibility shift).
        if self.i_have_rights:
            cmd.append("--i-have-rights")
        if self.accept_license:
            cmd.extend(["--accept-license", self.accept_license])
        if self.no_spoken_disclaimer:
            cmd.append("--no-spoken-disclaimer")
        if self.no_watermark:
            cmd.append("--no-watermark")
            logging.warning(
                "Watermarking disabled. AI-content marking responsibility "
                "rests with the operator per EU AI Act Art. 50."
            )
        if self.no_c2pa:
            cmd.append("--no-c2pa")
        if self.accept_marking_responsibility:
            cmd.append("--accept-marking-responsibility")
        if self.c2pa_cert:
            cmd.extend(["--c2pa-cert", self.c2pa_cert])
        if self.c2pa_key:
            cmd.extend(["--c2pa-key", self.c2pa_key])
        if self.auto_download:
            cmd.append("--auto-download")
        if self.cache_dir:
            cmd.extend(["--cache-dir", self.cache_dir])
        if self.tts_play:
            cmd.append("--tts-play")
        if self.tts_play_device is not None:
            cmd.extend(["--tts-play-device", str(self.tts_play_device)])
        if self.language:
            cmd.extend(["-l", self.language])

        logging.info(f"Running: {' '.join(cmd)}")

        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()

        if stderr:
            for line in stderr.strip().splitlines():
                logging.info(f"crispasr: {line}")

        if process.returncode != 0:
            raise RuntimeError(f"CrispASR TTS failed (code {process.returncode}): {stderr}")

        if os.path.isfile(output_path):
            logging.info(f"TTS output: {output_path}")
            return output_path

        raise FileNotFoundError(f"TTS output not created: {output_path}")

    def apply_provenance(self, output_path, model=None, voice=None, locale=None):
        """Verify the binary's marking, and supply a floor if it is missing.

        The binary applies the layers itself, so re-running them here would
        stack a second C2PA manifest and a second watermark on the first.
        But the previous implementation went to the other extreme: it
        *reported* success straight from the flags without ever looking at the
        file, so a build without C2PA support, an engine that cannot
        watermark, or a version that ignores a flag all produced
        "Marked as AI-generated (watermark + AI marker + C2PA)" over
        unmarked audio.

        The flags are not a reliable proxy in either direction. The binary
        requires ``--accept-marking-responsibility`` before it honours
        ``--no-watermark`` or ``--no-c2pa``, and on the CLI it force-keeps the
        watermark regardless — so a flags-only report is wrong when the user
        opts out *and* wrong when the binary silently declines to mark.

        So: inspect the file. If nothing verifiable is there and the operator
        has not taken responsibility, apply the dependency-free declarative
        marker, which is idempotent and leaves the samples untouched.
        """
        from utils.provenance import enforce_marking, new_result, verify_marking

        if self.accept_marking_responsibility:
            # Report what is actually on the file — the binary may still have
            # marked it, and claiming "unmarked" would be its own falsehood.
            found = verify_marking(output_path)
            return new_result(
                opted_out=True,
                watermark=bool(found.get("watermark")),
                marker=bool(found.get("marker")),
                c2pa=bool(found.get("c2pa")),
            )

        found = verify_marking(output_path)
        # The binary speaks the disclosure only when it clones from reference
        # audio, so report it on the same condition. `bool(self.voice)` was
        # also true for a preset voice name, which made every stock-voice
        # synthesis claim "Marked as AI-generated (spoken disclosure + ...)"
        # over audio that carried no disclosure and needed none — Art. 50(4)
        # is not engaged by a stock voice. It ignored the per-call `voice`
        # argument as well. Mirrors CrispasrBackend.apply_provenance.
        cloning = self.resolve_reference_audio(voice) is not None
        result = new_result(
            spoken=cloning and not self.no_spoken_disclaimer,
            spoken_required=cloning,
            suppressed_spoken=cloning and self.no_spoken_disclaimer,
            watermark=bool(found.get("watermark")),
            marker=bool(found.get("marker")),
            c2pa=bool(found.get("c2pa")),
        )

        # "Cannot tell" is not "absent": if no detector is installed for the
        # robust layers, only the declarative marker is a reliable signal.
        undetectable = found.get("watermark") is None and found.get("c2pa") is None

        # The floor is applied unconditionally, not only when the detectors
        # came up empty. Gating it on "nothing was detected" made an Art. 50(2)
        # guarantee depend on a detector being right, and the spread-spectrum
        # detector is not: at its old threshold it read ~12% of unwatermarked
        # audio as marked. One false positive there suppressed the floor, and
        # enforce_marking below then passed on the phantom reading — shipping
        # genuinely unmarked audio under a printed "Marked as AI-generated".
        #
        # Applying it always costs nothing to be wrong about: embed_ai_marker
        # is idempotent, needs no dependency, and leaves the samples untouched.
        # A marking obligation should not be decided by a coin flip that lands
        # the wrong way one time in eight.
        try:
            from utils.ai_marking import embed_ai_marker

            if embed_ai_marker(output_path, model=model or self.model_id):
                if not result["marker"]:
                    logging.info(
                        "Applied the declarative marker to CrispASR output as "
                        "an Art. 50(2) floor."
                    )
                result["marker"] = True
        except ImportError:
            pass

        if not (result["marker"] or result["watermark"] or result["c2pa"]):
            logging.warning(
                "Could not verify or apply AI-content marking for %s. EU AI "
                "Act Art. 50(2) requires machine-readable marking of "
                "synthetic audio.%s",
                output_path,
                (
                    " No watermark/C2PA detector is installed, so robust layers "
                    "could not be checked."
                    if undetectable
                    else ""
                ),
            )

        # Fail closed on the binary's output too. The binary marking it itself
        # is not a reason to trust it less carefully than the Python routes —
        # a build without C2PA support or an engine that cannot watermark is
        # exactly the case this catches, and the declarative floor above has
        # already had its chance to satisfy it.
        return enforce_marking(result, output_path)

    def list_voices(self):
        from config import TTS_BACKEND_MAP

        key = f"crispasr:{self.crispasr_backend}" if self.crispasr_backend else "crispasr:kokoro"
        entry = TTS_BACKEND_MAP.get(key, {})
        return entry.get("voices", [])
