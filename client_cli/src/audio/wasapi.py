"""Windows capture via ``soundcard`` (WASAPI). The default backend.

Why soundcard rather than pyaudiowpatch:

* It opens the stream with ``AUTOCONVERTPCM`` + ``RATEADJUST``, so WASAPI does the 48 kHz ->
  16 kHz resample and the N -> 1 channel remix *in the driver*. We ask for 16 kHz mono and
  that is what we get -- no resampler, no downmix, no boundary artefacts.
* When the render endpoint is idle (nothing is playing) it synthesises the right number of
  zero samples instead of stalling. That matters: without silence reaching the server's VAD,
  the last utterance before a pause never gets closed.

``sounddevice`` is not an option at all -- its bundled PortAudio has no loopback support and
``WasapiSettings`` exposes no loopback flag.
"""

from __future__ import annotations

import logging
import time

from audio.base import AudioSourceError, DeviceChanged, DeviceUnavailable
from audio.resample import float_to_int16
from meeting_protocol import SAMPLE_RATE, SOURCE_MIC, SOURCE_SPEAKER, ms_to_samples

logger = logging.getLogger(__name__)

#: How often to re-check whether Windows switched the default device under us. Neither
#: soundcard nor pyaudiowpatch offers device-change notifications.
DEVICE_POLL_S = 2.0


def _soundcard():
    """Import soundcard lazily.

    Importing it on Linux dlopens libpulse at module import time, which would make the whole
    CLI unimportable on a machine with no PulseAudio -- including CI.
    """
    try:
        import soundcard
    except Exception as exc:  # pragma: no cover - platform dependent
        raise AudioSourceError(
            "the soundcard backend is unavailable (run this on Windows, or use "
            f"--backend wav for offline testing): {exc}"
        ) from exc
    return soundcard


class SoundcardSource:
    """Capture either the default microphone or the default speaker's loopback."""

    def __init__(
        self,
        source: int,
        *,
        device: str | None = None,
        frame_ms: int = 40,
        exclude_monitors: bool = True,
    ) -> None:
        self.source = source
        self.name = "unopened"
        self._device_hint = device
        self._frames = ms_to_samples(frame_ms)
        self._exclude_monitors = exclude_monitors
        self._recorder = None
        self._ctx = None
        self._device_key: str | None = None
        self._last_poll = 0.0

    # ------------------------------------------------------------------ device resolution

    def _resolve(self):
        sc = _soundcard()
        if self.source == SOURCE_MIC:
            if self._device_hint:
                mic = sc.get_microphone(self._device_hint, include_loopback=False)
            else:
                mic = sc.default_microphone()
            if mic is None:
                raise DeviceUnavailable("no input device found")
            return mic, f"mic: {mic.name}"

        if self.source != SOURCE_SPEAKER:
            raise AudioSourceError(f"unsupported source {self.source}")

        speaker = sc.get_speaker(self._device_hint) if self._device_hint else sc.default_speaker()
        if speaker is None:
            raise DeviceUnavailable(
                "no output device found, so there is no meeting audio to capture"
            )
        loopback = sc.get_microphone(str(speaker.name), include_loopback=True)
        if loopback is None:
            raise DeviceUnavailable(f"no loopback capture available for {speaker.name!r}")
        return loopback, f"loopback: {speaker.name}"

    def _device_identity(self) -> str | None:
        """Cheap fingerprint of the device we should be using, for change detection."""
        if self._device_hint:
            return self._device_hint
        try:
            sc = _soundcard()
            device = sc.default_microphone() if self.source == SOURCE_MIC else sc.default_speaker()
            return None if device is None else str(device.id)
        except Exception:
            return self._device_key

    # ------------------------------------------------------------------ AudioSource

    def open(self) -> None:
        device, label = self._resolve()
        try:
            # Ask WASAPI for the wire format directly; it converts in the driver.
            ctx = device.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=self._frames)
            recorder = ctx.__enter__()
        except AssertionError as exc:
            # soundcard asserts on the mix format being extensible float. A driver that
            # reports a plain WAVEFORMATEX trips this; --backend portaudio handles those.
            raise AudioSourceError(
                f"{label}: this driver's audio format is not supported by the soundcard "
                "backend; retry with --backend portaudio"
            ) from exc
        except OSError as exc:
            raise DeviceUnavailable(
                f"{label}: cannot open device ({exc}). If another application has it in "
                "exclusive mode, close that application or pick a different device."
            ) from exc
        self._ctx = ctx
        self._recorder = recorder
        self.name = label
        self._device_key = self._device_identity()
        self._last_poll = time.monotonic()
        logger.info("opened %s", label)

    def read(self) -> bytes:
        if self._recorder is None:
            raise AudioSourceError("source is not open")
        self._poll_device()
        try:
            data = self._recorder.record(numframes=self._frames)
        except OSError as exc:
            # AUDCLNT_E_DEVICE_INVALIDATED and friends surface as OSError.
            raise DeviceChanged(f"{self.name}: device went away ({exc})") from exc
        return float_to_int16(data.reshape(-1)).tobytes()

    def _poll_device(self) -> None:
        now = time.monotonic()
        if now - self._last_poll < DEVICE_POLL_S:
            return
        self._last_poll = now
        current = self._device_identity()
        if current is not None and current != self._device_key:
            raise DeviceChanged(f"{self.name}: default device changed")

    def close(self) -> None:
        ctx, self._ctx, self._recorder = self._ctx, None, None
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:  # pragma: no cover - best effort teardown
                logger.debug("error closing %s", self.name, exc_info=True)


def list_devices() -> dict[str, list[str]]:
    sc = _soundcard()
    return {
        "speakers (loopback source for 'They')": [
            f"{s.name}{'  [default]' if s.id == sc.default_speaker().id else ''}"
            for s in sc.all_speakers()
        ],
        "microphones (source for 'You')": [
            f"{m.name}{'  [default]' if m.id == sc.default_microphone().id else ''}"
            for m in sc.all_microphones()
        ],
    }
