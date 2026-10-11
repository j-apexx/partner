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
import sys
import threading
import time

from audio.base import AudioSourceError, DeviceChanged, DeviceUnavailable
from audio.resample import float_to_int16
from meeting_protocol import SAMPLE_RATE, SOURCE_MIC, SOURCE_SPEAKER, ms_to_samples

logger = logging.getLogger(__name__)

#: How often to re-check whether Windows switched the default device under us. Neither
#: soundcard nor pyaudiowpatch offers device-change notifications.
DEVICE_POLL_S = 2.0

_com = threading.local()

_FORMAT_HINT = (
    "this driver's mix format is not supported by the soundcard backend (falling back to PortAudio)"
)


def _ensure_com_initialized() -> None:
    """Initialise COM for the calling thread.

    soundcard builds its ``_COMLibrary`` once, at module import, so COM gets initialised on
    whichever thread imports the module first -- and we import it lazily, from inside a
    capture thread. With one thread per source, the second one would then call COM APIs on a
    thread where COM was never initialised and fail with ``CO_E_NOTINITIALIZED``
    (``0x800401F0``), which is a bare ``RuntimeError`` out of soundcard's error check.

    MTA matches what soundcard itself requests, so the two cannot disagree about the
    apartment model.
    """
    if sys.platform != "win32" or getattr(_com, "ready", False):
        return

    import ctypes

    COINIT_MULTITHREADED = 0x0
    S_OK, S_FALSE, RPC_E_CHANGED_MODE = 0x0, 0x1, 0x80010106

    hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED) & 0xFFFFFFFF
    if hr not in (S_OK, S_FALSE, RPC_E_CHANGED_MODE):
        raise AudioSourceError(f"CoInitializeEx failed for this thread (0x{hr:08x})")
    # Flag rather than a matching CoUninitialize: a source can be reopened many times on the
    # same thread after a device change, and we only want to initialise once.
    _com.ready = True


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
    _ensure_com_initialized()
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
        # Every COM failure inside soundcard surfaces as a bare RuntimeError from its
        # check_error, so enumeration has to be wrapped or the capture thread dies with a
        # traceback instead of a typed error the orchestrator can act on.
        try:
            return self._resolve_device()
        except AudioSourceError:
            raise
        except AssertionError as exc:
            raise AudioSourceError(f"{self._role()}: {_FORMAT_HINT}") from exc
        except RuntimeError as exc:
            raise DeviceUnavailable(
                f"{self._role()}: Windows audio enumeration failed ({exc})"
            ) from exc

    def _role(self) -> str:
        return "mic" if self.source == SOURCE_MIC else "loopback"

    def _resolve_device(self):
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
            # soundcard asserts the device's mix format is WAVE_FORMAT_EXTENSIBLE float32
            # (mediafoundation.py, _AudioClient.__init__). Plenty of USB headsets report
            # something else and trip it; PortAudio opens those fine.
            raise AudioSourceError(f"{label}: {_FORMAT_HINT}") from exc
        except OSError as exc:
            raise DeviceUnavailable(
                f"{label}: cannot open device ({exc}). If another application has it in "
                "exclusive mode, close that application or pick a different device."
            ) from exc
        except RuntimeError as exc:
            raise DeviceUnavailable(f"{label}: cannot open device ({exc})") from exc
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
        except (OSError, RuntimeError) as exc:
            # AUDCLNT_E_DEVICE_INVALIDATED and friends surface as OSError, and any other COM
            # failure as a bare RuntimeError.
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
    sc = _soundcard()  # also initialises COM for this thread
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
