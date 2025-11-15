import os
import time

# ======== Mapa etiqueta - archivo WAV (ajustá según tu carpeta audio/) ========
AUDIO_MAP = {
    "HOLA": os.path.join("audio", "hola.wav"),
    "COMO_ESTAS": os.path.join("audio", "como_estas.wav"),
    "BIEN": os.path.join("audio", "bien.wav"),
    "QUIERO": os.path.join("audio", "quiero.wav"),
    "APRENDER": os.path.join("audio", "aprender.wav"),
    "CONDUCIR": os.path.join("audio", "conducir.wav"),
}

_sa = None
_sa_cache = {}
try:
    import simpleaudio as _sa  # type: ignore
except Exception:
    _sa = None

_win = None
if os.name == "nt":
    try:
        import winsound as _win  # type: ignore
    except Exception:
        _win = None


def _play_wav(path: str):
    """Reproduce un wav de forma no bloqueante si es posible."""
    if not os.path.isfile(path):
        print(f"[AUDIO] No encontrado: {path}")
        return

    # simpleaudio (cross-platform, non-blocking)
    if _sa is not None:
        try:
            if path not in _sa_cache:
                _sa_cache[path] = _sa.WaveObject.from_wave_file(path)
            _sa_cache[path].play()
            return
        except Exception as e:
            print(f"[AUDIO] simpleaudio falló: {e}")

    # winsound (Windows)
    if _win is not None:
        try:
            _win.PlaySound(path, _win.SND_FILENAME | _win.SND_ASYNC)
            return
        except Exception as e:
            print(f"[AUDIO] winsound falló: {e}")

    print(
        "[AUDIO] Ningún backend disponible. "
        "Instala 'simpleaudio' con: pip install simpleaudio"
    )


def play_audio_for_label(label: str, cooldown_sec: float = 1.0, state=None):
    if state is None:
        state = {}

    now = time.time()
    last = state.get("last_label")
    last_t = state.get("last_time", 0.0)

    if label != last or (now - last_t) >= cooldown_sec:
        path = AUDIO_MAP.get(label.upper())
        if path:
            _play_wav(path)
            state["last_label"] = label
            state["last_time"] = now
