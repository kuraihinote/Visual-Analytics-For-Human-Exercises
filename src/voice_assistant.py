import queue
import threading
import time
from typing import Optional


class VoiceAssistant:
    """
    Lightweight, non-blocking text-to-speech helper for real-time feedback.
    Uses a background thread so speaking does not pause video processing.
    """

    def __init__(self, enabled: bool = True, min_interval: float = 0.2) -> None:
        try:
            import pyttsx3  # type: ignore
        except Exception:
            self._engine_available = False
            self.enabled = False
            return

        self.enabled = enabled
        self._engine_available = True
        self._min_interval = min_interval
        self._last_spoken_at = 0.0
        self._last_text: Optional[str] = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def speak(self, text: str) -> None:
        if not self.enabled or not self._engine_available or not text.strip():
            return
        now = time.time()
        # Rate-limit by time only; allow repeated messages.
        if (now - self._last_spoken_at) < self._min_interval:
            return
        self._queue.put(text.strip())

    def _worker(self) -> None:
        try:
            import pyttsx3  # type: ignore
        except Exception:
            return

        engine = pyttsx3.init()
        while True:
            text = self._queue.get()
            try:
                engine.say(text)
                engine.runAndWait()
                self._last_text = text
                self._last_spoken_at = time.time()
            except Exception:
                # If the engine fails, drop the request but keep the thread alive.
                pass
