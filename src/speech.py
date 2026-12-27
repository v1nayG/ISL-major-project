"""Non-blocking multilingual text-to-speech engine & MP3 synthesis cache."""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import config


def synthesize_mp3(
    text: str,
    lang: str = "hi",
    slow: bool = False,
    cache_dir: Path = config.DATA_DIR / "tts_cache",
) -> Optional[bytes]:
    """Synthesize and cache MP3 audio bytes via gTTS for browser or desktop playback."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    try:
        from gtts import gTTS

        lang_dir = Path(cache_dir) / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        speed_tag = "slow" if slow else "norm"
        key = hashlib.sha1(f"{lang}:{speed_tag}:{cleaned}".encode("utf-8")).hexdigest()[:16]
        mp3_path = lang_dir / f"{key}.mp3"

        if not mp3_path.exists():
            tld = "co.in" if lang == "en" else "com"
            tts = gTTS(text=cleaned, lang=lang, tld=tld, slow=slow)
            tts.save(str(mp3_path))

        return mp3_path.read_bytes()
    except Exception:
        return None


class SpeechEngine:
    """Plays speech in a background daemon thread without stalling the webcam loop."""

    def __init__(
        self,
        rate: int = 165,
        enabled: bool = True,
        default_lang: str = "hi",
        cache_dir: Path = config.DATA_DIR / "tts_cache",
    ) -> None:
        self.rate = rate
        self.enabled = enabled
        self.default_lang = default_lang
        self.cache_dir = Path(cache_dir)
        self._queue: "queue.Queue[Optional[Tuple[str, str]]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._available = False

        if self.enabled:
            self._start_worker()

    @property
    def available(self) -> bool:
        return self._available

    def _start_worker(self) -> None:
        self._available = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _play_gtts(self, text: str, lang: str) -> bool:
        try:
            from gtts import gTTS
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()

            lang_dir = self.cache_dir / lang
            lang_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha1(f"{lang}:{text}".encode("utf-8")).hexdigest()[:16]
            mp3_path = lang_dir / f"{key}.mp3"

            if not mp3_path.exists():
                tld = "co.in" if lang == "en" else "com"
                tts = gTTS(text=text, lang=lang, tld=tld)
                tts.save(str(mp3_path))

            pygame.mixer.music.load(str(mp3_path))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.music.unload()
            return True
        except Exception:
            return False

    def _run(self) -> None:
        pyttsx_engine = None
        try:
            import pyttsx3

            pyttsx_engine = pyttsx3.init()
            pyttsx_engine.setProperty("rate", self.rate)
        except Exception:
            pyttsx_engine = None

        while True:
            item = self._queue.get()
            if item is None:
                break
            text, lang = item
            try:
                played = self._play_gtts(text, lang)
                if not played and pyttsx_engine is not None:
                    pyttsx_engine.say(text)
                    pyttsx_engine.runAndWait()
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def speak(self, text: str, lang: Optional[str] = None) -> None:
        cleaned = (text or "").strip()
        if self.enabled and self._available and cleaned:
            # Drop stale backlog if user is signing fast so voice stays responsive
            while self._queue.qsize() > 2:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
            self._queue.put((cleaned, lang or self.default_lang))

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=1.0)
