"""Pre-warm offline gTTS audio cache for all ISL words, digits, and letters."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from gtts import gTTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.i18n import DEVANAGARI_MAP, SUPPORTED_LANGUAGES, WORD_TRANSLATIONS, translate_sign


def prewarm(languages=None) -> int:
    languages = languages or list(SUPPORTED_LANGUAGES.keys())
    all_labels = (
        list(config.STATIC_LABELS)
        + list(WORD_TRANSLATIONS["en"].keys())
        + list(DEVANAGARI_MAP.keys())
    )
    cache_dir = config.DATA_DIR / "tts_cache"
    created = 0

    for lang in languages:
        lang_dir = cache_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        seen = set()
        for lbl in all_labels:
            phrase = translate_sign(lbl, lang=lang)
            if not phrase or phrase in seen:
                continue
            seen.add(phrase)
            key = hashlib.sha1(f"{lang}:{phrase}".encode("utf-8")).hexdigest()[:16]
            out = lang_dir / f"{key}.mp3"
            if out.exists():
                continue
            tld = "co.in" if lang == "en" else "com"
            gTTS(text=phrase, lang=lang, tld=tld).save(str(out))
            created += 1
    return created


if __name__ == "__main__":
    n = prewarm()
    print(f"Pre-warmed {n} TTS audio clips in {config.DATA_DIR / 'tts_cache'}", flush=True)
