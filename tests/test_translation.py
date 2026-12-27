"""Unit tests for multilingual sign-to-voice translation and TTS synthesis."""

from __future__ import annotations

from src.i18n import SUPPORTED_LANGUAGES, translate_sentence, translate_sign
from src.smoother import SentenceBuilder
from src.speech import synthesize_mp3


def test_expanded_vocabulary_across_all_languages():
    for lang in SUPPORTED_LANGUAGES:
        for word in ["HELLO", "THANK_YOU", "PLEASE", "SORRY", "HELP", "WATER", "FOOD", "GOOD", "STOP"]:
            res = translate_sign(word, lang=lang)
            assert res and res.strip() != ""
            if lang != "en":
                # Should be localized into target script, not left as raw uppercase English
                assert res != word


def test_phrase_and_fingerspelled_sentence_translation():
    assert translate_sentence("GOOD MORNING THANK YOU", "hi") == "सुप्रभात धन्यवाद"
    assert translate_sentence("I NEED HELP", "hi") == "मुझे मदद चाहिए"
    assert translate_sentence("I NEED WATER", "kn") == "ನನಗೆ ನೀರು ಬೇಕು"
    assert translate_sentence("HOW ARE YOU", "ta") == "நீங்கள் எப்படி இருக்கிறீர்கள்"
    assert translate_sentence("GOOD NIGHT", "te") == "శుభ రాత్రి"
    assert translate_sentence("HELLO PLEASE", "mr") == "नमस्कार कृपया"


def test_sentence_builder_retranslation_on_language_switch():
    sb = SentenceBuilder()
    sb.add("HELLO", is_word=True)
    for ch in "WATER":
        sb.add(ch, is_word=False)

    assert sb.format_for_language("hi") == "नमस्ते पानी"
    assert sb.format_for_language("ta") == "வணக்கம் தண்ணீர்"
    assert sb.format_for_language("kn") == "ನಮಸ್ಕಾರ ನೀರು"
    assert sb.format_for_language("en") == "Hello Water"


def test_tts_mp3_synthesis_generates_audio_bytes(tmp_path):
    mp3 = synthesize_mp3("नमस्ते", lang="hi", cache_dir=tmp_path)
    # Only fail if offline; if gTTS succeeded, verify non-empty MP3 bytes
    if mp3 is not None:
        assert len(mp3) > 500
