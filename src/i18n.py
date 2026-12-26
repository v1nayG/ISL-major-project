"""Language mappings for translating recognized sign labels into output text and speech."""

from __future__ import annotations

from typing import Dict

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "hi": "Hindi (हिन्दी)",
    "mr": "Marathi (मराठी)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "en": "English (India)",
}

# Spoken/text translations for ISL words and digits
WORD_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "hi": {
        "HELLO": "नमस्ते",
        "THANK_YOU": "धन्यवाद",
        "GOOD_MORNING": "सुप्रभात",
        "GOOD_AFTERNOON": "शुभ दोपहर",
        "GOOD_EVENING": "शुभ संध्या",
        "GOOD_NIGHT": "शुभ रात्रि",
        "HOW_ARE_YOU": "आप कैसे हैं",
        "ALRIGHT": "ठीक है",
        "PLEASED": "मिलकर खुशी हुई",
        "1": "एक",
        "2": "दो",
        "3": "तीन",
        "4": "चार",
        "5": "पाँच",
        "6": "छह",
        "7": "सात",
        "8": "आठ",
        "9": "नौ",
    },
    "mr": {
        "HELLO": "नमस्कार",
        "THANK_YOU": "धन्यवाद",
        "GOOD_MORNING": "सुप्रभात",
        "GOOD_AFTERNOON": "शुभ दुपार",
        "GOOD_EVENING": "शुभ संध्या",
        "GOOD_NIGHT": "शुभ रात्री",
        "HOW_ARE_YOU": "तुम्ही कसे आहात",
        "ALRIGHT": "ठीक आहे",
        "PLEASED": "भेटून आनंद झाला",
        "1": "एक",
        "2": "दोन",
        "3": "तीन",
        "4": "चार",
        "5": "पाच",
        "6": "सहा",
        "7": "सात",
        "8": "आठ",
        "9": "नऊ",
    },
    "kn": {
        "HELLO": "ನಮಸ್ಕಾರ",
        "THANK_YOU": "ಧನ್ಯವಾದಗಳು",
        "GOOD_MORNING": "ಶುಭೋದಯ",
        "GOOD_AFTERNOON": "ಶುಭ ಮಧ್ಯಾಹ್ನ",
        "GOOD_EVENING": "ಶುಭ ಸಂಜೆ",
        "GOOD_NIGHT": "ಶುಭ ರಾತ್ರಿ",
        "HOW_ARE_YOU": "ನೀವು ಹೇಗಿದ್ದೀರಿ",
        "ALRIGHT": "ಸರಿ",
        "PLEASED": "ಸಂತೋಷವಾಯಿತು",
        "1": "ಒಂದು",
        "2": "ಎರಡು",
        "3": "ಮೂರು",
        "4": "ನಾಲ್ಕು",
        "5": "ಐದು",
        "6": "ಆರು",
        "7": "ಏಳು",
        "8": "ಎಂಟು",
        "9": "ಒಂಬತ್ತು",
    },
    "ta": {
        "HELLO": "வணக்கம்",
        "THANK_YOU": "நன்றி",
        "GOOD_MORNING": "காலை வணக்கம்",
        "GOOD_AFTERNOON": "மதிய வணக்கம்",
        "GOOD_EVENING": "மாலை வணக்கம்",
        "GOOD_NIGHT": "இரவு வணக்கம்",
        "HOW_ARE_YOU": "நீங்கள் எப்படி இருக்கிறீர்கள்",
        "ALRIGHT": "சரி",
        "PLEASED": "மகிழ்ச்சி",
        "1": "ஒன்று",
        "2": "இரண்டு",
        "3": "மூன்று",
        "4": "நான்கு",
        "5": "ஐந்து",
        "6": "ஆறு",
        "7": "ஏழு",
        "8": "எட்டு",
        "9": "ஒன்பது",
    },
    "te": {
        "HELLO": "నమస్కారం",
        "THANK_YOU": "ధన్యవాదాలు",
        "GOOD_MORNING": "శుభోదయం",
        "GOOD_AFTERNOON": "శుభ మధ్యాహ్నం",
        "GOOD_EVENING": "శుభ సాయంత్రం",
        "GOOD_NIGHT": "శుభ రాత్రి",
        "HOW_ARE_YOU": "మీరు ఎలా ఉన్నారు",
        "ALRIGHT": "సరే",
        "PLEASED": "సంతోషం",
        "1": "ఒకటి",
        "2": "రెండు",
        "3": "మూడు",
        "4": "నాలుగు",
        "5": "ఐదు",
        "6": "ఆరు",
        "7": "ఏడు",
        "8": "ఎనిమిది",
        "9": "తొమ్మిది",
    },
    "en": {
        "HELLO": "Hello",
        "THANK_YOU": "Thank you",
        "GOOD_MORNING": "Good morning",
        "GOOD_AFTERNOON": "Good afternoon",
        "GOOD_EVENING": "Good evening",
        "GOOD_NIGHT": "Good night",
        "HOW_ARE_YOU": "How are you",
        "ALRIGHT": "Alright",
        "PLEASED": "Pleased to meet you",
    },
}

# Phonetic transliteration for Hindi & Marathi Devanagari sign labels
DEVANAGARI_MAP: Dict[str, Dict[str, str]] = {
    "अ": {"en": "a", "kn": "ಅ", "te": "అ"},
    "आ": {"en": "aa", "kn": "ಆ", "te": "ఆ"},
    "इ": {"en": "i", "kn": "ಇ", "te": "ఇ"},
    "ई": {"en": "ee", "kn": "ಈ", "te": "ఈ"},
    "उ": {"en": "u", "kn": "ಉ", "te": "ఉ"},
    "ऊ": {"en": "oo", "kn": "ಊ", "te": "ఊ"},
    "ऋ": {"en": "ri", "kn": "ಋ", "te": "ఋ"},
    "ए": {"en": "e", "kn": "ಎ", "te": "ఎ"},
    "ऐ": {"en": "ai", "kn": "ಐ", "te": "ఐ"},
    "ओ": {"en": "o", "kn": "ಒ", "te": "ఒ"},
    "औ": {"en": "au", "kn": "ಔ", "te": "ఔ"},
    "क": {"en": "ka", "kn": "ಕ", "te": "క"},
    "ख": {"en": "kha", "kn": "ಖ", "te": "ఖ"},
    "ग": {"en": "ga", "kn": "ಗ", "te": "గ"},
    "घ": {"en": "gha", "kn": "ಘ", "te": "ఘ"},
    "ङ": {"en": "nga", "kn": "ಙ", "te": "ఙ"},
    "च": {"en": "cha", "kn": "ಚ", "te": "చ"},
    "छ": {"en": "chha", "kn": "ಛ", "te": "ఛ"},
    "ज": {"en": "ja", "kn": "ಜ", "te": "జ"},
    "झ": {"en": "jha", "kn": "ಝ", "te": "ఝ"},
    "ट": {"en": "ta", "kn": "ಟ", "te": "ట"},
    "ठ": {"en": "tha", "kn": "ಠ", "te": "ఠ"},
    "ड": {"en": "da", "kn": "ಡ", "te": "డ"},
    "ढ": {"en": "dha", "kn": "ಢ", "te": "ఢ"},
    "ण": {"en": "na", "kn": "ಣ", "te": "ణ"},
    "त": {"en": "ta", "kn": "ತ", "te": "త"},
    "थ": {"en": "tha", "kn": "ಥ", "te": "థ"},
    "द": {"en": "da", "kn": "ದ", "te": "ద"},
    "ध": {"en": "dha", "kn": "ಧ", "te": "ధ"},
    "न": {"en": "na", "kn": "ನ", "te": "న"},
    "प": {"en": "pa", "kn": "ಪ", "te": "ప"},
    "फ": {"en": "pha", "kn": "ಫ", "te": "ఫ"},
    "ब": {"en": "ba", "kn": "ಬ", "te": "బ"},
    "भ": {"en": "bha", "kn": "ಭ", "te": "భ"},
    "म": {"en": "ma", "kn": "ಮ", "te": "మ"},
    "य": {"en": "ya", "kn": "ಯ", "te": "య"},
    "र": {"en": "ra", "kn": "ರ", "te": "ర"},
    "ल": {"en": "la", "kn": "ಲ", "te": "ల"},
    "ळ": {"en": "la", "kn": "ಳ", "te": "ళ"},
    "व": {"en": "va", "kn": "ವ", "te": "వ"},
    "श": {"en": "sha", "kn": "ಶ", "te": "శ"},
    "स": {"en": "sa", "kn": "ಸ", "te": "స"},
    "ह": {"en": "ha", "kn": "ಹ", "te": "హ"},
    "क्ष": {"en": "ksha", "kn": "ಕ್ಷ", "te": "క్ష"},
    "ज्ञ": {"en": "gya", "kn": "ಜ್ಞ", "te": "జ్ఞ"},
}


def translate_sign(label: str, lang: str = "hi") -> str:
    """Return the localized display/spoken string for a sign label in the target language."""
    raw = (label or "").strip()
    if not raw:
        return ""

    if raw in DEVANAGARI_MAP:
        if lang in ("hi", "mr"):
            return raw
        return DEVANAGARI_MAP[raw].get(lang, DEVANAGARI_MAP[raw]["en"])

    key = raw.upper()
    mapping = WORD_TRANSLATIONS.get(lang, WORD_TRANSLATIONS["en"])
    if key in mapping:
        return mapping[key]
    return key.replace("_", " ")
