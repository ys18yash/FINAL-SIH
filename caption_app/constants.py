"""
Constants and global variables for the Caption App
"""

import sys
import os
from typing import Optional

# ============================================================================
# VOSK for Offline Speech Recognition
# Vosk is PyInstaller-friendly, lightweight, and supports Indian languages
# ============================================================================

VOSK_AVAILABLE = False
VAD_AVAILABLE = False
_VOSK_MODELS = {}        # language_code -> Vosk Model instance
_VOSK_MODEL_PATHS = {}   # language_code -> absolute path

# Audio-based language detection with MMS (Massively Multilingual Speech)
# Supports 4000+ languages including all Indic languages
MMS_LID_AVAILABLE = False
MMS_LID_MODEL = None
MMS_LID_PROCESSOR = None

# Officially published lightweight Vosk models for Indic languages
# These URLs were verified with HTTP HEAD requests (Dec 2025)
VOSK_MODEL_CATALOG = {
    "en": {
        "name": "vosk-model-small-en-in-0.4",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip",
        "description": "Indian English (36 MB)"
    },
    "hi": {
        "name": "vosk-model-small-hi-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-hi-0.22.zip",
        "description": "Hindi (42 MB)"
    },
    "bn": {
        "name": "vosk-model-small-bn-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-bn-0.22.zip",
        "description": "Bengali (48 MB)"
    },
    "ta": {
        "name": "vosk-model-small-ta-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-ta-0.22.zip",
        "description": "Tamil (44 MB)"
    },
    "te": {
        "name": "vosk-model-small-te-0.42",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-te-0.42.zip",
        "description": "Telugu (58 MB)"
    },
    "mr": {
        "name": "vosk-model-small-mr-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-mr-0.22.zip",
        "description": "Marathi (46 MB)"
    },
    "gu": {
        "name": "vosk-model-small-gu-0.42",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-gu-0.42.zip",
        "description": "Gujarati (100 MB)"
    },
    "kn": {
        "name": "vosk-model-small-kn-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-kn-0.22.zip",
        "description": "Kannada (44 MB)"
    },
    "ml": {
        "name": "vosk-model-small-ml-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-ml-0.22.zip",
        "description": "Malayalam (45 MB)"
    },
    "pa": {
        "name": "vosk-model-small-pa-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-pa-0.22.zip",
        "description": "Punjabi (43 MB)"
    },
    "or": {
        "name": "vosk-model-small-or-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-or-0.22.zip",
        "description": "Odia (44 MB)"
    },
    "as": {
        "name": "vosk-model-small-as-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-as-0.22.zip",
        "description": "Assamese (44 MB)"
    },
    "ur": {
        "name": "vosk-model-small-ur-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-ur-0.22.zip",
        "description": "Urdu (46 MB)"
    },
}

# Map alternate language codes to catalog entries
VOSK_MODEL_ALIASES = {
    "en-in": "en",
    "english": "en",
    "hindi": "hi",
    "bengali": "bn",
    "bangla": "bn",
    "tamil": "ta",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
    "kannada": "kn",
    "malayalam": "ml",
    "punjabi": "pa",
    "odia": "or",
    "oriya": "or",
    "assamese": "as",
    "urdu": "ur",
}

# Check if we're running as a frozen exe (PyInstaller)
IS_FROZEN = getattr(sys, 'frozen', False)

# Try to load Vosk (works in both dev and exe)
try:
    from vosk import Model, KaldiRecognizer
    VOSK_AVAILABLE = True
    print("[Vosk] vosk is available")
    
    # Record available models (but don't fail if missing)
    try:
        for lang_code, info in VOSK_MODEL_CATALOG.items():
            name = info["name"]
            candidate_paths = [
                os.path.join("models", name),
                name,
                os.path.join(os.getcwd(), "models", name),
            ]
            for candidate in candidate_paths:
                abs_path = os.path.abspath(candidate)
                if os.path.exists(abs_path) and lang_code not in _VOSK_MODEL_PATHS:
                    _VOSK_MODEL_PATHS[lang_code] = abs_path
                    print(f"[Vosk] Found installed model for '{lang_code}' at {abs_path}")
                    break
        
        if not _VOSK_MODEL_PATHS:
            print("[Vosk] No model found - offline mode will prompt for download")
            print("[Vosk] Download models from: https://alphacephei.com/vosk/models")
            
    except Exception as e:
        print(f"[Vosk] Warning: Failed to pre-load model: {e}")
        _VOSK_MODEL_PATHS.clear()
        
except ImportError:
    print("[Vosk] vosk not installed - offline mode unavailable")
    print("[Vosk] Install with: pip install vosk")
except Exception as e:
    print(f"[Vosk] Error loading vosk: {e}")

# SpeechBrain ECAPA-TDNN for audio-based language identification (~86MB model)
SPEECHBRAIN_LID_AVAILABLE = False
try:
    # Patch for torchaudio 2.9+ compatibility (list_audio_backends was removed)
    import torchaudio
    if not hasattr(torchaudio, 'list_audio_backends'):
        # Create a dummy function to prevent AttributeError
        torchaudio.list_audio_backends = lambda: []
    
    from speechbrain.inference.classifiers import EncoderClassifier
    SPEECHBRAIN_LID_AVAILABLE = True
    print("[LangDetect] SpeechBrain ECAPA-TDNN available (audio-based, 107 languages)")
except ImportError as e:
    print(f"[LangDetect] SpeechBrain not available. Install: pip install speechbrain ({e})")
except AttributeError as e:
    print(f"[LangDetect] SpeechBrain compatibility issue: {e}")
except Exception as e:
    print(f"[LangDetect] SpeechBrain failed to load: {e}")

_SPEECHBRAIN_LID_MODEL = None

def load_speechbrain_lid():
    """Load SpeechBrain ECAPA-TDNN language identification model."""
    global _SPEECHBRAIN_LID_MODEL
    if _SPEECHBRAIN_LID_MODEL is not None:
        return _SPEECHBRAIN_LID_MODEL
    if not SPEECHBRAIN_LID_AVAILABLE:
        return None
    try:
        from speechbrain.inference.classifiers import EncoderClassifier
        import os
        # Store model in models folder
        model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "speechbrain-lid")
        _SPEECHBRAIN_LID_MODEL = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            savedir=model_dir
        )
        print(f"[LangDetect] SpeechBrain LID model loaded from {model_dir}")
        return _SPEECHBRAIN_LID_MODEL
    except Exception as e:
        print(f"[LangDetect] Failed to load SpeechBrain LID: {e}")
        return None

try:
    import webrtcvad
    VAD_AVAILABLE = True
    print("[VAD] webrtcvad is available")
except ImportError:
    try:
        # Try the wheels version
        import webrtcvad_wheels as webrtcvad  # type: ignore[import-not-found]
        VAD_AVAILABLE = True
        print("[VAD] webrtcvad-wheels is available")
    except ImportError:
        print("[VAD] webrtcvad not installed - using energy-based VAD")


def get_vosk_model(language_code: Optional[str] = None):
    """Return a cached Vosk model instance, loading it on-demand if needed."""
    if not VOSK_AVAILABLE:
        return None

    if language_code is None:
        # Return any loaded model
        if _VOSK_MODELS:
            return next(iter(_VOSK_MODELS.values()))
        if _VOSK_MODEL_PATHS:
            first_lang = next(iter(_VOSK_MODEL_PATHS.keys()))
            return load_vosk_model(first_lang)
        return None

    resolved = _resolve_vosk_language(language_code)
    if not resolved:
        return None

    if resolved in _VOSK_MODELS:
        return _VOSK_MODELS[resolved]

    if resolved in _VOSK_MODEL_PATHS:
        return load_vosk_model(resolved)

    return None


def get_vad():
    """Get the VAD module"""
    if VAD_AVAILABLE:
        try:
            import webrtcvad
            return webrtcvad
        except ImportError:
            import webrtcvad_wheels as webrtcvad  # type: ignore[import-not-found]
            return webrtcvad
    return None


def _resolve_vosk_language(language_code: str) -> str:
    """Resolve language code to catalog key if available."""
    code = (language_code or "").lower()
    if code in VOSK_MODEL_CATALOG:
        return code
    if code in VOSK_MODEL_ALIASES:
        alias = VOSK_MODEL_ALIASES[code]
        if alias in VOSK_MODEL_CATALOG:
            return alias
    return ""


def resolve_vosk_language(language_code: Optional[str]) -> str:
    """Public helper to resolve language code into catalog key."""
    return _resolve_vosk_language(language_code)





def download_vosk_model(language_code="hi"):
    """
    Download Vosk model for the specified language.
    Returns the path to the downloaded model directory.
    
    Currently confirmed models (Dec 2025):
    - en: Indian English (vosk-model-small-en-in-0.4)
    - hi: Hindi (vosk-model-small-hi-0.22)
    - bn: Bengali (vosk-model-small-bn-0.22)
    - ta: Tamil (vosk-model-small-ta-0.22)
    - te: Telugu (vosk-model-small-te-0.42)
    - mr: Marathi (vosk-model-small-mr-0.22)
    - gu: Gujarati (vosk-model-small-gu-0.42)
    - kn: Kannada (vosk-model-small-kn-0.22)
    - ml: Malayalam (vosk-model-small-ml-0.22)
    - pa: Punjabi (vosk-model-small-pa-0.22)
    - or: Odia (vosk-model-small-or-0.22)
    - as: Assamese (vosk-model-small-as-0.22)
    - ur: Urdu (vosk-model-small-ur-0.22)
    """
    import urllib.request
    import zipfile
    import shutil
    
    resolved = _resolve_vosk_language(language_code)
    if not resolved:
        print(f"[Vosk] No packaged model available for '{language_code}'.")
        return None

    model_info = VOSK_MODEL_CATALOG[resolved]
    model_name = model_info["name"]
    model_url = model_info["url"]
    
    # Create models directory
    models_dir = os.path.join(os.getcwd(), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, model_name)
    
    # Check if model already exists
    if os.path.exists(model_path):
        print(f"[Vosk] Model {model_name} already exists")
        return model_path
    
    # Download model
    zip_path = os.path.join(models_dir, f"{model_name}.zip")
    
    try:
        print(f"[Vosk] Downloading {model_name}...")
        print(f"[Vosk] From: {model_url}")
        
        # Download with progress
        def download_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size)
            print(f"\r[Vosk] Downloaded: {percent:.1f}%", end="")
        
        urllib.request.urlretrieve(model_url, zip_path, reporthook=download_progress)
        print()  # New line after progress
        
        # Extract model
        print(f"[Vosk] Extracting {model_name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(models_dir)
        
        # Remove zip file
        os.remove(zip_path)
        
        abs_model_path = os.path.abspath(model_path)
        _VOSK_MODEL_PATHS[resolved] = abs_model_path
        print(f"[Vosk] Model {model_name} installed successfully!")
        return abs_model_path
        
    except Exception as e:
        print(f"[Vosk] Error downloading model: {e}")
        # Clean up partial files
        if os.path.exists(zip_path):
            os.remove(zip_path)
        if os.path.exists(model_path):
            shutil.rmtree(model_path)
        return None


def load_vosk_model(language_code="hi"):
    """Load (and cache) the Vosk model for ``language_code`` if available."""
    if not VOSK_AVAILABLE:
        print("[Vosk] Vosk is not available - cannot load model")
        return None

    resolved = _resolve_vosk_language(language_code)
    if not resolved:
        print(f"[Vosk] No offline model available for '{language_code}'.")
        return None

    if resolved in _VOSK_MODELS:
        return _VOSK_MODELS[resolved]

    model_info = VOSK_MODEL_CATALOG.get(resolved)
    if not model_info:
        print(f"[Vosk] No catalog entry for '{resolved}'.")
        return None

    model_name = model_info["name"]

    # Discover model path if not cached yet
    model_path = _VOSK_MODEL_PATHS.get(resolved)
    if not model_path:
        possible_paths = [
            os.path.join("models", model_name),
            model_name,
            os.path.join(os.getcwd(), "models", model_name),
        ]
        for path in possible_paths:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path):
                model_path = abs_path
                _VOSK_MODEL_PATHS[resolved] = abs_path
                break

    if not model_path:
        print(f"[Vosk] Model not found locally, downloading {model_name}...")
        model_path = download_vosk_model(resolved)
        if model_path:
            _VOSK_MODEL_PATHS[resolved] = os.path.abspath(model_path)

    if not model_path:
        print(f"[Vosk] Failed to obtain model for '{resolved}'")
        return None

    # Instantiate and cache the model
    try:
        print(f"[Vosk] Loading model '{model_name}' from {model_path}...")
        from vosk import Model
        model_instance = Model(model_path)
        _VOSK_MODELS[resolved] = model_instance
        return model_instance
    except Exception as e:
        print(f"[Vosk] Error loading model '{model_name}': {e}")
        return None


# ---------------------------------------------------------------------------
# Backwards compatibility for previous Whisper-based code paths
# ---------------------------------------------------------------------------
WHISPER_AVAILABLE = VOSK_AVAILABLE


def get_whisper_model():
    """Alias for get_vosk_model (legacy compatibility)."""
    return get_vosk_model()


def load_whisper_model(language_code="hi"):
    """Alias for load_vosk_model (legacy compatibility)."""
    return load_vosk_model(language_code)


# Supported languages for ASR (source languages) - shown in native script
LANGUAGES = {
    "hi": "हिन्दी",
    "en": "English", 
    "bn": "বাংলা",
    "ta": "தமிழ்",
    "te": "తెలుగు",
    "mr": "मराठी",
    "gu": "ગુજરાતી",
    "kn": "ಕನ್ನಡ",
    "ml": "മലയാളം",
    "pa": "ਪੰਜਾਬੀ",
    "or": "ଓଡ଼ିଆ",
    "as": "অসমীয়া",
    "ur": "اردو",
}

# All languages supported for translation (IndicTrans2 supports all 22 scheduled Indian languages)
# Shown in native script
TRANSLATION_LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी",
    "bn": "বাংলা",
    "ta": "தமிழ்",
    "te": "తెలుగు",
    "mr": "मराठी",
    "gu": "ગુજરાતી",
    "kn": "ಕನ್ನಡ",
    "ml": "മലയാളം",
    "pa": "ਪੰਜਾਬੀ",
    "or": "ଓଡ଼ିଆ",
    "as": "অসমীয়া",
    "ur": "اردو",
    "ne": "नेपाली",
    "sa": "संस्कृतम्",
    "kok": "कोंकणी",
    "mai": "मैथिली",
    "doi": "डोगरी",
    "sat": "Santali (संताली)",
    "ks": "کٲشُر",
    "mni": "মৈতৈলোন্",
    "sd": "سنڌي",
    "brx": "बर'",
}

# Reverie API supported languages (subset of full translation languages)
# Shown in native script
REVERIE_LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी",
    "bn": "বাংলা",
    "ta": "தமிழ்",
    "te": "తెలుగు",
    "mr": "मराठी",
    "gu": "ગુજરાતી",
    "kn": "ಕನ್ನಡ",
    "ml": "മലയാളം",
    "pa": "ਪੰਜਾਬੀ",
    "or": "ଓଡ଼ିଆ",
    "as": "অসমীয়া",
    "ur": "اردو",
    "ne": "नेपाली",
    "kok": "कोंकणी",
    "mai": "मैथिली",
}

# ============================================================================
# SENTENCE TERMINATORS FOR ALL SUPPORTED LANGUAGES
# Used to detect sentence boundaries in translation
# ============================================================================

# Full stop / Period equivalents by language
SENTENCE_TERMINATORS = {
    # Full stops (end of sentence)
    "en": ['.', '!', '?'],                    # English
    "hi": ['।', '॥', '.', '!', '?'],          # Hindi - Devanagari Danda & Double Danda
    "bn": ['।', '॥', '.', '!', '?'],          # Bengali - uses Danda
    "ta": ['।', '.', '!', '?'],               # Tamil
    "te": ['।', '.', '!', '?'],               # Telugu
    "mr": ['।', '॥', '.', '!', '?'],          # Marathi - Devanagari
    "gu": ['।', '॥', '.', '!', '?'],          # Gujarati - uses Danda
    "kn": ['।', '.', '!', '?'],               # Kannada
    "ml": ['।', '.', '!', '?'],               # Malayalam
    "pa": ['।', '॥', '.', '!', '?'],          # Punjabi (Gurmukhi)
    "or": ['।', '॥', '.', '!', '?'],          # Odia - uses Danda
    "as": ['।', '॥', '.', '!', '?'],          # Assamese - uses Bengali script
    "ur": ['۔', '؟', '!', '.'],               # Urdu - Arabic full stop
    "ne": ['।', '॥', '.', '!', '?'],          # Nepali - Devanagari
    "kok": ['।', '॥', '.', '!', '?'],         # Konkani - Devanagari
    "mai": ['।', '॥', '.', '!', '?'],         # Maithili - Devanagari
    "sa": ['।', '॥', '.', '!', '?'],          # Sanskrit - Devanagari
    "doi": ['।', '॥', '.', '!', '?'],         # Dogri
    "sat": ['।', '.', '!', '?'],              # Santali
    "ks": ['۔', '؟', '!', '.'],               # Kashmiri
    "mni": ['।', '.', '!', '?'],              # Manipuri
    "sd": ['۔', '؟', '!', '.'],               # Sindhi - Arabic script
    "brx": ['।', '.', '!', '?'],              # Bodo - Devanagari
}

# Clause terminators (partial sentence, comma-like pauses)
CLAUSE_TERMINATORS = {
    "en": [',', ';', ':', '-'],
    "hi": [',', '॰', ';', ':'],               # Hindi comma, abbreviation mark
    "bn": [',', ';', ':'],
    "ta": [',', ';', ':'],
    "te": [',', ';', ':'],
    "mr": [',', ';', ':'],
    "gu": [',', ';', ':'],
    "kn": [',', ';', ':'],
    "ml": [',', ';', ':'],
    "pa": [',', ';', ':'],
    "or": [',', ';', ':'],
    "as": [',', ';', ':'],
    "ur": ['،', '؛', ':'],                    # Urdu comma, semicolon
    "ne": [',', ';', ':'],
    "kok": [',', ';', ':'],
    "mai": [',', ';', ':'],
    "sa": [',', ';', ':'],
    "doi": [',', ';', ':'],
    "sat": [',', ';', ':'],
    "ks": ['،', '؛', ':'],
    "mni": [',', ';', ':'],
    "sd": ['،', '؛', ':'],
    "brx": [',', ';', ':'],
}

def is_sentence_complete(text, lang="en"):
    """Check if text ends with a sentence terminator for the given language"""
    if not text:
        return False
    text = text.strip()
    if not text:
        return False
    
    terminators = SENTENCE_TERMINATORS.get(lang, SENTENCE_TERMINATORS["en"])
    return text[-1] in terminators

def is_clause_complete(text, lang="en"):
    """Check if text ends with a clause terminator (comma, semicolon, etc.)"""
    if not text:
        return False
    text = text.strip()
    if not text:
        return False
    
    clause_terms = CLAUSE_TERMINATORS.get(lang, CLAUSE_TERMINATORS["en"])
    sentence_terms = SENTENCE_TERMINATORS.get(lang, SENTENCE_TERMINATORS["en"])
    return text[-1] in clause_terms or text[-1] in sentence_terms
