"""
================================================================================
                    CAPTION APP - PROJECT ARCHITECTURE & PIPELINE
================================================================================

┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACE                                  │
│                           (caption_app/main_window.py)                       │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  ┌──────────┐ ┌────────────┐ ┌─────────┐ ┌──────────┐ ┌──────────────┐ ││
│  │  │ 🌍 Lang  │ │ 🎙️ Title   │ │ 🔊 Src  │ │ 🗣️ Lang  │ │ ⚙️ Settings │ ││
│  │  │ Selector │ │            │ │ Combo   │ │ Combo    │ │   ❌ Close   │ ││
│  │  └──────────┘ └────────────┘ └─────────┘ └──────────┘ └──────────────┘ ││
│  │  ┌─────────────────────────────────────────────────────────────────────┐││
│  │  │ 📝 Translate ☑️  │  🌐 To: [Language ▼]  │  ☑️ Show Original       │││
│  │  └─────────────────────────────────────────────────────────────────────┘││
│  │  ┌─────────────────────────────────────────────────────────────────────┐││
│  │  │                                                                     │││
│  │  │               CAPTION DISPLAY AREA (Scrollable)                     │││
│  │  │         Shows: Original Text + Translated Text                      │││
│  │  │                                                                     │││
│  │  └─────────────────────────────────────────────────────────────────────┘││
│  │  ┌────────┐ ┌───────────────┐ ┌───────┐ ┌──────┐ ┌──────┐ ┌──────────┐ ││
│  │  │▶ Start │ │ 🔆 Opacity ─○─│ │ Clear │ │ Copy │ │ -/+  │ │ 🌍 Lang  │ ││
│  │  └────────┘ └───────────────┘ └───────┘ └──────┘ └──────┘ └──────────┘ ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      │ User clicks "Start"
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            AUDIO CAPTURE                                     │
│                           (caption_app/audio.py)                             │
│                                                                              │
│   ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐       │
│   │   🎤 Microphone │     │  🔊 System Audio │     │  🎤+🔊 Both     │       │
│   │   (sounddevice) │     │  (Stereo Mix/   │     │  (Mixed input)  │       │
│   │                 │     │   VB-Cable)     │     │                 │       │
│   └────────┬────────┘     └────────┬────────┘     └────────┬────────┘       │
│            │                       │                       │                 │
│            └───────────────────────┼───────────────────────┘                 │
│                                    │                                         │
│                                    ▼                                         │
│                    ┌───────────────────────────────┐                         │
│                    │   Audio Stream (16kHz, mono)  │                         │
│                    │   Chunked into ~100ms frames  │                         │
│                    └───────────────┬───────────────┘                         │
│                                    │                                         │
│                                    ▼                                         │
│                    ┌───────────────────────────────┐                         │
│                    │   Voice Activity Detection    │                         │
│                    │   (webrtcvad or energy-based) │                         │
│                    └───────────────┬───────────────┘                         │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     │
                                     │ Speech detected
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         SPEECH-TO-TEXT (STT)                                 │
│                        (caption_app/stt_workers.py)                          │
│                                                                              │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                      MODE SELECTION                                  │   │
│   │                                                                      │   │
│   │   ☐ Offline Mode                    ☑️ Online Mode (Default)         │   │
│   │   ┌─────────────────────┐           ┌─────────────────────┐         │   │
│   │   │   🔇 Whisper        │           │   🌐 Reverie STT    │         │   │
│   │   │   (faster-whisper)  │           │   (WebSocket API)   │         │   │
│   │   │   Local processing  │           │   Cloud processing  │         │   │
│   │   │   ~13 languages     │           │   ~13 languages     │         │   │
│   │   └─────────────────────┘           └─────────────────────┘         │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                                    ▼                                         │
│              ┌─────────────────────────────────────────┐                     │
│              │  Transcribed Text (Source Language)     │                     │
│              │  Example: "नमस्ते, आप कैसे हैं?"          │                     │
│              └─────────────────────┬───────────────────┘                     │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     │
                                     │ If translation enabled
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TRANSLATION                                        │
│                       (caption_app/translation.py)                           │
│                                                                              │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                     Reverie Translation API                          │   │
│   │                   (REST API - translate endpoint)                    │   │
│   │                                                                      │   │
│   │   Source: Hindi (hi)  ──────────────►  Target: English (en)         │   │
│   │   "नमस्ते, आप कैसे हैं?"                "Hello, how are you?"          │   │
│   │                                                                      │   │
│   │   Supports 22 Scheduled Indian Languages:                           │   │
│   │   hi, en, bn, ta, te, mr, gu, kn, ml, pa, or, as, ur, ne,          │   │
│   │   sa, kok, mai, doi, sat, ks, mni, sd, brx                          │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                                    ▼                                         │
│              ┌─────────────────────────────────────────┐                     │
│              │  Translated Text (Target Language)      │                     │
│              │  Example: "Hello, how are you?"         │                     │
│              └─────────────────────┬───────────────────┘                     │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     │
                                     │ Display results
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CAPTION DISPLAY                                     │
│                        (main_window.py - display area)                       │
│                                                                              │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  ☑️ Show Original ON:                                                │   │
│   │  ┌─────────────────────────────────────────────────────────────────┐│   │
│   │  │  नमस्ते, आप कैसे हैं?                              (Original)    ││   │
│   │  │  Hello, how are you?                              (Translated)  ││   │
│   │  └─────────────────────────────────────────────────────────────────┘│   │
│   │                                                                      │   │
│   │  ☐ Show Original OFF:                                               │   │
│   │  ┌─────────────────────────────────────────────────────────────────┐│   │
│   │  │  Hello, how are you?                              (Translation) ││   │
│   │  └─────────────────────────────────────────────────────────────────┘│   │
│   └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘


================================================================================
                              FILE STRUCTURE
================================================================================

Caption Project/
│
├── main.py                      # Entry point - launches the app
│
├── caption_app/                 # Main application package
│   ├── __init__.py             # Package init, imports MainWindow
│   ├── constants.py            # Languages, terminators, Whisper loading
│   ├── config.py               # Config loading (API keys, settings)
│   ├── main_window.py          # Main UI window (PyQt5)
│   ├── audio.py                # Audio capture (sounddevice)
│   ├── stt_workers.py          # STT workers (Reverie WebSocket, Whisper)
│   ├── translation.py          # Translation worker (Reverie REST API)
│   └── dialogs.py              # Settings dialog
│
├── config.json                  # User configuration (API keys) - NOT in git
├── config.example.json          # Example config template
│
├── build_simple.py             # Build script for executable
├── pipeline.py                 # Development pipeline script
│
└── dist/                       # Built executable output
    └── CaptionApp/
        ├── CaptionApp.exe      # The executable
        └── _internal/          # Bundled dependencies


================================================================================
                              DATA FLOW
================================================================================

┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Audio In   │───►│   STT API    │───►│  Translate   │───►│   Display    │
│              │    │              │    │     API      │    │              │
│  Microphone  │    │   Reverie    │    │   Reverie    │    │   PyQt5      │
│  or System   │    │  WebSocket   │    │    REST      │    │   Labels     │
│   Audio      │    │   Streaming  │    │              │    │              │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
     16kHz              Real-time           Sentence           Styled text
     Mono               partial +           batched            with colors
     PCM                final text          requests


================================================================================
                           API CONNECTIONS
================================================================================

1. REVERIE STT (Speech-to-Text) - WebSocket
   ─────────────────────────────────────────
   Endpoint: wss://revapi.reverieinc.com/stream
   Protocol: WebSocket with binary audio frames
   Auth: API Key + App ID in connection params
   
   Flow:
   ┌─────────┐  Audio chunks   ┌─────────┐  Transcripts  ┌─────────┐
   │  App    │ ───────────────►│ Reverie │ ─────────────►│  App    │
   │         │   (binary)      │   STT   │   (JSON)      │         │
   └─────────┘                 └─────────┘               └─────────┘


2. REVERIE Translation - REST API
   ─────────────────────────────────────────
   Endpoint: https://revapi.reverieinc.com/translate
   Method: POST
   Auth: REV-API-KEY + REV-APP-ID headers
   
   Request:
   {
     "data": ["Text to translate"],
     "src": "hi",
     "tgt": "en"
   }
   
   Response:
   {
     "result": ["Translated text"]
   }


================================================================================
                         THREADING MODEL
================================================================================

┌─────────────────────────────────────────────────────────────────────────────┐
│                           MAIN THREAD (UI)                                   │
│                         PyQt5 Event Loop                                     │
│  - User interactions                                                         │
│  - Display updates                                                           │
│  - Signal/Slot connections                                                   │
└─────────────────────────────────────────────────────────────────────────────┘
         │                    │                    │
         │ Signals            │ Signals            │ Signals
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  Audio Thread   │  │   STT Thread    │  │ Translation     │
│  (QThread)      │  │   (QThread)     │  │ Thread (QThread)│
│                 │  │                 │  │                 │
│ - Captures audio│  │ - WebSocket conn│  │ - REST API calls│
│ - VAD detection │  │ - Send audio    │  │ - Batch process │
│ - Emits chunks  │  │ - Receive text  │  │ - Queue based   │
└─────────────────┘  └─────────────────┘  └─────────────────┘


================================================================================
                     INTERFACE LANGUAGE SYSTEM
================================================================================

22 Languages Supported for UI:
┌─────────────────────────────────────────────────────────────────────────────┐
│  en: English    │  hi: हिन्दी      │  bn: বাংলা      │  ta: தமிழ்        │
│  te: తెలుగు     │  mr: मराठी       │  gu: ગુજરાતી    │  kn: ಕನ್ನಡ       │
│  ml: മലയാളം     │  pa: ਪੰਜਾਬੀ      │  or: ଓଡ଼ିଆ       │  as: অসমীয়া     │
│  ur: اردو       │  ne: नेपाली      │  sa: संस्कृतम्   │  kok: कोंकणी     │
│  mai: मैथिली    │  doi: डोगरी      │  sat: ᱥᱟᱱᱛᱟᱲᱤ   │  ks: کٲشُر       │
│  mni: মৈতৈলোন্  │  sd: سنڌي        │  brx: बर'       │                   │
└─────────────────────────────────────────────────────────────────────────────┘

UI Elements Translated:
- Title, Buttons (Start/Stop, Clear, Copy)
- Checkboxes (Translate, Show Original, Offline)
- Labels (Opacity, System Audio, Auto)
- Status messages (Ready, Recording, Connected)


================================================================================
                           CONFIG STRUCTURE
================================================================================

config.json:
{
  "reverie_api_key": "your-api-key-here",
  "reverie_app_id": "your-app-id-here",
  "show_original_text": true,
  "interface_language": "en",
  "caption_settings": {
    "font_family": "Segoe UI",
    "font_size": 18,
    "text_color": "#FFFFFF",
    "bg_color": "#000000",
    "bg_opacity": 0.7
  }
}


================================================================================
"""

print(__doc__)
