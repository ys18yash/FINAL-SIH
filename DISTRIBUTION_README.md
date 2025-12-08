# Caption App - Quick Start Guide

## For Users (No Python Required!)

### First Time Setup

1. **Extract** the CaptionApp folder to your desired location
2. **Create API Keys** (one-time setup):

   - Go to [Reverie Language Technologies](https://reverieinc.com/) and sign up
   - Get your API Key and App ID

3. **Configure the App**:

   - Open `config.json` in the CaptionApp folder with Notepad
   - Replace `YOUR_API_KEY_HERE` with your actual API key
   - Replace `YOUR_APP_ID_HERE` with your actual App ID
   - Save the file

4. **Run the App**:
   - Double-click `CaptionApp.exe`
   - The caption overlay will appear!

### Using the App

- **🔊 System Audio**: Captures audio from your computer (videos, calls, etc.)
- **🎤 Microphone**: Captures your voice
- **🌐 Language**: Select the language being spoken
- **📝 Translate**: Enable real-time translation to another language
- **⚙️ Settings**: Customize font, colors, and more
- **🔆 Opacity**: Adjust the overlay transparency
- **+/-**: Zoom the interface larger/smaller

### Enabling System Audio Capture (Windows)

To capture system audio (from videos, meetings, etc.):

1. Right-click the 🔊 speaker icon in your taskbar
2. Click "Sounds" → "Recording" tab
3. Right-click empty space → "Show Disabled Devices"
4. Find "Stereo Mix" → Right-click → "Enable"
5. Restart Caption App

If Stereo Mix isn't available, install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free).

### Troubleshooting

**App won't start?**

- Make sure you have `config.json` with valid API keys
- Try running as Administrator

**No audio detected?**

- Check your microphone permissions in Windows Settings
- Make sure the correct audio device is selected

**Translation not working?**

- Check your internet connection
- Verify your API keys are correct in config.json

**Can't see Ol Chiki/special scripts?**

- Install [Noto fonts](https://fonts.google.com/noto) for full language support

---

## For Developers

### Building the Executable

1. Install Python 3.8+ from [python.org](https://python.org)
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `BUILD.bat` or `python build_exe.py`
4. Find the output in `dist/CaptionApp/`

### Project Structure

```
CaptionApp/
├── CaptionApp.exe      # Main executable
├── config.json         # User configuration (API keys)
├── README.md           # This file
└── [other dependencies]
```

### Requirements for Building

- Python 3.8-3.11 (3.12 may have compatibility issues)
- Windows 10/11
- ~2GB disk space for the build

---

## Support

For issues or questions, contact the developer or check the project repository.

**Supported Languages**: Hindi, English, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Assamese, Urdu, Nepali, Sanskrit, Konkani, Maithili, Dogri, Santali, Kashmiri, Manipuri, Sindhi, Bodo
