"""
Simple build script for Caption App executable
Builds WITHOUT Whisper/offline mode to avoid DLL conflicts
"""

import subprocess
import sys
import os

# Change to project directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("Building Caption App Executable")
print("(Online mode only - uses Reverie API)")
print("=" * 50)

# Simple PyInstaller command - WITHOUT whisper/ctranslate2
cmd = [
    sys.executable, "-m", "PyInstaller",
    "--name=CaptionApp",
    "--onedir",
    "--windowed",
    "--noconfirm",
    "--clean",
    
    # Core hidden imports
    "--hidden-import=PyQt5.sip",
    "--hidden-import=numpy.core._methods",
    "--hidden-import=numpy.lib.format", 
    "--hidden-import=websocket",
    "--hidden-import=websocket._core",
    "--hidden-import=websocket._abnf", 
    "--hidden-import=certifi",
    
    # VAD
    "--hidden-import=webrtcvad",
    "--hidden-import=webrtcvad_wheels",
    
    # EXCLUDE problematic packages
    "--exclude-module=faster_whisper",
    "--exclude-module=ctranslate2",
    "--exclude-module=torch",
    "--exclude-module=torchaudio",
    "--exclude-module=torchvision",
    "--exclude-module=transformers",
    "--exclude-module=huggingface_hub",
    "--exclude-module=tokenizers",
    "--exclude-module=matplotlib",
    "--exclude-module=scipy",
    "--exclude-module=pandas",
    "--exclude-module=PIL",
    "--exclude-module=cv2",
    "--exclude-module=IPython",
    "--exclude-module=jupyter",
    
    # Add config
    "--add-data=config.example.json;.",
    
    "main.py"
]

print("\nRunning PyInstaller (this takes 3-5 minutes)...\n")
result = subprocess.run(cmd)

if result.returncode == 0:
    print("\n" + "=" * 50)
    print("SUCCESS! Executable created at:")
    print("  dist\\CaptionApp\\CaptionApp.exe")
    print("=" * 50)
    
    # Copy config template
    dist_config = os.path.join("dist", "CaptionApp", "config.json")
    if not os.path.exists(dist_config):
        with open(dist_config, 'w') as f:
            f.write('''{
  "reverie_api_key": "YOUR_API_KEY_HERE",
  "reverie_app_id": "YOUR_APP_ID_HERE", 
  "show_original_text": true,
  "interface_language": "en"
}''')
        print("Created config.json template")
    
    print("\nNOTE: This build uses ONLINE mode only (Reverie API)")
    print("Offline/Whisper mode is not included due to size constraints.")
else:
    print(f"\nBuild failed with code {result.returncode}")
