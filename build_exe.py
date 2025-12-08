"""
Build script to create standalone executable for Caption App
Run this script to generate the .exe file
"""

import subprocess
import sys
import os
import shutil

def install_pyinstaller():
    """Install PyInstaller if not present"""
    try:
        import PyInstaller
        print("✓ PyInstaller is already installed")
    except ImportError:
        print("Installing PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
        print("✓ PyInstaller installed")

def build_exe():
    """Build the executable"""
    print("\n" + "="*60)
    print("Building Caption App Executable")
    print("="*60 + "\n")
    
    # PyInstaller command
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name=CaptionApp",
        "--onedir",  # Create a directory with exe and dependencies
        "--windowed",  # No console window
        "--icon=NONE",  # No icon (you can add one later)
        "--noconfirm",  # Overwrite without asking
        
        # Hidden imports that PyInstaller might miss
        "--hidden-import=PyQt5",
        "--hidden-import=PyQt5.QtCore",
        "--hidden-import=PyQt5.QtGui",
        "--hidden-import=PyQt5.QtWidgets",
        "--hidden-import=numpy",
        "--hidden-import=sounddevice",
        "--hidden-import=requests",
        "--hidden-import=websocket",
        "--hidden-import=json",
        "--hidden-import=threading",
        "--hidden-import=queue",
        "--hidden-import=wave",
        "--hidden-import=struct",
        "--hidden-import=nltk",
        "--hidden-import=nltk.corpus",
        "--hidden-import=nltk.corpus.wordnet",
        "--hidden-import=spacy",
        "--hidden-import=groq",
        "--hidden-import=joblib",
        "--hidden-import=sklearn",
        "--hidden-import=mediapipe",
        "--hidden-import=cv2",
        
        # Collect all submodules for these packages
        "--collect-all=sounddevice",
        "--collect-all=numpy",
        "--collect-all=vosk",
        "--collect-all=mediapipe",
        "--collect-all=cv2",
        "--collect-all=nltk",
        "--collect-all=sklearn",
        
        # Add data files
        "--add-data=config.example.json;.",
        "--add-data=README.md;.",
        "--add-data=caption_app;caption_app",
        
        # Main script
        "main.py"
    ]
    
    # Check for Vosk
    try:
        import vosk
        cmd.insert(-1, "--hidden-import=vosk")
        print("✓ Including Vosk support (offline STT)")
    except ImportError:
        print("ℹ Vosk not installed")
    
    # Check for SpeechBrain
    try:
        import speechbrain
        cmd.insert(-1, "--hidden-import=speechbrain")
        cmd.insert(-1, "--collect-all=speechbrain")
        print("✓ Including SpeechBrain (language detection)")
    except ImportError:
        print("ℹ SpeechBrain not installed")
    
    # Check for IndicTrans
    try:
        import transformers
        cmd.insert(-1, "--hidden-import=transformers")
        cmd.insert(-1, "--collect-all=transformers")
        print("✓ Including Transformers (translation)")
    except ImportError:
        print("ℹ Transformers not installed")
    
    print("\nRunning PyInstaller...")
    print("This may take several minutes...\n")
    
    try:
        subprocess.check_call(cmd)
        print("\n" + "="*60)
        print("✓ BUILD SUCCESSFUL!")
        print("="*60)
        
        # Copy additional data folders
        copy_data_folders()
        
        print(f"\nExecutable location:")
        print(f"  dist/CaptionApp/CaptionApp.exe")
        print(f"\nTo distribute:")
        print(f"  1. Copy the entire 'dist/CaptionApp' folder")
        print(f"  2. Users run 'CaptionApp.exe' from that folder")
        print(f"\nIMPORTANT: Users need to create config.json with their API keys!")
        print("="*60)
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Build failed with error: {e}")
        return False
    
    return True

def copy_data_folders():
    """Copy required data folders to dist"""
    dist_path = os.path.join("dist", "CaptionApp")
    
    # Folders to copy
    folders_to_copy = [
        ("models", "models"),  # Vosk models, SpeechBrain models
        ("sign-language-master", "sign-language-master"),  # ISL GIFs and letters
        ("Handwave-main/Training/Models", "Handwave-main/Training/Models"),  # Sign language ML models
    ]
    
    for src, dst in folders_to_copy:
        src_path = src
        dst_path = os.path.join(dist_path, dst)
        
        if os.path.exists(src_path):
            print(f"Copying {src} to dist...")
            if os.path.exists(dst_path):
                shutil.rmtree(dst_path)
            shutil.copytree(src_path, dst_path)
            print(f"✓ Copied {src}")
        else:
            print(f"ℹ {src} not found, skipping")

def create_config_template():
    """Create a config template in the dist folder"""
    dist_path = os.path.join("dist", "CaptionApp")
    if os.path.exists(dist_path):
        config_path = os.path.join(dist_path, "config.json")
        if not os.path.exists(config_path):
            config_content = '''{
  "reverie_api_key": "YOUR_API_KEY_HERE",
  "reverie_app_id": "YOUR_APP_ID_HERE",
  "groq_api_key": "YOUR_GROQ_API_KEY_HERE",
  "show_original_text": true,
  "interface_language": "en"
}'''
            with open(config_path, 'w') as f:
                f.write(config_content)
            print(f"✓ Created config.json template in dist/CaptionApp/")

if __name__ == "__main__":
    print("Caption App - Executable Builder")
    print("-" * 40)
    
    # Check we're in the right directory
    if not os.path.exists("main.py"):
        print("Error: main.py not found. Run this script from the project directory.")
        sys.exit(1)
    
    install_pyinstaller()
    
    if build_exe():
        create_config_template()
        print("\nDone! Check the 'dist/CaptionApp' folder.")
