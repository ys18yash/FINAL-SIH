"""
Build script to create standalone executable for Caption App
Run this script to generate the .exe file
"""

import subprocess
import sys
import os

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
        "--onedir",  # Create a directory with exe and dependencies (faster startup than onefile)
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
        
        # Add data files
        "--add-data=config.example.json;.",
        "--add-data=README.md;.",
        
        # Collect all submodules for these packages
        "--collect-all=sounddevice",
        "--collect-all=numpy",
        
        # Main script
        "main.py"
    ]
    
    # Check if faster-whisper is available and add it
    try:
        import faster_whisper
        cmd.insert(-1, "--hidden-import=faster_whisper")
        cmd.insert(-1, "--hidden-import=ctranslate2")
        cmd.insert(-1, "--collect-all=faster_whisper")
        cmd.insert(-1, "--collect-all=ctranslate2")
        print("✓ Including Whisper support (offline mode)")
    except ImportError:
        print("ℹ Whisper not installed - offline mode won't be available")
    
    # Check if webrtcvad is available
    try:
        import webrtcvad
        cmd.insert(-1, "--hidden-import=webrtcvad")
        print("✓ Including webrtcvad")
    except ImportError:
        try:
            import webrtcvad_wheels
            cmd.insert(-1, "--hidden-import=webrtcvad_wheels")
            print("✓ Including webrtcvad-wheels")
        except ImportError:
            print("ℹ webrtcvad not installed - using energy-based VAD")
    
    print("\nRunning PyInstaller...")
    print("This may take several minutes...\n")
    
    try:
        subprocess.check_call(cmd)
        print("\n" + "="*60)
        print("✓ BUILD SUCCESSFUL!")
        print("="*60)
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

def create_config_template():
    """Create a config template in the dist folder"""
    dist_path = os.path.join("dist", "CaptionApp")
    if os.path.exists(dist_path):
        config_path = os.path.join(dist_path, "config.json")
        if not os.path.exists(config_path):
            config_content = '''{
  "reverie_api_key": "YOUR_API_KEY_HERE",
  "reverie_app_id": "YOUR_APP_ID_HERE",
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
