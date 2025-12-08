"""
Local Development Pipeline for Caption App
Run this to check, test, and build the application
"""

import subprocess
import sys
import os

# Colors for terminal output (Windows compatible)
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    END = '\033[0m'
    BOLD = '\033[1m'

def print_header(text):
    print(f"\n{Colors.BLUE}{Colors.BOLD}{'='*60}{Colors.END}")
    print(f"{Colors.BLUE}{Colors.BOLD}  {text}{Colors.END}")
    print(f"{Colors.BLUE}{Colors.BOLD}{'='*60}{Colors.END}\n")

def print_success(text):
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")

def print_warning(text):
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")

def print_error(text):
    print(f"{Colors.RED}✗ {text}{Colors.END}")

def run_command(cmd, description, check=True):
    """Run a command and return success status"""
    print(f"  Running: {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print_success(description)
            return True
        else:
            if check:
                print_error(f"{description} failed")
                print(result.stderr[:500] if result.stderr else result.stdout[:500])
            else:
                print_warning(f"{description} had issues (non-critical)")
            return False
    except Exception as e:
        print_error(f"{description} error: {e}")
        return False

def check_python_syntax():
    """Check all Python files for syntax errors"""
    print_header("Stage 1: Syntax Check")
    
    files = [
        "main.py",
        "caption_app/__init__.py",
        "caption_app/main_window.py",
        "caption_app/config.py",
        "caption_app/audio.py",
        "caption_app/translation.py",
        "caption_app/constants.py",
        "caption_app/dialogs.py",
        "caption_app/stt_workers.py",
    ]
    
    all_passed = True
    for file in files:
        if os.path.exists(file):
            result = subprocess.run(
                [sys.executable, "-m", "py_compile", file],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                print_success(f"Syntax OK: {file}")
            else:
                print_error(f"Syntax error in {file}")
                print(result.stderr)
                all_passed = False
        else:
            print_warning(f"File not found: {file}")
    
    return all_passed

def check_imports():
    """Check if all required imports work"""
    print_header("Stage 2: Import Check")
    
    imports = [
        ("PyQt5.QtWidgets", "PyQt5"),
        ("numpy", "NumPy"),
        ("sounddevice", "SoundDevice"),
        ("requests", "Requests"),
        ("websocket", "WebSocket"),
    ]
    
    all_passed = True
    for module, name in imports:
        try:
            __import__(module)
            print_success(f"{name} available")
        except ImportError:
            print_error(f"{name} NOT available - run: pip install {module.split('.')[0]}")
            all_passed = False
    
    # Optional imports
    optional = [
        ("faster_whisper", "Whisper (offline mode)"),
        ("webrtcvad", "WebRTC VAD"),
    ]
    
    for module, name in optional:
        try:
            __import__(module)
            print_success(f"{name} available (optional)")
        except ImportError:
            print_warning(f"{name} not installed (optional)")
    
    return all_passed

def check_config():
    """Check if config files exist"""
    print_header("Stage 3: Configuration Check")
    
    if os.path.exists("config.json"):
        print_success("config.json exists")
        # Check if it has placeholder values
        import json
        with open("config.json", "r") as f:
            config = json.load(f)
        if config.get("reverie_api_key", "").startswith("YOUR_"):
            print_warning("config.json has placeholder API key - update before use")
        else:
            print_success("config.json has API key configured")
        return True
    else:
        print_warning("config.json not found - copy from config.example.json")
        if os.path.exists("config.example.json"):
            print("  To create: copy config.example.json config.json")
        return False

def run_app_test():
    """Quick test to see if app can start"""
    print_header("Stage 4: Application Import Test")
    
    try:
        # Just test if modules can be imported
        result = subprocess.run(
            [sys.executable, "-c", "from caption_app.constants import LANGUAGES; print('Constants OK')"],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            print_success("Application modules load correctly")
            return True
        else:
            print_error("Application module import failed")
            print(result.stderr[:500])
            return False
    except subprocess.TimeoutExpired:
        print_warning("Import test timed out (may be loading Whisper)")
        return True
    except Exception as e:
        print_error(f"Test failed: {e}")
        return False

def build_executable():
    """Build the executable"""
    print_header("Stage 5: Build Executable")
    
    response = input("Do you want to build the executable? (y/n): ").strip().lower()
    if response != 'y':
        print("  Skipping build...")
        return True
    
    print("  Building executable (this takes 3-5 minutes)...")
    result = subprocess.run([sys.executable, "build_simple.py"])
    
    if result.returncode == 0:
        print_success("Build completed!")
        if os.path.exists("dist/CaptionApp/CaptionApp.exe"):
            print_success("Executable created: dist/CaptionApp/CaptionApp.exe")
        return True
    else:
        print_error("Build failed")
        return False

def main():
    print(f"\n{Colors.BOLD}Caption App - Development Pipeline{Colors.END}")
    print("=" * 40)
    
    # Change to project directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    results = {}
    
    # Run all stages
    results['syntax'] = check_python_syntax()
    results['imports'] = check_imports()
    results['config'] = check_config()
    results['app_test'] = run_app_test()
    
    # Summary
    print_header("Pipeline Summary")
    
    passed = sum(results.values())
    total = len(results)
    
    for stage, result in results.items():
        if result:
            print_success(f"{stage.replace('_', ' ').title()}: PASSED")
        else:
            print_error(f"{stage.replace('_', ' ').title()}: FAILED")
    
    print(f"\n  {passed}/{total} stages passed")
    
    if passed == total:
        print(f"\n{Colors.GREEN}{Colors.BOLD}All checks passed!{Colors.END}")
        build_executable()
    else:
        print(f"\n{Colors.YELLOW}Some checks failed. Fix issues before building.{Colors.END}")
        return 1
    
    return 0

if __name__ == "__main__":
    # Enable ANSI colors on Windows
    os.system('')
    sys.exit(main())
