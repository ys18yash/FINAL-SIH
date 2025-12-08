"""
Indian Sign Language (ISL) Display Module for Caption App
Converts text to ISL animations (GIFs) and letter images
Based on sign-language-master project
"""

import os
import logging
from typing import Optional, List, Tuple
from PyQt5.QtCore import QThread, pyqtSignal, QTimer, Qt, QSize
from PyQt5.QtGui import QMovie, QPixmap, QImage
from PyQt5.QtWidgets import QLabel, QWidget, QHBoxLayout, QVBoxLayout, QScrollArea, QFrame

logger = logging.getLogger(__name__)

# Path to ISL resources
ISL_BASE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'sign-language-master')
ISL_GIFS_PATH = os.path.join(ISL_BASE_PATH, 'ISL_Gifs')
ISL_LETTERS_PATH = os.path.join(ISL_BASE_PATH, 'letters')

# Check if ISL resources are available
ISL_AVAILABLE = os.path.exists(ISL_GIFS_PATH) and os.path.exists(ISL_LETTERS_PATH)

# List of available ISL GIF phrases (lowercase)
ISL_PHRASES = [
    'all the best', 'any questions', 'are you angry', 'are you busy', 'are you hungry', 
    'are you sick', 'be careful', 'can we meet tomorrow', 'did you book tickets', 
    'did you finish homework', 'do you go to office', 'do you have money',
    'do you want something to drink', 'do you want tea or coffee', 'do you watch TV', 
    'dont worry', 'flower is beautiful', 'good afternoon', 'good evening', 'good morning', 
    'good night', 'good question', 'had your lunch', 'happy journey',
    'hello what is your name', 'how many people are there in your family', 'i am a clerk', 
    'i am bore doing nothing', 'i am fine', 'i am sorry', 'i am thinking', 'i am tired', 
    'i dont understand anything', 'i go to a theatre', 'i love to shop',
    'i had to say something but i forgot', 'i have headache', 'i like pink colour', 
    'i live in nagpur', 'lets go for lunch', 'my mother is a homemaker',
    'my name is john', 'nice to meet you', 'no smoking please', 'open the door', 
    'please call an ambulance', 'please call me later', 'please clean the room', 
    'please give me your pen', 'please use dustbin dont throw garbage', 
    'please wait for sometime', 'shall I help you', 'shall we go together tommorow', 
    'sign language interpreter', 'sit down', 'stand up', 'take care', 'there was traffic jam', 
    'wait I am thinking', 'what are you doing', 'what is the problem', 'what is todays date', 
    'what is your age', 'what is your father do', 'what is your job',
    'what is your mobile number', 'what is your name', 'whats up', 'when is your interview', 
    'when we will go', 'where do you stay', 'where is the bathroom', 'where is the police station', 
    'you are wrong', 'address', 'agra', 'ahemdabad', 'all', 'april', 'assam', 'august', 
    'australia', 'badoda', 'banana', 'banaras', 'banglore', 'bihar', 'bridge', 'cat', 
    'chandigarh', 'chennai', 'christmas', 'church', 'clinic', 'coconut', 'crocodile', 'dasara',
    'deaf', 'december', 'deer', 'delhi', 'dollar', 'duck', 'febuary', 'friday', 'fruits', 
    'glass', 'grapes', 'gujrat', 'hello', 'hindu', 'hyderabad', 'india', 'january', 'jesus', 
    'job', 'july', 'karnataka', 'kerala', 'krishna', 'litre', 'mango', 'may', 'mile', 'monday', 
    'mumbai', 'museum', 'muslim', 'nagpur', 'october', 'orange', 'pakistan', 'pass', 
    'police station', 'post office', 'pune', 'punjab', 'rajasthan', 'ram', 'restaurant', 
    'saturday', 'september', 'shop', 'sleep', 'southafrica', 'story', 'sunday', 'tamil nadu', 
    'temperature', 'temple', 'thursday', 'toilet', 'tomato', 'town', 'tuesday', 'usa', 
    'village', 'voice', 'wednesday', 'weight'
]


class ISLConverter:
    """Converts text to ISL GIF/image paths"""
    
    def __init__(self):
        self.gifs_path = ISL_GIFS_PATH
        self.letters_path = ISL_LETTERS_PATH
        
        # Build a mapping of available files
        self._gif_map = {}
        self._letter_map = {}
        
        if ISL_AVAILABLE:
            self._build_file_maps()
    
    def _build_file_maps(self):
        """Build maps of available GIF and letter files"""
        # Map GIF files
        if os.path.exists(self.gifs_path):
            for f in os.listdir(self.gifs_path):
                if f.endswith('.gif'):
                    name = os.path.splitext(f)[0].lower()
                    self._gif_map[name] = os.path.join(self.gifs_path, f)
        
        # Map letter files
        if os.path.exists(self.letters_path):
            for f in os.listdir(self.letters_path):
                if f.endswith('.jpg'):
                    letter = os.path.splitext(f)[0].lower()
                    self._letter_map[letter] = os.path.join(self.letters_path, f)
        
        logger.info(f"ISL Converter: Found {len(self._gif_map)} GIFs, {len(self._letter_map)} letters")
    
    def get_isl_for_text(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Convert text to ISL representations
        
        Returns list of tuples: (type, path, display_text)
        - type: 'gif', 'letter', or 'space'
        - path: file path or None for space
        - display_text: the text this represents
        """
        if not ISL_AVAILABLE:
            return []
        
        text = text.lower().strip()
        results = []
        
        # First, try to find matching phrases
        remaining = text
        while remaining:
            found_phrase = False
            
            # Try to match longest phrase first
            for phrase in sorted(ISL_PHRASES, key=len, reverse=True):
                if remaining.startswith(phrase):
                    gif_path = self._gif_map.get(phrase)
                    if gif_path and os.path.exists(gif_path):
                        results.append(('gif', gif_path, phrase))
                        remaining = remaining[len(phrase):].lstrip()
                        found_phrase = True
                        break
            
            if not found_phrase:
                # No phrase match, try single word or letter
                words = remaining.split(None, 1)
                if words:
                    word = words[0]
                    # Check if word has a GIF
                    gif_path = self._gif_map.get(word)
                    if gif_path and os.path.exists(gif_path):
                        results.append(('gif', gif_path, word))
                    else:
                        # Convert word to individual letters
                        for char in word:
                            if char.isalpha():
                                letter_path = self._letter_map.get(char)
                                if letter_path and os.path.exists(letter_path):
                                    results.append(('letter', letter_path, char))
                        # Add space after word
                        results.append(('space', None, ' '))
                    
                    remaining = words[1] if len(words) > 1 else ''
                else:
                    break
        
        return results


class ISLDisplayWidget(QFrame):
    """Widget to display ISL animations and letters"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.converter = ISLConverter()
        self.current_items = []  # List of (type, path, widget) for cleanup
        self.display_queue = []  # Queue of items to display
        self.current_index = 0
        self.display_timer = QTimer()
        self.display_timer.timeout.connect(self._show_next_item)
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Setup the ISL display UI"""
        self.setObjectName("isl_display")
        # ACCESSIBILITY: Consistent slate-gray palette matching main UI
        self.setStyleSheet("""
            #isl_display {
                background-color: rgba(30, 36, 48, 0.96);
                border: 1px solid #4a5568;
                border-radius: 10px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        
        # Header label
        # ACCESSIBILITY: Consistent muted slate-blue color
        self.header_label = QLabel("🤟 Indian Sign Language")
        self.header_label.setStyleSheet("""
            color: #a0b4c8;
            font-size: 16px;
            font-weight: bold;
        """)
        self.header_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.header_label)
        
        # Text being converted
        # ACCESSIBILITY: Clear, readable text color
        self.text_label = QLabel("")
        self.text_label.setStyleSheet("""
            color: #e2e8f0;
            font-size: 14px;
            padding: 4px;
        """)
        self.text_label.setAlignment(Qt.AlignCenter)
        self.text_label.setWordWrap(True)
        layout.addWidget(self.text_label)
        
        # Main display area for GIF/images - larger size for better visibility
        # ACCESSIBILITY: Clean background matching palette
        self.display_area = QLabel()
        self.display_area.setAlignment(Qt.AlignCenter)
        self.display_area.setMinimumSize(400, 320)
        self.display_area.setStyleSheet("""
            background-color: rgba(45, 55, 72, 0.9);
            border: 1px solid #4a5568;
            border-radius: 8px;
            padding: 2px;
        """)
        layout.addWidget(self.display_area)
        
        # Current item label (shows what's being displayed) - larger font
        # ACCESSIBILITY: Uses accent color for visibility
        self.current_label = QLabel("")
        self.current_label.setStyleSheet("""
            color: #4a6fa5;
            font-size: 20px;
            font-weight: bold;
        """)
        self.current_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.current_label)
        
        # Movie object for GIF animation
        self.movie = None
    
    def display_text(self, text: str):
        """Convert and display text as ISL"""
        print(f"[ISL Display] Received text: '{text}'")
        self.stop_display()
        
        self.text_label.setText(f'"{text}"')
        
        # Get ISL representations
        self.display_queue = self.converter.get_isl_for_text(text)
        self.current_index = 0
        
        print(f"[ISL Display] Queue has {len(self.display_queue)} items")
        for i, (t, p, d) in enumerate(self.display_queue[:5]):  # Show first 5
            print(f"  [{i}] {t}: {d} -> {p}")
        
        if self.display_queue:
            self._show_next_item()
        else:
            self.current_label.setText("No ISL available")
            self.display_area.clear()
    
    def _show_next_item(self):
        """Show the next item in the queue"""
        if self.current_index >= len(self.display_queue):
            # Finished showing all items - stop (don't repeat)
            self.display_timer.stop()
            return
        
        item_type, path, display_text = self.display_queue[self.current_index]
        
        if item_type == 'space':
            # Skip spaces, just move to next
            self.current_index += 1
            self.display_timer.start(25)
            return
        
        self.current_label.setText(display_text.upper())
        
        if item_type == 'gif':
            self._show_gif(path)
        elif item_type == 'letter':
            self._show_letter(path)
        
        self.current_index += 1
    
    def _show_gif(self, path: str):
        """Display a GIF animation"""
        print(f"[ISL Display] Showing GIF: {path}")
        if self.movie:
            self.movie.stop()
        
        self.movie = QMovie(path)
        
        # Use larger size for better visibility
        display_size = self.display_area.size()
        if display_size.width() < 100 or display_size.height() < 100:
            display_size = QSize(500, 400)
        
        # Scale to 98% of display area for maximum size
        self.movie.setScaledSize(display_size * 0.98)
        self.display_area.setMovie(self.movie)
        self.movie.start()
        
        print(f"[ISL Display] GIF started, size: {display_size.width()}x{display_size.height()}")
        
        # Move to next after GIF plays (normal speed - 1.5 seconds per GIF)
        self.display_timer.start(1500)  # 1.5 seconds per GIF
    
    def _show_letter(self, path: str):
        """Display a letter image"""
        print(f"[ISL Display] Showing letter: {path}")
        if self.movie:
            self.movie.stop()
            self.movie = None
        
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            # Use larger size for better visibility
            display_size = self.display_area.size()
            if display_size.width() < 100 or display_size.height() < 100:
                display_size = QSize(500, 400)
            
            # Scale to 95% of display area for maximum size
            scaled = pixmap.scaled(
                display_size * 0.95,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.display_area.setPixmap(scaled)
            print(f"[ISL Display] Letter shown, size: {scaled.width()}x{scaled.height()}")
        else:
            print(f"[ISL Display] Failed to load image: {path}")
        
        # Move to next after showing letter (fast - 0.2 seconds per letter)
        self.display_timer.start(200)  # 0.2 seconds per letter
    
    def stop_display(self):
        """Stop current display"""
        self.display_timer.stop()
        if self.movie:
            self.movie.stop()
            self.movie = None
        self.display_area.clear()
        self.current_label.clear()
    
    def clear(self):
        """Clear the display"""
        self.stop_display()
        self.text_label.clear()
        self.display_queue.clear()
        self.current_index = 0


class ISLWorker(QThread):
    """Worker thread for ISL conversion (for potentially heavy operations)"""
    
    conversion_ready = pyqtSignal(list)  # List of (type, path, text)
    
    def __init__(self, text: str):
        super().__init__()
        self.text = text
        self.converter = ISLConverter()
    
    def run(self):
        result = self.converter.get_isl_for_text(self.text)
        self.conversion_ready.emit(result)


# Test
if __name__ == "__main__":
    print(f"ISL Available: {ISL_AVAILABLE}")
    print(f"GIFs path: {ISL_GIFS_PATH}")
    print(f"Letters path: {ISL_LETTERS_PATH}")
    
    if ISL_AVAILABLE:
        converter = ISLConverter()
        test_text = "hello how are you"
        result = converter.get_isl_for_text(test_text)
        print(f"\nConverting: '{test_text}'")
        for item_type, path, text in result:
            print(f"  {item_type}: {text} -> {path}")
