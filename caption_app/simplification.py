"""
Smart Simplification Engine for Caption App
- OFFLINE: Uses WordNet for dynamic synonym lookup + curated dictionary
- ONLINE: Uses Groq (Llama 3.3 70B) or Gemini 2.5 Flash for intelligent simplification
- Designed for captions coming from ASR + Translation
"""

from typing import List, Dict, Tuple, Optional, Set
import logging
import os

logger = logging.getLogger(__name__)

# Lazy-loaded globals to avoid slow startup
_nlp = None
_spacy_loaded = False
_wordnet_loaded = False
_word_frequencies = None
_gemini_model = None
_gemini_available = None
_groq_client = None
_groq_available = None


def _get_nlp():
    """Lazy load spaCy model"""
    global _nlp, _spacy_loaded
    if not _spacy_loaded:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
            _spacy_loaded = True
            logger.info("Loaded spaCy model: en_core_web_sm")
        except Exception as e:
            logger.warning(f"Failed to load spaCy model: {e}")
            _nlp = None
            _spacy_loaded = True  # Don't try again
    return _nlp


def _get_wordnet():
    """Lazy load WordNet"""
    global _wordnet_loaded
    if not _wordnet_loaded:
        try:
            import nltk
            from nltk.corpus import wordnet
            # Ensure data is downloaded
            try:
                wordnet.synsets('test')
            except LookupError:
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)
            _wordnet_loaded = True
            return wordnet
        except Exception as e:
            logger.warning(f"Failed to load WordNet: {e}")
            _wordnet_loaded = True
            return None
    try:
        from nltk.corpus import wordnet
        return wordnet
    except:
        return None


def _get_gemini_model():
    """Lazy load Gemini model"""
    global _gemini_model, _gemini_available
    
    if _gemini_available is False:
        return None
    
    if _gemini_model is not None:
        return _gemini_model
    
    try:
        import google.generativeai as genai
        
        # Try to get API key from environment or config
        api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
        
        if not api_key:
            # Try to load from config
            try:
                from .config import config
                api_key = config.get('gemini_api_key') or config.get('google_api_key')
            except:
                pass
        
        if not api_key:
            logger.warning("No Gemini API key found. Set GEMINI_API_KEY environment variable or add to config.")
            _gemini_available = False
            return None
        
        genai.configure(api_key=api_key)
        # Use gemini-2.5-flash as specified
        _gemini_model = genai.GenerativeModel('gemini-2.5-flash')
        _gemini_available = True
        logger.info("Gemini 2.5 Flash model initialized for online simplification")
        return _gemini_model
        
    except Exception as e:
        logger.warning(f"Failed to initialize Gemini: {e}")
        _gemini_available = False
        return None


def _get_groq_client():
    """Lazy load Groq client"""
    global _groq_client, _groq_available
    
    if _groq_available is False:
        return None
    
    if _groq_client is not None:
        return _groq_client
    
    try:
        from groq import Groq
        
        # Try to get API key from environment or config
        api_key = os.environ.get('GROQ_API_KEY')
        
        if not api_key:
            # Try to load from config
            try:
                from .config import config
                api_key = config.get('groq_api_key')
            except:
                pass
        
        if not api_key:
            logger.warning("No Groq API key found. Set GROQ_API_KEY environment variable or add to config.")
            _groq_available = False
            return None
        
        _groq_client = Groq(api_key=api_key)
        _groq_available = True
        logger.info("Groq client initialized for online simplification (Llama 3.3 70B)")
        return _groq_client
        
    except Exception as e:
        logger.warning(f"Failed to initialize Groq: {e}")
        _groq_available = False
        return None


def is_gemini_available() -> bool:
    """Check if Gemini API is available"""
    global _gemini_available
    if _gemini_available is None:
        _get_gemini_model()
    return _gemini_available or False


def is_groq_available() -> bool:
    """Check if Groq API is available"""
    global _groq_available
    if _groq_available is None:
        _get_groq_client()
    return _groq_available or False


def _get_word_frequencies() -> Dict[str, int]:
    """
    Get word frequency data. Common words have higher frequency scores.
    Uses a simplified frequency list based on common English words.
    """
    global _word_frequencies
    if _word_frequencies is not None:
        return _word_frequencies
    
    # Top 3000 most common English words with relative frequency scores
    # Higher score = more common/simpler
    # This is a simplified list - in production you'd use a larger corpus
    COMMON_WORDS = {
        # Super common words (score 100)
        'the': 100, 'be': 100, 'to': 100, 'of': 100, 'and': 100, 'a': 100,
        'in': 100, 'that': 100, 'have': 100, 'i': 100, 'it': 100, 'for': 100,
        'not': 100, 'on': 100, 'with': 100, 'he': 100, 'as': 100, 'you': 100,
        'do': 100, 'at': 100, 'this': 100, 'but': 100, 'his': 100, 'by': 100,
        'from': 100, 'they': 100, 'we': 100, 'say': 100, 'her': 100, 'she': 100,
        'or': 100, 'an': 100, 'will': 100, 'my': 100, 'one': 100, 'all': 100,
        'would': 100, 'there': 100, 'their': 100, 'what': 100,
        
        # Very common (score 95)
        'use': 95, 'make': 95, 'go': 95, 'see': 95, 'get': 95, 'can': 95,
        'know': 95, 'take': 95, 'come': 95, 'think': 95, 'look': 95, 'want': 95,
        'give': 95, 'find': 95, 'tell': 95, 'ask': 95, 'work': 95, 'seem': 95,
        'feel': 95, 'try': 95, 'leave': 95, 'call': 95, 'good': 95, 'new': 95,
        'first': 95, 'last': 95, 'long': 95, 'great': 95, 'little': 95, 'own': 95,
        'other': 95, 'old': 95, 'right': 95, 'big': 95, 'high': 95, 'different': 95,
        'small': 95, 'large': 95, 'next': 95, 'early': 95, 'young': 95, 'important': 95,
        'few': 95, 'public': 95, 'bad': 95, 'same': 95, 'able': 95,
        
        # Common (score 90)
        'help': 90, 'show': 90, 'start': 90, 'end': 90, 'need': 90, 'keep': 90,
        'let': 90, 'begin': 90, 'stop': 90, 'run': 90, 'move': 90, 'live': 90,
        'change': 90, 'play': 90, 'pay': 90, 'meet': 90, 'hear': 90, 'talk': 90,
        'send': 90, 'learn': 90, 'grow': 90, 'turn': 90, 'build': 90, 'hold': 90,
        'buy': 90, 'bring': 90, 'cut': 90, 'set': 90, 'put': 90, 'lead': 90,
        'open': 90, 'close': 90, 'sit': 90, 'stand': 90, 'lose': 90, 'win': 90,
        'plan': 90, 'pick': 90, 'drop': 90, 'add': 90, 'walk': 90, 'read': 90,
        'write': 90, 'speak': 90, 'watch': 90, 'wait': 90, 'join': 90, 'share': 90,
        'easy': 90, 'hard': 90, 'sure': 90, 'full': 90, 'clear': 90, 'fast': 90,
        'slow': 90, 'free': 90, 'main': 90, 'simple': 90, 'enough': 90,
        
        # Moderately common (score 80)
        'check': 80, 'test': 80, 'fix': 80, 'save': 80, 'break': 80, 'spend': 80,
        'reach': 80, 'kill': 80, 'stay': 80, 'fall': 80, 'raise': 80, 'pass': 80,
        'sell': 80, 'decide': 80, 'return': 80, 'explain': 80, 'hope': 80, 'develop': 80,
        'carry': 80, 'push': 80, 'pull': 80, 'throw': 80, 'catch': 80, 'fill': 80,
        'drive': 80, 'wear': 80, 'prepare': 80, 'expect': 80, 'create': 80, 'require': 80,
        'suggest': 80, 'consider': 80, 'appear': 80, 'include': 80, 'continue': 80,
        'allow': 80, 'accept': 80, 'happen': 80, 'describe': 80, 'improve': 80,
        'common': 80, 'possible': 80, 'local': 80, 'real': 80, 'true': 80, 'whole': 80,
        'late': 80, 'strong': 80, 'certain': 80, 'likely': 80, 'ready': 80, 'special': 80,
        
        # Less common but still good (score 70)
        'achieve': 70, 'receive': 70, 'provide': 70, 'produce': 70, 'reduce': 70,
        'avoid': 70, 'increase': 70, 'follow': 70, 'support': 70, 'involve': 70,
        'occur': 70, 'remain': 70, 'discover': 70, 'determine': 70, 'remove': 70,
        'admit': 70, 'agree': 70, 'finish': 70, 'prevent': 70, 'protect': 70,
        'recent': 70, 'similar': 70, 'available': 70, 'general': 70, 'specific': 70,
        'usual': 70, 'serious': 70, 'poor': 70, 'final': 70, 'major': 70, 'current': 70,
        
        # Somewhat formal (score 50)
        'establish': 50, 'maintain': 50, 'obtain': 50, 'perform': 50, 'identify': 50,
        'apply': 50, 'assume': 50, 'indicate': 50, 'exist': 50, 'operate': 50,
        'significant': 50, 'various': 50, 'effective': 50, 'individual': 50,
        'appropriate': 50, 'potential': 50, 'additional': 50, 'necessary': 50,
        
        # Formal/complex words (score 30) - these should be simplified
        'utilize': 30, 'commence': 30, 'terminate': 30, 'facilitate': 30,
        'implement': 30, 'demonstrate': 30, 'constitute': 30, 'ascertain': 30,
        'endeavor': 30, 'initiate': 30, 'subsequent': 30, 'prior': 30,
        'substantial': 30, 'sufficient': 30, 'comprehensive': 30, 'fundamental': 30,
        'methodology': 30, 'approximately': 30, 'consequently': 30, 'nevertheless': 30,
        'furthermore': 30, 'assistance': 30, 'physician': 30, 'residence': 30,
        'purchase': 30, 'numerous': 30, 'adequate': 30, 'beneficial': 30,
        
        # Very formal/complex (score 10) - definitely simplify
        'ameliorate': 10, 'conceptualize': 10, 'necessitate': 10, 'elucidate': 10,
        'promulgate': 10, 'obfuscate': 10, 'prognosticate': 10, 'remuneration': 10,
    }
    
    _word_frequencies = COMMON_WORDS
    return _word_frequencies


# POS tag mapping from spaCy to WordNet
SPACY_TO_WORDNET = {
    'NOUN': 'n',
    'VERB': 'v', 
    'ADJ': 'a',
    'ADV': 'r',
}

# Words to never replace (proper nouns, technical terms, etc.)
PROTECTED_WORDS: Set[str] = {
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'her', 'its', 'our', 'their',
    'this', 'that', 'these', 'those',
    'who', 'what', 'where', 'when', 'why', 'how',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing',
    'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can',
    'the', 'a', 'an',
    'and', 'or', 'but', 'if', 'because', 'as', 'until', 'while',
    'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under',
    'not', 'no', 'yes',
}

# Curated overrides for cases where WordNet doesn't give the best result
CURATED_OVERRIDES: Dict[str, str] = {
    # verb overrides
    'utilize': 'use',
    'utilise': 'use',
    'commence': 'start',
    'initiate': 'start',
    'terminate': 'end',
    'facilitate': 'help',
    'demonstrate': 'show',
    'indicate': 'show',
    'necessitate': 'need',
    'ascertain': 'find',
    'endeavor': 'try',
    'endeavour': 'try',
    'implement': 'do',
    'execute': 'do',
    'accomplish': 'do',
    'acquire': 'get',
    'obtain': 'get',
    'procure': 'get',
    'purchase': 'buy',
    'manufacture': 'make',
    'construct': 'build',
    'eliminate': 'remove',
    'modify': 'change',
    'transmit': 'send',
    'communicate': 'talk',
    'converse': 'talk',
    'investigate': 'look into',
    'examine': 'check',
    'verify': 'check',
    'validate': 'check',
    'authorize': 'allow',
    'discontinue': 'stop',
    'cease': 'stop',
    'proceed': 'go on',
    'relocate': 'move',
    'collaborate': 'work with',
    'compensate': 'pay',
    
    # noun overrides
    'physician': 'doctor',
    'attorney': 'lawyer',
    'residence': 'home',
    'dwelling': 'home',
    'automobile': 'car',
    'vehicle': 'car',
    'beverage': 'drink',
    'assistance': 'help',
    'methodology': 'method',
    'documentation': 'papers',
    'personnel': 'staff',
    'individual': 'person',
    'corporation': 'company',
    'establishment': 'place',
    'compensation': 'pay',
    'remuneration': 'pay',
    'expenditure': 'cost',
    'objective': 'goal',
    'resolution': 'fix',
    'modification': 'change',
    'commencement': 'start',
    'termination': 'end',
    'acquisition': 'buy',
    
    # adjective overrides
    'substantial': 'large',
    'considerable': 'large',
    'sufficient': 'enough',
    'adequate': 'enough',
    'insufficient': 'not enough',
    'comprehensive': 'full',
    'fundamental': 'basic',
    'subsequent': 'next',
    'prior': 'earlier',
    'additional': 'extra',
    'numerous': 'many',
    'beneficial': 'good',
    'hazardous': 'risky',
    'complicated': 'hard',
    
    # adverb overrides  
    'approximately': 'about',
    'subsequently': 'then',
    'consequently': 'so',
    'furthermore': 'also',
    'nevertheless': 'still',
    'currently': 'now',
    'previously': 'before',
    'immediately': 'right away',
    'substantially': 'greatly',
}


class SmartSimplifier:
    """
    Simplifies text using WordNet synonyms and word frequency analysis.
    Prefers more common/simpler words over complex vocabulary.
    """
    
    def __init__(
        self,
        min_frequency_gain: int = 15,  # Only replace if new word is this much more common
        use_wordnet: bool = True,
        use_curated: bool = True,
    ):
        """
        min_frequency_gain: Minimum difference in frequency score to trigger replacement
        use_wordnet: Whether to use WordNet for dynamic synonym lookup
        use_curated: Whether to use curated overrides
        """
        self.min_frequency_gain = min_frequency_gain
        self.use_wordnet = use_wordnet
        self.use_curated = use_curated
        self.frequencies = _get_word_frequencies()
    
    def get_word_frequency(self, word: str) -> int:
        """Get frequency score for a word (higher = more common)"""
        return self.frequencies.get(word.lower(), 40)  # Default to moderately common
    
    def get_simpler_synonym(self, word: str, pos: str) -> Optional[str]:
        """
        Find a simpler synonym for a word using WordNet.
        Returns None if no simpler synonym found.
        """
        word_lower = word.lower()
        
        # Check protected words
        if word_lower in PROTECTED_WORDS:
            return None
        
        # Check curated overrides first (they're hand-picked for quality)
        if self.use_curated and word_lower in CURATED_OVERRIDES:
            return CURATED_OVERRIDES[word_lower]
        
        # Try WordNet
        if not self.use_wordnet:
            return None
            
        wordnet = _get_wordnet()
        if wordnet is None:
            return None
        
        # Map POS to WordNet format
        wn_pos = SPACY_TO_WORDNET.get(pos)
        if wn_pos is None:
            return None
        
        original_freq = self.get_word_frequency(word_lower)
        best_synonym = None
        best_freq = original_freq
        
        try:
            # Get all synsets for this word with the right POS
            synsets = wordnet.synsets(word_lower, pos=wn_pos)
            
            for synset in synsets[:3]:  # Check first 3 meanings
                for lemma in synset.lemmas():
                    synonym = lemma.name().replace('_', ' ')
                    
                    # Skip if same word or multi-word phrase
                    if synonym.lower() == word_lower or ' ' in synonym:
                        continue
                    
                    # Skip if protected
                    if synonym.lower() in PROTECTED_WORDS:
                        continue
                    
                    syn_freq = self.get_word_frequency(synonym)
                    
                    # Only use if significantly more common
                    if syn_freq > best_freq + self.min_frequency_gain:
                        best_synonym = synonym
                        best_freq = syn_freq
            
            return best_synonym
            
        except Exception as e:
            logger.debug(f"WordNet lookup failed for '{word}': {e}")
            return None
    
    def simplify(self, text: str) -> str:
        """
        Simplify text by replacing complex words with simpler synonyms.
        """
        if not text or not text.strip():
            return text
        
        nlp = _get_nlp()
        if nlp is None:
            return text
        
        doc = nlp(text)
        result_tokens = []
        
        for token in doc:
            # Skip punctuation, spaces, etc.
            if token.pos_ in ('PUNCT', 'SPACE', 'SYM', 'X'):
                result_tokens.append(token.text)
                continue
            
            # Skip named entities
            if token.ent_type_:
                result_tokens.append(token.text)
                continue
            
            # Skip short words (likely already simple)
            if len(token.text) <= 3:
                result_tokens.append(token.text)
                continue
            
            # Try to find simpler synonym
            simpler = self.get_simpler_synonym(token.lemma_, token.pos_)
            
            if simpler:
                # Preserve original capitalization
                if token.text[0].isupper():
                    simpler = simpler.capitalize()
                if token.text.isupper():
                    simpler = simpler.upper()
                result_tokens.append(simpler)
            else:
                result_tokens.append(token.text)
        
        # Reconstruct with original whitespace
        result = []
        for i, token in enumerate(doc):
            result.append(result_tokens[i])
            if token.whitespace_:
                result.append(token.whitespace_)
        
        return ''.join(result).strip()
    
    def simplify_with_details(self, text: str) -> Dict:
        """
        Simplify text and return detailed information about changes.
        """
        if not text or not text.strip():
            return {'original': text, 'simplified': text, 'changes': [], 'change_count': 0}
        
        nlp = _get_nlp()
        if nlp is None:
            return {'original': text, 'simplified': text, 'changes': [], 'change_count': 0}
        
        doc = nlp(text)
        result_tokens = []
        changes = []
        
        for token in doc:
            if token.pos_ in ('PUNCT', 'SPACE', 'SYM', 'X'):
                result_tokens.append(token.text)
                continue
            
            if token.ent_type_ or len(token.text) <= 3:
                result_tokens.append(token.text)
                continue
            
            simpler = self.get_simpler_synonym(token.lemma_, token.pos_)
            
            if simpler:
                if token.text[0].isupper():
                    simpler = simpler.capitalize()
                if token.text.isupper():
                    simpler = simpler.upper()
                result_tokens.append(simpler)
                changes.append({
                    'original': token.text,
                    'simplified': simpler,
                    'pos': token.pos_,
                    'source': 'curated' if token.lemma_.lower() in CURATED_OVERRIDES else 'wordnet'
                })
            else:
                result_tokens.append(token.text)
        
        # Reconstruct
        result = []
        for i, token in enumerate(doc):
            result.append(result_tokens[i])
            if token.whitespace_:
                result.append(token.whitespace_)
        
        simplified = ''.join(result).strip()
        
        return {
            'original': text,
            'simplified': simplified,
            'changes': changes,
            'change_count': len(changes)
        }


# ---------------------------------------------------------
# Gemini Online Simplifier
# ---------------------------------------------------------
class GeminiSimplifier:
    """
    Uses Gemini 2.0 Flash for intelligent text simplification.
    Better quality than offline but requires internet and API key.
    """
    
    SIMPLIFICATION_PROMPT = """Simplify the following caption text for easier reading. 
Replace complex or formal words with simpler, everyday alternatives.
Keep the meaning exactly the same. Keep proper nouns unchanged.
Only return the simplified text, nothing else.

Caption: {text}

Simplified:"""
    
    def __init__(self):
        self.model = None
        self._init_attempted = False
    
    def _ensure_model(self) -> bool:
        """Ensure model is loaded"""
        if self.model is not None:
            return True
        if self._init_attempted:
            return False
        
        self._init_attempted = True
        self.model = _get_gemini_model()
        return self.model is not None
    
    def simplify(self, text: str) -> str:
        """
        Simplify text using Gemini 2.5 Flash.
        Returns original text if API call fails.
        """
        if not text or not text.strip():
            return text
        
        if not self._ensure_model():
            logger.warning("Gemini not available, returning original text")
            return text
        
        try:
            prompt = self.SIMPLIFICATION_PROMPT.format(text=text.strip())
            response = self.model.generate_content(
                prompt,
                generation_config={
                    'temperature': 0.1,  # Low temperature for consistent output
                    'max_output_tokens': 256,
                },
                request_options={'timeout': 10}  # 10 second timeout
            )
            
            if response and response.text:
                simplified = response.text.strip()
                # Basic validation - shouldn't be too different in length
                if len(simplified) > 0 and len(simplified) < len(text) * 3:
                    return simplified
            
            return text
            
        except Exception as e:
            logger.warning(f"Gemini simplification failed: {e}")
            return text
    
    def simplify_with_details(self, text: str) -> Dict:
        """Simplify and return details"""
        original = text
        simplified = self.simplify(text)
        changed = original.strip() != simplified.strip()
        
        return {
            'original': original,
            'simplified': simplified,
            'changes': [],  # Gemini doesn't give word-by-word changes
            'change_count': 1 if changed else 0,
            'source': 'gemini'
        }


# ---------------------------------------------------------
# Groq Online Simplifier (FREE with generous limits!)
# ---------------------------------------------------------
class GroqSimplifier:
    """
    Uses Groq's Llama 3.3 70B for fast, free text simplification.
    Groq offers free API access with very generous rate limits.
    Get your free API key at: https://console.groq.com/
    """
    
    SIMPLIFICATION_PROMPT = """Simplify this caption for easier reading. 
Replace complex words with simpler everyday alternatives.
Keep the meaning exactly the same. Keep proper nouns unchanged.
Only return the simplified text, nothing else.

Caption: {text}

Simplified:"""
    
    def __init__(self):
        self.client = None
        self._init_attempted = False
    
    def _ensure_client(self) -> bool:
        """Ensure Groq client is initialized"""
        if self.client is not None:
            return True
        if self._init_attempted:
            return False
        
        self._init_attempted = True
        self.client = _get_groq_client()
        return self.client is not None
    
    def simplify(self, text: str) -> str:
        """
        Simplify text using Groq's Llama 3.3 70B.
        Returns original text if API call fails.
        """
        if not text or not text.strip():
            return text
        
        if not self._ensure_client():
            logger.warning("Groq not available, returning original text")
            return text
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",  # Fast, free, high quality
                messages=[
                    {"role": "user", "content": self.SIMPLIFICATION_PROMPT.format(text=text.strip())}
                ],
                temperature=0.1,
                max_tokens=256,
                timeout=10,
            )
            
            if response and response.choices:
                simplified = response.choices[0].message.content.strip()
                # Basic validation
                if len(simplified) > 0 and len(simplified) < len(text) * 3:
                    return simplified
            
            return text
            
        except Exception as e:
            logger.warning(f"Groq simplification failed: {e}")
            return text
    
    def simplify_with_details(self, text: str) -> Dict:
        """Simplify and return details"""
        original = text
        simplified = self.simplify(text)
        changed = original.strip() != simplified.strip()
        
        return {
            'original': original,
            'simplified': simplified,
            'changes': [],
            'change_count': 1 if changed else 0,
            'source': 'groq'
        }


# ---------------------------------------------------------
# Hybrid Simplifier (Online + Offline)
# ---------------------------------------------------------
class HybridSimplifier:
    """
    Combines offline (WordNet) and online (Groq/Gemini) simplification.
    Priority: Groq (free) -> Gemini -> WordNet (offline)
    """
    
    def __init__(self, prefer_online: bool = True):
        """
        prefer_online: If True, try Groq/Gemini first, then fall back to WordNet
        """
        self.prefer_online = prefer_online
        self.offline_simplifier = SmartSimplifier()
        self.groq_simplifier = GroqSimplifier()
        self.gemini_simplifier = GeminiSimplifier()
        self._groq_available = None
        self._gemini_available = None
    
    def is_online_available(self) -> bool:
        """Check if any online simplification is available"""
        if self._groq_available is None:
            self._groq_available = is_groq_available()
        if self._gemini_available is None:
            self._gemini_available = is_gemini_available()
        return self._groq_available or self._gemini_available
    
    def simplify(self, text: str, force_offline: bool = False) -> str:
        """
        Simplify text using the best available method.
        Priority: Groq (free) -> Gemini -> WordNet (offline)
        
        force_offline: If True, skip online and use offline only
        """
        if not text or not text.strip():
            return text
        
        # Try online first if preferred and available
        if self.prefer_online and not force_offline:
            # Try Groq first (free with generous limits)
            if self._groq_available is None:
                self._groq_available = is_groq_available()
            if self._groq_available:
                try:
                    result = self.groq_simplifier.simplify(text)
                    if result and result != text:
                        return result
                except Exception as e:
                    logger.debug(f"Groq simplification failed: {e}")
            
            # Try Gemini as backup
            if self._gemini_available is None:
                self._gemini_available = is_gemini_available()
            if self._gemini_available:
                try:
                    result = self.gemini_simplifier.simplify(text)
                    if result and result != text:
                        return result
                except Exception as e:
                    logger.debug(f"Gemini simplification failed: {e}")
        
        # Fall back to offline WordNet
        return self.offline_simplifier.simplify(text)
    
    def simplify_with_details(self, text: str, force_offline: bool = False) -> Dict:
        """Simplify and return detailed information"""
        if not text or not text.strip():
            return {'original': text, 'simplified': text, 'changes': [], 'change_count': 0, 'source': 'none'}
        
        # Try online first
        if self.prefer_online and not force_offline:
            # Try Groq first
            if self._groq_available is None:
                self._groq_available = is_groq_available()
            if self._groq_available:
                try:
                    result = self.groq_simplifier.simplify_with_details(text)
                    if result['simplified'] != text:
                        return result
                except Exception as e:
                    logger.debug(f"Groq failed: {e}")
            
            # Try Gemini
            if self._gemini_available is None:
                self._gemini_available = is_gemini_available()
            if self._gemini_available:
                try:
                    result = self.gemini_simplifier.simplify_with_details(text)
                    if result['simplified'] != text:
                        return result
                except Exception as e:
                    logger.debug(f"Gemini failed: {e}")
        
        # Fall back to offline
        result = self.offline_simplifier.simplify_with_details(text)
        result['source'] = 'wordnet'
        return result


# ---------------------------------------------------------
# Legacy compatibility - LightSimplifier wrapper
# ---------------------------------------------------------
class LightSimplifier:
    """
    Main simplifier class - supports both online (Gemini) and offline (WordNet) modes.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,  # Ignored
        similarity_model: str = "all-MiniLM-L6-v2",  # Ignored
        similarity_threshold: float = 0.85,  # Ignored
        max_tokens_for_model: int = 80,  # Ignored
        use_model: bool = False,  # If True, prefer online (Gemini)
        use_online: bool = False,  # Explicit online mode flag
        generation_kwargs: Optional[dict] = None,  # Ignored
    ):
        # Use online (Gemini) if explicitly requested or use_model is True
        self.use_online = use_online or use_model
        self.hybrid_simplifier = HybridSimplifier(prefer_online=self.use_online)
        # Keep reference to offline-only for forced offline use
        self.offline_simplifier = self.hybrid_simplifier.offline_simplifier
    
    def set_online_mode(self, enabled: bool):
        """Enable or disable online (Gemini) mode"""
        self.use_online = enabled
        self.hybrid_simplifier.prefer_online = enabled
    
    def is_online_available(self) -> bool:
        """Check if online mode is available"""
        return self.hybrid_simplifier.is_online_available()
    
    def simplify(self, text: str, force_offline: bool = False) -> str:
        """Simplify a single caption."""
        if force_offline or not self.use_online:
            return self.offline_simplifier.simplify(text)
        return self.hybrid_simplifier.simplify(text, force_offline=force_offline)
    
    def simplify_caption(self, caption: str, force_offline: bool = False) -> Dict:
        """Detailed simplification with metadata."""
        if force_offline or not self.use_online:
            result = self.offline_simplifier.simplify_with_details(caption)
            source = 'wordnet'
        else:
            result = self.hybrid_simplifier.simplify_with_details(caption, force_offline=force_offline)
            source = result.get('source', 'wordnet')
        
        # Return in legacy format
        return {
            'original': result['original'],
            'synonym_text': result['simplified'],
            'syn_replacements': result['change_count'],
            'final_text': result['simplified'],
            'accepted_by': source if result['change_count'] > 0 else 'unchanged',
            'model_called': source == 'gemini',
            'model_text': result['simplified'] if source == 'gemini' else None,
            'changes': result.get('changes', []),
        }
    
    def simplify_batch(self, captions: List[str], force_offline: bool = False) -> List[str]:
        """Simplify a batch of captions."""
        return [self.simplify(c, force_offline=force_offline) for c in captions]


# ---------------------------------------------------------
# Module-level singleton for easy access
# ---------------------------------------------------------
_simplifier_instance: Optional[LightSimplifier] = None


def get_simplifier(use_online: bool = False) -> LightSimplifier:
    """Get or create the simplifier singleton"""
    global _simplifier_instance
    if _simplifier_instance is None:
        _simplifier_instance = LightSimplifier(use_online=use_online)
    else:
        # Update online mode if requested
        _simplifier_instance.set_online_mode(use_online)
    return _simplifier_instance


def simplify_text(text: str, use_online: bool = False, force_offline: bool = False) -> str:
    """Convenience function to simplify text"""
    return get_simplifier(use_online).simplify(text, force_offline=force_offline)


# Check if simplification is available (spaCy + NLTK installed)
def is_simplification_available() -> bool:
    """Check if simplification dependencies are available"""
    try:
        import spacy
        spacy.load("en_core_web_sm")
        import nltk
        from nltk.corpus import wordnet
        wordnet.synsets('test')
        return True
    except:
        return False


SIMPLIFICATION_AVAILABLE = is_simplification_available()


# ---------------------------------------------------------
# Demo
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Testing Smart Simplification Engine...")
    print(f"Simplification available: {SIMPLIFICATION_AVAILABLE}")
    print()
    
    if SIMPLIFICATION_AVAILABLE:
        simplifier = SmartSimplifier()
        
        test_sentences = [
            "This requires substantial assistance from the technical team to terminate the problematic process.",
            "The physician indicated that the medication was insufficient for the patient.",
            "We anticipate considerable difficulty with this particular methodology.",
            "The organization will distribute the documentation to all personnel.",
            "Hello, my name is John.",
        ]
        
        print("=" * 70)
        for sentence in test_sentences:
            result = simplifier.simplify_with_details(sentence)
            print(f"IN:  {result['original']}")
            print(f"OUT: {result['simplified']}")
            if result['changes']:
                changes_str = ', '.join([f"{c['original']}->{c['simplified']}" for c in result['changes']])
                print(f"     Changes: {changes_str}")
            print()
