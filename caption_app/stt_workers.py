"""
Speech-to-Text workers for the Caption App
Includes online (Reverie API) and offline (Whisper) transcription
"""

import json
import asyncio
import queue
import time
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

import websockets

from .constants import (
    VOSK_AVAILABLE,
    VAD_AVAILABLE,
    LANGUAGES,
    get_vosk_model,
    load_vosk_model,
    resolve_vosk_language,
    SPEECHBRAIN_LID_AVAILABLE,
    load_speechbrain_lid,
)


class STTWorker(QThread):
    """Thread for WebSocket communication with Reverie STT API"""
    transcription = pyqtSignal(dict)
    status_changed = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)
    
    def __init__(self, api_key, app_id, language='hi', domain='generic'):
        super().__init__()
        self.api_key = api_key
        self.app_id = app_id
        self.language = language
        self.domain = domain
        self.running = False
        self.audio_queue = queue.Queue(maxsize=100)
        self.websocket = None
        self.loop = None
            
    def build_url(self):
        lang = self.language
            
        params = {
            "apikey": self.api_key,
            "appid": self.app_id,
            "appname": "stt_stream",
            "src_lang": lang,
            "domain": self.domain,
            "timeout": "180",
            "silence": "1",
            "format": "16k_int16",
            "punctuate": "true",
            "continuous": "1",
            "logging": "false"
        }
        query_string = "&".join([f"{k}={v}" for k, v in params.items()])
        return f"wss://revapi.reverieinc.com/stream?{query_string}"
    
    def add_audio(self, audio_data):
        """Add audio data to the queue (non-blocking)"""
        if self.running:
            try:
                self.audio_queue.put_nowait(audio_data)
            except queue.Full:
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(audio_data)
                except:
                    pass
    
    def run(self):
        """Main thread loop"""
        self.running = True
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._run_async())
        except Exception as e:
            print(f"[STT] Loop error: {e}")
        finally:
            try:
                self.loop.close()
            except:
                pass
        
    async def _run_async(self):
        """Async WebSocket handler"""
        url = self.build_url()
        print(f"[STT] Connecting...")
        self.status_changed.emit("connecting", "Connecting...")
        
        try:
            # Add connection timeout to detect offline faster
            self.websocket = await asyncio.wait_for(
                websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=3
                ),
                timeout=10.0  # 10 second connection timeout
            )
            
            async with self.websocket:
                print("[STT] Connected!")
                self.status_changed.emit("connected", "🟢 Connected")
                
                send_task = asyncio.create_task(self._send_audio())
                recv_task = asyncio.create_task(self._receive_transcription())
                
                done, pending = await asyncio.wait(
                    [send_task, recv_task],
                    return_when=asyncio.FIRST_COMPLETED
                )
                
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                
        except asyncio.TimeoutError:
            print("[STT] Connection timeout - no internet?")
            self.error_signal.emit("Connection timeout - check internet connection")
        except websockets.exceptions.InvalidStatusCode as e:
            self.error_signal.emit(f"Auth failed (HTTP {e.status_code})")
        except (OSError, ConnectionRefusedError, ConnectionResetError) as e:
            print(f"[STT] Network error: {e}")
            self.error_signal.emit(f"Network error: {e}")
        except Exception as e:
            print(f"[STT] Error: {e}")
            self.error_signal.emit(str(e))
        finally:
            self.status_changed.emit("disconnected", "Disconnected")
            self.websocket = None
            
    async def _send_audio(self):
        """Send audio data from queue to WebSocket"""
        while self.running and self.websocket:
            try:
                try:
                    audio_data = self.audio_queue.get_nowait()
                    await self.websocket.send(audio_data)
                except queue.Empty:
                    await asyncio.sleep(0.01)
            except Exception as e:
                if self.running:
                    print(f"[STT] Send error: {e}")
                break
                
    async def _receive_transcription(self):
        """Receive transcriptions from WebSocket"""
        try:
            async for message in self.websocket:
                if not self.running:
                    break
                try:
                    data = json.loads(message)
                    self.transcription.emit(data)
                except json.JSONDecodeError:
                    continue
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            if self.running:
                print(f"[STT] Receive error: {e}")
                
    def stop(self):
        """Stop the STT worker"""
        self.running = False
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except:
                break


class VoskOfflineWorker(QThread):
    """
    Offline Speech-to-Text using Vosk with VAD
    Processes audio in real-time streaming mode
    """
    transcription = pyqtSignal(dict)
    status_changed = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)
    model_loaded = pyqtSignal(bool)
    
    # Class-level model cache
    _cached_models = {}
    
    @classmethod
    def preload_model(cls, model_size="tiny", device="cpu", language="hi"):
        """Pre-load model - use the global pre-loaded model"""
        # Map language to Vosk model (model_size/device kept for compatibility)
        resolved_lang = resolve_vosk_language(language) or language or "en"

        # First check global cache
        global_model = get_vosk_model(resolved_lang)
        if global_model is not None:
            print(f"[Vosk] Using pre-loaded model for '{resolved_lang}'", flush=True)
            cls._cached_models[resolved_lang] = global_model
            return global_model

        # Then check class cache
        if resolved_lang in cls._cached_models:
            print(f"[Vosk] Using cached model for '{resolved_lang}'", flush=True)
            return cls._cached_models[resolved_lang]

        if not VOSK_AVAILABLE:
            print("[Vosk] vosk not available", flush=True)
            return None
        
        print(f"[Vosk] Loading model for language '{resolved_lang}'...", flush=True)
        
        try:
            # Load or download Vosk model
            model = load_vosk_model(resolved_lang)
            if model is not None:
                cls._cached_models[resolved_lang] = model
                print(f"[Vosk] Model pre-loaded successfully!", flush=True)
                return model
            else:
                print(f"[Vosk] Failed to load model for '{resolved_lang}'", flush=True)
                return None
        except Exception as e:
            print(f"[Vosk] Failed to pre-load model: {e}", flush=True)
            return None
    
    def __init__(self, model_size="tiny", language="en", device="cpu", model=None):
        super().__init__()
        resolved_lang = resolve_vosk_language(language) or language or "en"
        self.language = resolved_lang
        self.device = device  # Ignored for Vosk
        self.running = False
        self.model = model
        self.recognizer = None
        
        # Audio parameters
        self.sample_rate = 16000
        self.audio_queue = queue.Queue(maxsize=200)
        
        # VAD parameters
        self.vad = None
        self.vad_mode = 3
        
        # State tracking
        self.partial_text = ""
        self.last_partial_emit = 0
        self.partial_emit_interval = 0.1  # Emit partials every 100ms
        
    def _init_vad(self):
        """Initialize Voice Activity Detection"""
        if VAD_AVAILABLE:
            try:
                import webrtcvad
                self.vad = webrtcvad.Vad(self.vad_mode)
                print(f"[VAD] WebRTC VAD initialized (mode={self.vad_mode})")
                return True
            except Exception as e:
                print(f"[VAD] Failed to initialize: {e}")
        return False
    
    def _energy_vad(self, audio_chunk):
        """Simple energy-based VAD fallback"""
        energy = np.sqrt(np.mean(audio_chunk.astype(np.float32)**2))
        threshold = 500
        return energy > threshold
    
    def _check_vad(self, audio_bytes):
        """Check if audio contains speech using VAD"""
        if self.vad:
            try:
                frame_duration = 30
                frame_size = int(self.sample_rate * frame_duration / 1000) * 2
                
                speech_frames = 0
                total_frames = 0
                
                for i in range(0, len(audio_bytes) - frame_size, frame_size):
                    frame = audio_bytes[i:i + frame_size]
                    if len(frame) == frame_size:
                        try:
                            is_speech = self.vad.is_speech(frame, self.sample_rate)
                            if is_speech:
                                speech_frames += 1
                            total_frames += 1
                        except:
                            pass
                
                if total_frames > 0:
                    return speech_frames / total_frames > 0.3
                return False
            except Exception as e:
                audio = np.frombuffer(audio_bytes, dtype=np.int16)
                return self._energy_vad(audio)
        else:
            audio = np.frombuffer(audio_bytes, dtype=np.int16)
            return self._energy_vad(audio)
    
    def _load_model(self):
        """Load the Vosk model"""
        if self.model is not None:
            print(f"[Vosk] Using pre-loaded model", flush=True)
            self._create_recognizer()
            self.status_changed.emit("ready", f"🟢 Vosk ({self.language}) ready")
            self.model_loaded.emit(True)
            return True
            
        cached = VoskOfflineWorker._cached_models.get(self.language)
        if cached is not None:
            self.model = cached
            print(f"[Vosk] Using cached model for '{self.language}'", flush=True)
            self._create_recognizer()
            self.status_changed.emit("ready", f"🟢 Vosk ({self.language}) ready")
            self.model_loaded.emit(True)
            return True
            
        if not VOSK_AVAILABLE:
            self.error_signal.emit("Vosk not installed. Run: pip install vosk")
            return False
            
        try:
            print(f"[Vosk] Loading model for '{self.language}'...", flush=True)
            self.status_changed.emit("loading", f"Loading Vosk {self.language}...")
            
            self.model = load_vosk_model(self.language)
            
            if self.model is None:
                self.error_signal.emit(f"Failed to load Vosk model for '{self.language}'")
                self.model_loaded.emit(False)
                return False
            
            VoskOfflineWorker._cached_models[self.language] = self.model
            self._create_recognizer()
            
            print(f"[Vosk] Model loaded successfully!", flush=True)
            self.status_changed.emit("ready", f"🟢 Vosk ({self.language}) ready")
            self.model_loaded.emit(True)
            return True
            
        except Exception as e:
            print(f"[Vosk] Failed to load model: {e}", flush=True)
            import traceback
            traceback.print_exc()
            self.error_signal.emit(f"Failed to load Vosk: {e}")
            self.model_loaded.emit(False)
            return False
    
    def _create_recognizer(self):
        """Create the Vosk recognizer"""
        if not VOSK_AVAILABLE or self.model is None:
            return
        
        try:
            from vosk import KaldiRecognizer
            self.recognizer = KaldiRecognizer(self.model, self.sample_rate)
            self.recognizer.SetWords(True)  # Enable word-level timestamps
            print("[Vosk] Recognizer created")
        except Exception as e:
            print(f"[Vosk] Failed to create recognizer: {e}")
            self.recognizer = None
    
    def add_audio(self, audio_data):
        """Add audio data to the processing queue"""
        if self.running:
            try:
                self.audio_queue.put_nowait(audio_data)
            except queue.Full:
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(audio_data)
                except:
                    pass
    
    def run(self):
        """Main processing loop - streaming recognition"""
        self.running = True
        print("[Vosk] Worker thread starting...")
        
        try:
            self._init_vad()
            
            if not self._load_model():
                print("[Vosk] Model failed to load, exiting worker")
                return
            
            self.status_changed.emit("connected", "🟢 Vosk (Offline)")
            print("[Vosk] Worker ready and listening...")
            
            while self.running:
                try:
                    try:
                        audio_data = self.audio_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    
                    # Check if audio contains speech
                    has_speech = self._check_vad(audio_data)
                    
                    if not has_speech:
                        continue
                    
                    # Feed audio to recognizer
                    if self.recognizer:
                        if self.recognizer.AcceptWaveform(audio_data):
                            # Final result
                            result = json.loads(self.recognizer.Result())
                            text = result.get('text', '').strip()
                            
                            if text:
                                print(f"[Vosk] Final: {text}")
                                self.transcription.emit({
                                    'success': True,
                                    'text': text,
                                    'display_text': text,
                                    'final': True,
                                    'cause': 'vosk_offline',
                                    'source': 'offline'
                                })
                                self.partial_text = ""
                        else:
                            # Partial result
                            current_time = time.time()
                            if current_time - self.last_partial_emit >= self.partial_emit_interval:
                                result = json.loads(self.recognizer.PartialResult())
                                text = result.get('partial', '').strip()
                                
                                if text and text != self.partial_text:
                                    self.partial_text = text
                                    print(f"[Vosk] Partial: {text}")
                                    self.transcription.emit({
                                        'success': True,
                                        'text': text,
                                        'display_text': text + "...",
                                        'final': False,
                                        'cause': 'partial',
                                        'source': 'offline'
                                    })
                                    self.last_partial_emit = current_time
                        
                except Exception as e:
                    print(f"[Vosk] Processing error: {e}")
                    import traceback
                    traceback.print_exc()
        except Exception as e:
            print(f"[Vosk] Worker thread error: {e}")
            self.error_signal.emit(f"Worker error: {e}")
        finally:
            # Get final result if any
            if self.recognizer:
                try:
                    result = json.loads(self.recognizer.FinalResult())
                    text = result.get('text', '').strip()
                    if text:
                        print(f"[Vosk] Final (on exit): {text}")
                        self.transcription.emit({
                            'success': True,
                            'text': text,
                            'display_text': text,
                            'final': True,
                            'cause': 'vosk_offline',
                            'source': 'offline'
                        })
                except:
                    pass
            print("[Vosk] Worker thread ending")
    
    def stop(self):
        """Stop the worker"""
        self.running = False


# Keep WhisperOfflineWorker as alias for backwards compatibility
WhisperOfflineWorker = VoskOfflineWorker


class LanguageDetector(QThread):
    """Detect source language from AUDIO using SpeechBrain ECAPA-TDNN (107 languages)."""

    language_detected = pyqtSignal(str, float)  # language_code, confidence
    status_changed = pyqtSignal(str)

    _DETECTION_COOLDOWN = 3.0  # seconds between detections
    _MIN_AUDIO_DURATION = 2.0  # minimum seconds of audio needed
    _STOP_TOKEN = object()

    def __init__(self, *, supported_languages=None, detection_threshold=0.6):
        super().__init__()
        self.running = False
        self._detector = None
        self._audio_buffer = bytearray()
        self._last_detection_time = 0.0
        self._current_language = None
        self._audio_queue = queue.Queue(maxsize=256)
        self._supported_languages = set(supported_languages or LANGUAGES.keys())
        self._detection_threshold = detection_threshold
        self._sample_rate = 16000  # SpeechBrain expects 16kHz

    @staticmethod
    def is_available() -> bool:
        """Return True when SpeechBrain LID is available."""
        return SPEECHBRAIN_LID_AVAILABLE

    def add_audio(self, audio_data):
        """Add audio data for language detection."""
        if not audio_data or not self.running:
            return
        try:
            self._audio_queue.put_nowait(bytes(audio_data))
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(bytes(audio_data))
            except queue.Empty:
                pass

    def add_text(self, text: str):
        """Not used - this is audio-based detection."""
        pass

    def run(self):
        if not SPEECHBRAIN_LID_AVAILABLE:
            message = "SpeechBrain not available"
            print(f"[LangDetect] {message}")
            self.status_changed.emit(message)
            return
        
        self.reset()
        self.running = True
        self.status_changed.emit("Loading language detector...")
        print("[LangDetect] Loading SpeechBrain ECAPA-TDNN model...")

        # Load SpeechBrain model
        self._detector = load_speechbrain_lid()
        if not self._detector:
            message = "Failed to load SpeechBrain model"
            print(f"[LangDetect] {message}")
            self.status_changed.emit(message)
            return
        
        self.status_changed.emit("Waiting for audio...")
        print("[LangDetect] Audio-based detector ready (SpeechBrain ECAPA-TDNN)")

        while self.running:
            audio_chunk = None
            try:
                audio_chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                pass

            if audio_chunk is self._STOP_TOKEN:
                break

            if isinstance(audio_chunk, bytes):
                self._audio_buffer.extend(audio_chunk)
                # Keep buffer size manageable (max ~10 seconds at 16kHz, 16-bit)
                max_buffer = self._sample_rate * 2 * 10
                if len(self._audio_buffer) > max_buffer:
                    self._audio_buffer = self._audio_buffer[-max_buffer:]

            # Check if we have enough audio
            min_bytes = int(self._sample_rate * 2 * self._MIN_AUDIO_DURATION)
            if len(self._audio_buffer) < min_bytes:
                continue

            now = time.time()
            if now - self._last_detection_time < self._DETECTION_COOLDOWN:
                continue

            # Detect language from audio
            try:
                import torch
                import numpy as np
                
                # Convert bytes to numpy array (16-bit PCM)
                audio_np = np.frombuffer(bytes(self._audio_buffer), dtype=np.int16)
                # Normalize to float32 [-1, 1]
                audio_float = audio_np.astype(np.float32) / 32768.0
                # Convert to tensor
                audio_tensor = torch.tensor(audio_float).unsqueeze(0)
                
                # Run classification
                prediction = self._detector.classify_batch(audio_tensor)
                # prediction = (scores, best_score, best_idx, best_label)
                # best_label is like ['hi: Hindi']
                
                if prediction and len(prediction) >= 4:
                    best_score = prediction[1].item()
                    best_label = prediction[3][0]  # e.g., 'hi: Hindi'
                    
                    # Extract language code from label
                    lang_code = best_label.split(':')[0].strip().lower()
                    # Map SpeechBrain codes to our codes
                    lang_code = self._map_speechbrain_language(lang_code)
                    probability = min(1.0, max(0.0, (best_score + 30) / 30))  # Normalize log-likelihood
                    
                else:
                    self._last_detection_time = now
                    continue
                
            except Exception as exc:
                print(f"[LangDetect] detection error: {exc}")
                import traceback
                traceback.print_exc()
                self._last_detection_time = now
                continue

            self._last_detection_time = now

            if not lang_code or lang_code not in self._supported_languages:
                print(f"[LangDetect] Detected {lang_code} but not in supported languages")
                continue

            if probability < self._detection_threshold:
                print(f"[LangDetect] {lang_code} confidence {probability:.2f} below threshold {self._detection_threshold}")
                continue

            if self._current_language == lang_code:
                continue

            self._current_language = lang_code

            print(f"[LangDetect] Detected -> {lang_code} ({probability:.2f})")
            self.status_changed.emit(f"Detected {lang_code} ({probability:.0%})")
            self.language_detected.emit(lang_code, probability)

        print("[LangDetect] Detector stopped")

    def stop(self):
        self.running = False
        try:
            self._audio_queue.put_nowait(self._STOP_TOKEN)
        except queue.Full:
            pass

    def reset(self):
        """Reset buffered state (useful between recordings)."""
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        self._audio_buffer = bytearray()
        self._current_language = None
        self._last_detection_time = 0.0

    def _map_speechbrain_language(self, sb_code: str) -> str:
        """Map SpeechBrain language codes to our 2-letter codes."""
        # SpeechBrain uses standard ISO codes mostly
        # Map any variants to our supported codes
        remap = {
            "iw": "he",  # Hebrew (obsolete code)
            "jw": "jv",  # Javanese (incorrect code)
        }
        return remap.get(sb_code, sb_code)
