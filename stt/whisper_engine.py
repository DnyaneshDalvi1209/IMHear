import logging
import time
from pathlib import Path
from dataclasses import dataclass
import torch

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

import config

logger = logging.getLogger(__name__)

@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str

@dataclass
class TranscriptionResult:
    segments: list[TranscriptSegment]
    language: str
    duration_seconds: float
    inference_time_seconds: float

class WhisperSTTEngine:
    """
    Faster-Whisper local speech-to-text engine with GPU/CPU auto-detection and fallback.
    """
    def __init__(
        self,
        model_size: str = None,
        device: str = None,
        compute_type: str = None
    ):
        self.model_size = model_size or config.WHISPER_MODEL
        self.requested_device = device or config.WHISPER_DEVICE
        self.compute_type = compute_type or config.WHISPER_COMPUTE_TYPE
        
        self.device = self._resolve_device(self.requested_device)
        self.model = None

    def _resolve_device(self, requested: str) -> str:
        if requested == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            logger.warning("CUDA requested but not available. Falling back to CPU for Whisper.")
            return "cpu"
        elif requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cpu"

    def load_model(self):
        if WhisperModel is None:
            raise RuntimeError("faster-whisper package is not installed.")
            
        if self.model is not None:
            return

        effective_compute_type = self.compute_type
        if effective_compute_type == "default":
            effective_compute_type = "float16" if self.device == "cuda" else "int8"

        logger.info(f"Loading Faster-Whisper model '{self.model_size}' on device '{self.device}' ({effective_compute_type})...")
        try:
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=effective_compute_type
            )
        except Exception as e:
            logger.error(f"Failed to load Whisper model on {self.device}: {e}")
            if self.device == "cuda":
                logger.info("Attempting fallback to CPU int8 for Whisper model...")
                self.device = "cpu"
                self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            else:
                raise e

    def transcribe(
        self,
        audio_path: str | Path,
        language: str = None,
        task: str = "transcribe"
    ) -> TranscriptionResult:
        """
        Transcribes audio file and returns structured segments with timestamps.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self.load_model()
        
        start_time = time.time()
        
        lang = language or config.WHISPER_LANGUAGE
        
        segments_raw, info = self.model.transcribe(
            str(audio_path),
            language=lang,
            task=task,
            beam_size=5
        )
        
        segments = []
        for s in segments_raw:
            segments.append(
                TranscriptSegment(
                    start=round(s.start, 2),
                    end=round(s.end, 2),
                    text=s.text.strip()
                )
            )
            
        inference_time = time.time() - start_time
        detected_language = info.language if hasattr(info, 'language') else "unknown"
        duration = info.duration if hasattr(info, 'duration') else 0.0

        logger.info(f"Transcription completed in {inference_time:.2f}s (Audio duration: {duration:.2f}s, Language: {detected_language})")
        
        return TranscriptionResult(
            segments=segments,
            language=detected_language,
            duration_seconds=round(duration, 2),
            inference_time_seconds=round(inference_time, 2)
        )
