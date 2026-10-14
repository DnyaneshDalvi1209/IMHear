import logging
import time
from pathlib import Path
from dataclasses import dataclass
import torch

try:
    from pyannote.audio import Pipeline
except ImportError:
    Pipeline = None

import config

logger = logging.getLogger(__name__)

@dataclass
class SpeakerSegment:
    speaker: str
    start: float
    end: float

@dataclass
class DiarizationResult:
    segments: list[SpeakerSegment]
    num_speakers: int
    inference_time_seconds: float

class PyannoteDiarizationEngine:
    """
    Pyannote audio local speaker diarization engine.
    """
    def __init__(self, hf_token: str = None, device: str = None):
        self.hf_token = hf_token or config.HF_TOKEN
        self.requested_device = device or config.WHISPER_DEVICE
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() and self.requested_device != "cpu" else "cpu"

    def load_pipeline(self):
        if Pipeline is None:
            raise RuntimeError("pyannote.audio package is not installed.")
            
        if self.pipeline is not None:
            return

        if not self.hf_token or self.hf_token == "your_huggingface_token_here":
            logger.warning("HuggingFace token missing or unconfigured. Diarization may fail if token is required.")

        logger.info(f"Loading Pyannote speaker diarization pipeline on device '{self.device}'...")
        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token if self.hf_token else True
            )
            if self.pipeline is not None and self.device == "cuda":
                self.pipeline.to(torch.device("cuda"))
        except Exception as e:
            logger.error(f"Failed to load pyannote diarization pipeline: {e}")
            raise RuntimeError(
                f"Could not initialize Pyannote pipeline. Verify HF_TOKEN in .env and access to pyannote/speaker-diarization-3.1. Error: {e}"
            ) from e

    def diarize(
        self,
        audio_path: str | Path,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None
    ) -> DiarizationResult:
        """
        Runs speaker diarization on audio file.
        Returns list of speaker segments (SPEAKER_00, SPEAKER_01, etc.) with timestamps.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self.load_pipeline()

        start_time = time.time()

        kwargs = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        logger.info(f"Running speaker diarization on {audio_path.name}...")
        diarization = self.pipeline(str(audio_path), **kwargs)

        segments = []
        unique_speakers = set()

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            unique_speakers.add(speaker)
            segments.append(
                SpeakerSegment(
                    speaker=speaker,
                    start=round(turn.start, 2),
                    end=round(turn.end, 2)
                )
            )

        inference_time = time.time() - start_time
        logger.info(f"Diarization completed in {inference_time:.2f}s (Detected {len(unique_speakers)} speakers)")

        return DiarizationResult(
            segments=segments,
            num_speakers=len(unique_speakers),
            inference_time_seconds=round(inference_time, 2)
        )
