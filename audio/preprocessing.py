import logging
from pathlib import Path
import torchaudio
import torch

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000

def preprocess_audio(input_path: str | Path, output_path: str | Path = None) -> Path:
    """
    Validates and processes audio input to ensure it is 16kHz mono WAV audio.
    
    Args:
        input_path: Path to input audio file (WAV, MP3, FLAC, etc.)
        output_path: Optional path to save processed WAV. If None, saves next to input.
        
    Returns:
        Path to standard 16kHz mono WAV file.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")
        
    try:
        waveform, sample_rate = torchaudio.load(str(input_path))
    except Exception as e:
        logger.error(f"Failed to load audio file {input_path}: {e}")
        raise ValueError(f"Could not read audio file: {e}") from e

    # Convert to mono if multi-channel
    if waveform.shape[0] > 1:
        logger.info(f"Converting audio from {waveform.shape[0]} channels to mono.")
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample to 16kHz if needed
    if sample_rate != TARGET_SAMPLE_RATE:
        logger.info(f"Resampling audio from {sample_rate} Hz to {TARGET_SAMPLE_RATE} Hz.")
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)
        sample_rate = TARGET_SAMPLE_RATE

    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_16k_mono.wav"
    else:
        output_path = Path(output_path)
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torchaudio.save(str(output_path), waveform, sample_rate)
    logger.info(f"Saved preprocessed audio to: {output_path}")
    
    return output_path

def get_audio_duration(file_path: str | Path) -> float:
    """
    Returns audio duration in seconds.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        return 0.0
    try:
        info = torchaudio.info(str(file_path))
        return info.num_frames / info.sample_rate
    except Exception as e:
        logger.error(f"Failed to get audio duration for {file_path}: {e}")
        return 0.0
