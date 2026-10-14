import tempfile
from pathlib import Path
import pytest
import torch
import torchaudio

from audio.preprocessing import preprocess_audio, get_audio_duration, TARGET_SAMPLE_RATE

def test_preprocess_audio():
    # Create temporary 44.1kHz stereo audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    sample_rate = 44100
    duration_sec = 2.0
    num_frames = int(sample_rate * duration_sec)
    
    # 2 channels (stereo)
    dummy_waveform = torch.sin(torch.linspace(0, 440 * 2 * 3.14159 * duration_sec, num_frames)).unsqueeze(0).repeat(2, 1)
    torchaudio.save(str(tmp_path), dummy_waveform, sample_rate)

    out_path = preprocess_audio(tmp_path)
    
    assert out_path.exists()
    
    info = torchaudio.info(str(out_path))
    assert info.sample_rate == TARGET_SAMPLE_RATE
    assert info.num_channels == 1

    duration = get_audio_duration(out_path)
    assert abs(duration - duration_sec) < 0.1

    if tmp_path.exists():
        tmp_path.unlink()
    if out_path.exists():
        out_path.unlink()
