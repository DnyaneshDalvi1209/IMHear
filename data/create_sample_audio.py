import math
import wave
import struct
from pathlib import Path

def create_sample_audio(filename="sample_meeting.wav"):
    """
    Generates a clean 16kHz mono 6-second test WAV audio file.
    """
    out_dir = Path(__file__).resolve().parent / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    sample_rate = 16000
    duration_sec = 6.0
    num_samples = int(sample_rate * duration_sec)

    with wave.open(str(out_path), "w") as wav:
        wav.setnchannels(1)  # Mono
        wav.setsampwidth(2)  # 16-bit
        wav.setframerate(sample_rate)

        for i in range(num_samples):
            t = float(i) / sample_rate
            # Speaker 1 tone (440 Hz) for first 3 seconds, Speaker 2 tone (880 Hz) for last 3 seconds
            freq = 440.0 if t < 3.0 else 880.0
            value = int(16000.0 * math.sin(2.0 * math.pi * freq * t))
            data = struct.pack("<h", value)
            wav.writeframes(data)

    print(f"Generated sample audio: {out_path} (Duration: {duration_sec}s)")
    return out_path

if __name__ == "__main__":
    create_sample_audio()
