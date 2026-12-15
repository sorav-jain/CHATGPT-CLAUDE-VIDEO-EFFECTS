#!/usr/bin/env python3
"""Find when each word is spoken, so effects can land on the right word.

  python scripts/words.py video.mp4     -> prints "  3.42  word" lines and saves video.words.json

Uses faster-whisper on the CPU. It installs itself the first time (about a minute).
Set WHISPER_MODEL=small for better accuracy on noisy audio.
"""
import json
import os
import subprocess
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = sys.argv[1]
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Installing the speech-to-text model (one time)...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True)
        from faster_whisper import WhisperModel
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")
    segments, _ = model.transcribe(src, word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)})
    out = os.path.splitext(src)[0] + ".words.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(words, f, ensure_ascii=False, indent=0)
    for w in words:
        print(f"{w['s']:7.2f}  {w['w']}")
    print(f"\n{len(words)} words saved to {out}")


if __name__ == "__main__":
    main()
