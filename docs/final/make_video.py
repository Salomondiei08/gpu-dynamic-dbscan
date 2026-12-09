"""Narrated explanation video: ElevenLabs voice-over of the speaker notes over the slides.

    ELEVENLABS_API_KEY=... python docs/final/make_video.py
    (render the slides first: powershell -File docs/final/render.ps1)

Output: docs/final/video/Final_Presentation_narrated.mp4 (+ subtitles .srt).
Audio clips are cached per slide text, so re-runs only pay for changed slides.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "Final_Presentation.pptx")
PNG = os.path.join(HERE, "png")
OUT = os.path.join(HERE, "video")
VOICE = os.environ.get("ELEVENLABS_VOICE", "cjVigY5qzO86Huf0OWal")   # Eric - smooth, trustworthy
MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")
PAD = 0.7                                                             # silence after each slide (s)

# Spoken forms for symbols the voice would misread.
SAY = [(r"\bDBSCAN\b", "DB-SCAN"), (r"\bIncDBSCAN\b", "Inc DB-SCAN"), (r"\bG-DBSCAN\b", "G DB-SCAN"),
       (r"\bFDBSCAN\b", "F DB-SCAN"), (r"\bcuML\b", "cu-M-L"), (r"\bMinPts\b", "min points"),
       (r"\bR_t\b", "R t"), (r"\bL_t\b", "L t"), (r"\bZ_t\b", "Z t"), (r"\bA_t\b", "A t"),
       (r"\bARI\b", "A-R-I"), (r"\bMiniLM\b", "Mini L-M"), (r"\btop-K\b", "top K"), (r"\bε\b", "epsilon")]


def spoken(note):
    t = re.sub(r"^About \d+ seconds\.\s*", "", note.strip())
    for a, b in SAY:
        t = re.sub(a, b, t)
    return t


def tts(text, path, key):
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
        data=json.dumps({"text": text, "model_id": MODEL,
                         "voice_settings": {"stability": 0.55, "similarity_boost": 0.75, "style": 0.1,
                                            "use_speaker_boost": True}}).encode(),
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())


def duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", path]).decode().strip())


def srt_time(s):
    h, m = int(s // 3600), int(s % 3600 // 60)
    return f"{h:02d}:{m:02d}:{s % 60:06.3f}".replace(".", ",")


def main():
    key = os.environ["ELEVENLABS_API_KEY"].strip()
    os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
    slides = list(Presentation(DECK).slides)
    segs, srt, t0 = [], [], 0.0
    for i, s in enumerate(slides, 1):
        img = os.path.join(PNG, f"s{i:02d}.png")
        if not os.path.exists(img):
            sys.exit(f"missing {img}: run render.ps1 first")
        text = spoken(s.notes_slide.notes_text_frame.text if s.has_notes_slide else "")
        h = hashlib.sha1(f"{VOICE}|{MODEL}|{text}".encode()).hexdigest()[:12]
        mp3 = os.path.join(OUT, "audio", f"s{i:02d}_{h}.mp3")
        if text and not os.path.exists(mp3):
            print(f"slide {i}: voicing {len(text)} chars", flush=True)
            tts(text, mp3, key)
        seg = os.path.join(OUT, "audio", f"seg{i:02d}.mp4")
        if text:
            d = duration(mp3) + PAD
            cmd = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", img, "-i", mp3,
                   "-af", f"apad=pad_dur={PAD}", "-t", f"{d:.3f}"]
        else:
            d = 3.0
            cmd = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", img, "-f", "lavfi",
                   "-i", "anullsrc=r=44100:cl=stereo", "-t", f"{d:.3f}"]
        cmd += ["-vf", "scale=1920:1080:flags=lanczos,format=yuv420p", "-r", "30", "-c:v", "libx264",
                "-tune", "stillimage", "-preset", "medium", "-crf", "18", "-c:a", "aac", "-b:a", "160k",
                "-ar", "44100", "-ac", "2", seg]
        subprocess.check_call(cmd)
        segs.append(seg)
        if text:
            srt.append(f"{len(srt) + 1}\n{srt_time(t0)} --> {srt_time(t0 + d - PAD)}\n{text}\n")
        t0 += d
    lst = os.path.join(OUT, "audio", "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        f.writelines(f"file '{os.path.basename(p)}'\n" for p in segs)
    final = os.path.join(OUT, "Final_Presentation_narrated.mp4")
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                           "-c", "copy", "-movflags", "+faststart", final])
    with open(final.replace(".mp4", ".srt"), "w", encoding="utf-8") as f:
        f.write("\n".join(srt))
    print(f"{final}  {t0 / 60:.1f} min, {len(segs)} slides")


if __name__ == "__main__":
    main()
