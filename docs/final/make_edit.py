"""Final video edit: intro clip + slides + ending clip, as one 1920x1080 MP4.

    python docs/final/make_edit.py                       # draft: slides timed by their notes, no voice
    python docs/final/make_edit.py --audio voice.wav --times times.json
        times.json = list of slide start times in seconds inside voice.wav (one per slide shown)

Slides come from docs/final/video/slides/sNN.png (export them from the current PowerPoint first).
The appendix (last slide) is not shown.
"""
import argparse
import glob
import json
import os
import subprocess

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.join(HERE, "video")
ATT = r"C:\Users\salomon\.t3\userdata\attachments"
INTRO = os.path.join(ATT, "c507fba6-f61a-4c63-a2bd-4474abde5165-0a720ed8-2cd4-4675-bd2a-25967a44b2ed-mov.mov")
ENDING = os.path.join(ATT, "c507fba6-f61a-4c63-a2bd-4474abde5165-d5c63a37-fcb0-47ba-8faf-bad74134c5df-mov.mov")
W, H, FPS, WPM = 1920, 1080, 30, 140
FADE = 0.4


def run(cmd):
    subprocess.run(cmd, check=True)


def clip(src, dst):
    """Camera clip (3:2) centred on a blurred copy of itself, 16:9, fades in and out."""
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", src]).decode())
    vf = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=30:5,"
          f"eq=brightness=-0.08[bg];[b]scale=-2:{H}[fg];[bg][fg]overlay=(W-w)/2:0,fps={FPS},format=yuv420p,"
          f"fade=in:0:{int(FADE*FPS)},fade=out:st={dur-FADE:.2f}:d={FADE}[v]")
    af = f"aresample=48000,highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,pan=stereo|c0=c0|c1=c0,afade=in:d=0.15,afade=out:st={dur-0.3:.2f}:d=0.3"
    run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter_complex", vf, "-map", "[v]", "-map", "0:a", "-af", af,
         "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "aac", "-b:a", "192k", dst])


def slides_part(dst, durations, audio=None, start=0.0):
    """One still image per slide, each shown for its duration, with the voice (or silence) under it."""
    pngs = sorted(glob.glob(os.path.join(VID, "slides", "s*.png")))[:len(durations)]
    ins = []
    for p, d in zip(pngs, durations):
        ins += ["-loop", "1", "-framerate", str(FPS), "-t", f"{d:.3f}", "-i", p]
    total = sum(durations)
    n = len(pngs)
    a_in = (["-ss", f"{start:.3f}", "-t", f"{total:.3f}", "-i", audio] if audio
            else ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
    fc = ("".join(f"[{k}:v]scale={W}:{H},setsar=1,format=yuv420p[s{k}];" for k in range(n))
          + "".join(f"[s{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0,fps={FPS},"
          f"fade=in:0:{int(FADE*FPS)},fade=out:st={total-FADE:.2f}:d={FADE}[v];"
          f"[{n}:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo"
          + (",loudnorm=I=-16:TP=-1.5" if audio else "") + "[a]")
    run(["ffmpeg", "-v", "error", "-y", *ins, *a_in, "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
         "-t", f"{total:.3f}", "-c:v", "libx264", "-crf", "18", "-tune", "stillimage",
         "-c:a", "aac", "-b:a", "192k", dst])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio"); ap.add_argument("--times")
    a = ap.parse_args()
    os.makedirs(VID, exist_ok=True)
    notes = [s.notes_slide.notes_text_frame.text for s in Presentation(os.path.join(HERE, "Final_Presentation.pptx")).slides]
    notes = notes[:-1]                                        # appendix is not shown
    if a.audio:
        t = json.load(open(a.times))
        end = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", a.audio]).decode())
        durations = [b - s for s, b in zip(t, t[1:] + [end])]
        start = t[0]
    else:
        durations = [max(3.0, len(n.split()) / WPM * 60 + 1.0) for n in notes]
        start = 0.0
    parts = [os.path.join(VID, f"part{i}.mp4") for i in range(3)]
    clip(INTRO, parts[0])
    slides_part(parts[1], durations, a.audio, start)
    clip(ENDING, parts[2])
    out = os.path.join(VID, "Final_Presentation_edit.mp4" if a.audio else "Final_Presentation_draft.mp4")
    run(["ffmpeg", "-v", "error", "-y", *sum((["-i", p] for p in parts), []), "-filter_complex",
         "[0:v][0:a][1:v][1:a][2:v][2:a]concat=n=3:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", out])
    print("saved", out, f"{sum(durations):.0f}s of slides")


if __name__ == "__main__":
    main()
