"""Create an ElevenLabs instant voice clone from a sample of your own voice.

    ELEVENLABS_API_KEY=... python docs/final/clone_voice.py path/to/sample.mp3 [name]

Prints the new voice_id; pass it to make_video.py with ELEVENLABS_VOICE=<id>.
"""
import json
import os
import sys
import urllib.request
import uuid


def main():
    sample = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "Salomon Diei"
    key = os.environ["ELEVENLABS_API_KEY"].strip()
    b = uuid.uuid4().hex
    parts = []
    for field, value in (("name", name), ("description", "My own voice, for my course presentation"),
                         ("remove_background_noise", "true")):
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n{value}\r\n'.encode())
    with open(sample, "rb") as f:
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="{os.path.basename(sample)}"'
                     f'\r\nContent-Type: audio/mpeg\r\n\r\n'.encode() + f.read() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request("https://api.elevenlabs.io/v1/voices/add", data=b"".join(parts),
                                 headers={"xi-api-key": key, "Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            print(json.load(r)["voice_id"])
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")


if __name__ == "__main__":
    main()
