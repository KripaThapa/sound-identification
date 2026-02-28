import os
import subprocess

YOUTUBE_URLS = [
    "https://www.youtube.com/watch?v=q9ThkBYCAxM",
]

OUTPUT_DIR = "raw_audio"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_audio(url):
    print(f"Downloading audio from: {url}")
    subprocess.run([
        "yt-dlp",
        "-x",
        "--audio-format", "wav",
        "-o", f"{OUTPUT_DIR}/%(title)s.%(ext)s",
        url
    ], check=True)

def normalize_audio(input_path, output_path):
    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "16000",
        output_path
    ], check=True)

def process_all():
    for url in YOUTUBE_URLS:
        download_audio(url)

    for file in os.listdir(OUTPUT_DIR):
        if not file.endswith(".wav"):
            continue

        input_path = os.path.join(OUTPUT_DIR, file)
        output_path = os.path.join(OUTPUT_DIR, f"norm_{file}")

        normalize_audio(input_path, output_path)
        print(f"Normalized: {output_path}")

if __name__ == "__main__":
    process_all()
