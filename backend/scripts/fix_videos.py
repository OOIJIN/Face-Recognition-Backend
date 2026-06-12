import os
import subprocess

INPUT_ROOT = r"C:\Users\User\Desktop\FYP\Dataset\Face\face dataset\files"
OUTPUT_DIR = r"C:\Users\User\Desktop\FYP\Dataset\Face"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for root, dirs, files in os.walk(INPUT_ROOT):
    for file in files:
        if file.lower().endswith(".mp4"):
            input_path = os.path.join(root, file)

            # build unique output name using subfolder + filename
            relative_path = os.path.relpath(root, INPUT_ROOT)
            safe_prefix = relative_path.replace(os.sep, "_")
            name, _ = os.path.splitext(file)

            output_name = f"{safe_prefix}_{name}_fixed.mp4"
            output_path = os.path.join(OUTPUT_DIR, output_name)

            print(f"Processing: {input_path}")

            cmd = [
                "ffmpeg",
                "-y",
                "-err_detect", "ignore_err",
                "-i", input_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-profile:v", "high",
                "-level", "4.0",
                "-r", "30",
                "-c:a", "aac",
                output_path
            ]

            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("✅ All videos fixed and saved into ONE folder.")
