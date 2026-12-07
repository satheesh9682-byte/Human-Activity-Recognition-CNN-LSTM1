
from pathlib import Path
import cv2
import numpy as np
from model_utils import IMAGE_SIZE, NUM_FRAMES

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

def list_videos(dataset_dir="dataset"):
    root = Path(dataset_dir)
    items = []

    if not root.exists():
        return items

    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            for file in sorted(folder.iterdir()):
                if file.suffix.lower() in VIDEO_EXTENSIONS:
                    items.append((str(file), folder.name))

    return items

def sample_frames(video_path, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Cannot open video")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise ValueError("Video contains no frames")

    indices = np.linspace(
        0, total - 1, num_frames
    ).astype(int)

    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
            frames.append(frame)

    cap.release()

    if not frames:
        raise ValueError("Could not extract frames")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return np.asarray(frames, dtype=np.float32)
