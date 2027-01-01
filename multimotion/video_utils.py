"""Video I/O, resizing, mask overlay visualization, and comparison grid utilities."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


OBJECT_COLORS = [
    (255, 70, 70),    # Red
    (60, 170, 255),   # Blue
    (70, 230, 110),   # Green
    (255, 200, 50),   # Yellow
    (210, 90, 255),   # Purple
    (255, 130, 50),   # Orange
]


def load_video_frames(
    video_path: str,
    num_frames: int = 49,
    width: int = 704,
    height: int = 480,
) -> np.ndarray:
    """
    Load an MP4/GIF video or directory of frames and resample uniformly to
    (num_frames, height, width, 3) uint8 RGB.
    """
    p = Path(video_path)
    frames: List[np.ndarray] = []

    if p.is_dir():
        img_paths = sorted(
            [f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda x: x.name,
        )
        for img_p in img_paths:
            arr = np.array(Image.open(img_p).convert("RGB"))
            frames.append(arr)
    else:
        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            while True:
                ret, bgr = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
        if len(frames) == 0:
            reader = imageio.get_reader(str(p))
            for frame in reader:
                if frame.ndim == 2:
                    frame = np.stack([frame] * 3, axis=-1)
                frames.append(frame[..., :3].copy())
            reader.close()

    if len(frames) == 0:
        raise RuntimeError(f"Failed to read any frames from {video_path}")

    if len(frames) != num_frames:
        idxs = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
        frames = [frames[i] for i in idxs]

    resized = [
        cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA)
        for f in frames
    ]
    return np.stack(resized, axis=0).astype(np.uint8)


def save_video_mp4(frames_rgb: np.ndarray, output_path: str, fps: int = 16) -> str:
    """Save (F, H, W, 3) uint8 RGB numpy array to MP4 (via imageio-ffmpeg or PyAV)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_u8 = np.clip(frames_rgb, 0, 255).astype(np.uint8)
    try:
        writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1)
        for frame in frames_u8:
            writer.append_data(frame)
        writer.close()
    except Exception:
        # Fallback to PyAV
        import av

        container = av.open(str(out), mode="w")
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = int(frames_u8.shape[2])
        stream.height = int(frames_u8.shape[1])
        stream.pix_fmt = "yuv420p"
        for frame in frames_u8:
            av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    return str(out)


def overlay_masks_on_video(
    frames_rgb: np.ndarray,
    masks: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Overlay (K, F_m, H_m, W_m) boolean object masks onto (F, H, W, 3) video frames.
    Automatically resamples masks temporally and spatially to match `frames_rgb`.
    """
    vis = frames_rgb.astype(np.float32).copy()
    F_v, H_v, W_v = frames_rgb.shape[:3]
    K, F_m, H_m, W_m = masks.shape

    m_idxs = np.linspace(0, F_m - 1, F_v).round().astype(int) if F_m != F_v else np.arange(F_v)
    for k in range(K):
        color = np.array(OBJECT_COLORS[k % len(OBJECT_COLORS)], dtype=np.float32)
        for f_v, f_m in enumerate(m_idxs):
            mf = masks[k, f_m].astype(np.uint8)
            if (H_m, W_m) != (H_v, W_v):
                mf = cv2.resize(mf, (W_v, H_v), interpolation=cv2.INTER_NEAREST)
            mb = mf > 0
            if mb.any():
                vis[f_v, mb] = (1.0 - alpha) * vis[f_v, mb] + alpha * color
                contours, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis[f_v], contours, -1, color.tolist(), 2)
    return np.clip(vis, 0, 255).astype(np.uint8)


def save_filmstrip_grid(
    rows: Sequence[Tuple[str, np.ndarray]],
    output_path: str,
    frame_indices: Optional[Sequence[int]] = None,
    thumb_width: int = 260,
) -> str:
    """
    Create a publication-style comparison grid image (like Fig. 1 / Fig. 5 / Fig. 6):
    Each row is (label, frames_rgb[F, H, W, 3]), showing sampled frames horizontally.
    """
    assert len(rows) > 0
    F_len, H, W, _ = rows[0][1].shape
    if frame_indices is None:
        frame_indices = np.linspace(0, F_len - 1, 6, dtype=int).tolist()

    thumb_h = int(round(thumb_width * H / W))
    label_w = 180
    pad = 6
    header_h = 28

    total_w = label_w + len(frame_indices) * (thumb_width + pad) + pad
    total_h = header_h + len(rows) * (thumb_h + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for col, f_idx in enumerate(frame_indices):
        x0 = label_w + pad + col * (thumb_width + pad)
        draw.text((x0 + 4, 6), f"Frame {f_idx}", fill=(30, 30, 30))

    for r_idx, (label, vid) in enumerate(rows):
        y0 = header_h + pad + r_idx * (thumb_h + pad)
        # Wrap label if long
        lines = [label[i : i + 22] for i in range(0, len(label), 22)]
        for li, line in enumerate(lines[:4]):
            draw.text((8, y0 + 10 + li * 16), line, fill=(20, 20, 20))
        for col, f_idx in enumerate(frame_indices):
            f_clamped = min(f_idx, vid.shape[0] - 1)
            x0 = label_w + pad + col * (thumb_width + pad)
            img = Image.fromarray(vid[f_clamped]).resize((thumb_width, thumb_h), Image.BILINEAR)
            canvas.paste(img, (x0, y0))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out))
    return str(out)
