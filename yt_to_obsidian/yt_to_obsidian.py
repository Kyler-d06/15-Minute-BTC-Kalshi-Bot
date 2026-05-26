#!/usr/bin/env python3
"""
YouTube -> Obsidian markdown converter.

Downloads a YouTube video and turns it into a single Obsidian note that
captures BOTH the auditory track (a timestamped transcript) and the visual
track (keyframes pulled from the video, optionally described by a local
vision model). The note is structured so an agentic loop can read the vault
and "learn" from the video.

Pipeline:
  1. Download video + audio with yt-dlp (ffmpeg is used to merge/decode).
  2. Transcribe audio locally with faster-whisper (GPU if available), or pull
     YouTube's existing captions with --prefer-captions.
  3. Extract keyframes with ffmpeg (scene-change detection or fixed interval).
  4. (optional) Describe each keyframe with a local VLM via --describe.
  5. Write an Obsidian note: YAML frontmatter, an interleaved visual+auditory
     timeline, and the full transcript. Frames are saved to a sibling
     "<note>-frames/" folder and embedded with relative links.

Tuned for a single ~8 GB GPU (e.g. RTX 5050) + lots of RAM: faster-whisper
large-v3 in float16 and a small VLM (moondream2) both fit, and they run
sequentially so they never share VRAM.

Setup (run on your own machine -- needs network, ffmpeg, and ideally a GPU):
    pip install -r requirements.txt
    # for GPU VLM descriptions also install a CUDA build of torch
    # and make sure `ffmpeg` is on PATH

Example:
    python yt_to_obsidian.py "https://youtu.be/XFocx6K4Ers" \
        --vault "/path/to/ObsidianVault" --subdir YouTube --describe
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Optional


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[yt2obsidian] {msg}", flush=True)


def fail(msg: str) -> "None":
    print(f"[yt2obsidian] ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        fail("ffmpeg not found on PATH. Install it (https://ffmpeg.org) and retry.")


def hms(seconds: float) -> str:
    """Seconds -> HH:MM:SS (always includes hours for stable sorting)."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def slugify(text: str, max_len: int = 80) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text).strip("-")
    return (text or "video")[:max_len]


def parse_video_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:youtu\.be/)([\w-]{11})",
        r"(?:youtube\.com/watch\?[^ ]*v=)([\w-]{11})",
        r"(?:youtube\.com/(?:embed|shorts|live)/)([\w-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


# --------------------------------------------------------------------------- #
# 1. Download
# --------------------------------------------------------------------------- #
def download_video(url: str, workdir: Path, max_height: int) -> tuple[Path, dict]:
    try:
        import yt_dlp  # noqa: WPS433 (lazy import: heavy + optional)
    except ImportError:
        fail("yt-dlp not installed. Run: pip install -r requirements.txt")

    workdir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": (
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/best"
        ),
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }
    log(f"downloading video (max {max_height}p) ...")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = Path(ydl.prepare_filename(info))

    # prepare_filename may report the pre-merge extension; find the real file.
    if not filename.exists():
        candidates = sorted(workdir.glob(f"{info['id']}.*"))
        media = [c for c in candidates if c.suffix.lower() in {".mp4", ".mkv", ".webm"}]
        if not media:
            fail(f"download finished but no media file found in {workdir}")
        filename = media[0]
    log(f"downloaded -> {filename.name}")
    return filename, info


# --------------------------------------------------------------------------- #
# 2. Transcript (auditory track)
# --------------------------------------------------------------------------- #
def transcribe_whisper(
    media: Path, model_name: str, device: str, compute_type: str
) -> tuple[list[dict], dict]:
    try:
        from faster_whisper import WhisperModel  # noqa: WPS433
    except ImportError:
        fail("faster-whisper not installed. Run: pip install -r requirements.txt")

    log(f"transcribing with faster-whisper '{model_name}' on {device} ({compute_type}) ...")
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, info = model.transcribe(str(media), vad_filter=True)
    out: list[dict] = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            out.append({"start": seg.start, "end": seg.end, "text": text})
    log(f"transcript: {len(out)} segments (detected language: {info.language})")
    return out, {"language": info.language}


def transcribe_captions(video_id: str, languages: list[str]) -> list[dict]:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # noqa: WPS433
    except ImportError:
        fail("youtube-transcript-api not installed. Run: pip install -r requirements.txt")

    log(f"fetching YouTube captions ({', '.join(languages)}) ...")
    raw = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    out = [
        {
            "start": r["start"],
            "end": r["start"] + r.get("duration", 0.0),
            "text": r["text"].strip().replace("\n", " "),
        }
        for r in raw
        if r["text"].strip()
    ]
    log(f"captions: {len(out)} segments")
    return out


# --------------------------------------------------------------------------- #
# 3. Keyframes (visual track)
# --------------------------------------------------------------------------- #
def _run_ffmpeg(args: list[str], capture: bool = False) -> str:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        fail(f"ffmpeg failed:\n{proc.stderr[-2000:]}")
    return proc.stderr if capture else ""


def _thin_frames(frames: list[dict], max_frames: int) -> list[dict]:
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    return [frames[int(i * step)] for i in range(max_frames)]


def extract_frames_interval(video: Path, outdir: Path, interval: int) -> list[dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    pattern = outdir / "frame-%04d.jpg"
    log(f"extracting a frame every {interval}s ...")
    _run_ffmpeg(["-i", str(video), "-vf", f"fps=1/{interval}", "-q:v", "3", str(pattern)])
    frames = sorted(outdir.glob("frame-*.jpg"))
    return [{"time": i * interval, "path": p} for i, p in enumerate(frames)]


def extract_frames_scene(
    video: Path, outdir: Path, threshold: float, max_frames: int
) -> list[dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    pattern = outdir / "frame-%04d.jpg"
    log(f"extracting scene-change frames (threshold {threshold}) ...")
    stderr = _run_ffmpeg(
        [
            "-i",
            str(video),
            "-vf",
            f"select='gt(scene,{threshold})',showinfo",
            "-vsync",
            "vfr",
            "-q:v",
            "3",
            str(pattern),
        ],
        capture=True,
    )
    times = [float(t) for t in re.findall(r"pts_time:([\d.]+)", stderr)]
    frames = sorted(outdir.glob("frame-*.jpg"))
    if not frames:
        log("no scene changes detected; falling back to 30s interval frames")
        return extract_frames_interval(video, outdir, 30)

    # showinfo lines are emitted in output order, so align by index.
    pairs = []
    for i, fpath in enumerate(frames):
        t = times[i] if i < len(times) else (times[-1] if times else i * 0.0)
        pairs.append({"time": t, "path": fpath})

    if max_frames > 0 and len(pairs) > max_frames:
        kept = set(id(f) for f in _thin_frames(pairs, max_frames))
        for f in pairs:
            if id(f) not in kept:
                f["path"].unlink(missing_ok=True)
        pairs = [f for f in pairs if id(f) in kept]
        log(f"thinned to {len(pairs)} frames (max-frames={max_frames})")
    return pairs


# --------------------------------------------------------------------------- #
# 4. Optional visual descriptions (local VLM)
# --------------------------------------------------------------------------- #
def describe_frames(frames: list[dict], model_name: str, device: str) -> None:
    if not frames:
        return
    try:
        from PIL import Image  # noqa: WPS433
        from transformers import AutoModelForCausalLM  # noqa: WPS433
    except ImportError:
        fail("--describe needs transformers + pillow. Run: pip install -r requirements.txt")

    log(f"loading vision model '{model_name}' on {device} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map={"": device},
    )
    prompt = "Describe what is shown in this frame from a video, in 1-2 sentences."
    for idx, frame in enumerate(frames, 1):
        try:
            image = Image.open(frame["path"]).convert("RGB")
            encoded = model.encode_image(image)
            frame["description"] = model.query(encoded, prompt)["answer"].strip()
        except Exception as exc:  # noqa: BLE001 (one bad frame shouldn't abort the run)
            frame["description"] = f"(description failed: {exc})"
        log(f"described frame {idx}/{len(frames)}")


# --------------------------------------------------------------------------- #
# 5. Build the Obsidian note
# --------------------------------------------------------------------------- #
def _yaml_escape(value: str) -> str:
    return value.replace('"', '\\"')


def build_markdown(
    info: dict,
    segments: list[dict],
    frames: list[dict],
    transcript_source: str,
    url: str,
) -> str:
    video_id = info.get("id", "")
    title = info.get("title", "Untitled video")
    channel = info.get("uploader") or info.get("channel") or "unknown"
    duration = info.get("duration") or 0
    upload = info.get("upload_date")  # YYYYMMDD
    upload_fmt = (
        f"{upload[0:4]}-{upload[4:6]}-{upload[6:8]}" if upload and len(upload) == 8 else ""
    )

    def ts_link(seconds: float) -> str:
        return f"https://youtu.be/{video_id}?t={int(seconds)}"

    frames = sorted(frames, key=lambda f: f["time"])

    lines: list[str] = []

    # --- frontmatter ---
    lines += [
        "---",
        f'title: "{_yaml_escape(title)}"',
        "source: youtube",
        f"url: {url}",
        f"video_id: {video_id}",
        f'channel: "{_yaml_escape(channel)}"',
        f'upload_date: {upload_fmt}' if upload_fmt else "upload_date:",
        f"duration: {hms(duration)}",
        f"transcript_source: {transcript_source}",
        f"fetched: {date.today().isoformat()}",
        "tags: [youtube, video-note, transcript]",
        "---",
        "",
        f"# {title}",
        "",
        f"> [!info] Source"
        f"\n> **Channel:** {channel}"
        f"\n> **Duration:** {hms(duration)}"
        f"\n> **Link:** {url}",
        "",
        "## Summary",
        "",
        "<!-- Agent: fill this in from the timeline and transcript below. -->",
        "",
    ]

    # --- interleaved visual + auditory timeline ---
    lines += ["## Visual + Auditory Timeline", ""]
    rel_dir = f"{video_id or slugify(title)}-frames"
    if not frames:
        lines += ["_No keyframes extracted._", ""]
    for i, frame in enumerate(frames):
        start = frame["time"]
        end = frames[i + 1]["time"] if i + 1 < len(frames) else None
        lines.append(f"### [{hms(start)}]({ts_link(start)})")
        lines.append("")
        lines.append(f"![{hms(start)}]({rel_dir}/{frame['path'].name})")
        lines.append("")
        if frame.get("description"):
            lines.append(f"**Visual:** {frame['description']}")
            lines.append("")
        spoken = [
            s["text"]
            for s in segments
            if s["start"] >= start and (end is None or s["start"] < end)
        ]
        if spoken:
            lines.append("**Spoken:** " + " ".join(spoken))
            lines.append("")

    # --- full transcript ---
    lines += ["## Full Transcript", ""]
    if not segments:
        lines += ["_No transcript available._", ""]
    for seg in segments:
        lines.append(f"**[{hms(seg['start'])}]({ts_link(seg['start'])})** {seg['text']}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Device selection
# --------------------------------------------------------------------------- #
def pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert a YouTube video into an Obsidian note (visual + auditory).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("url", help="YouTube video URL")
    p.add_argument("--vault", default="./vault", help="Path to your Obsidian vault")
    p.add_argument("--subdir", default="YouTube", help="Subfolder in the vault for notes")
    p.add_argument("--workdir", default="./.yt2obsidian-cache", help="Scratch dir for downloads")
    p.add_argument("--max-height", type=int, default=1080, help="Max video resolution to fetch")
    p.add_argument("--keep-video", action="store_true", help="Keep the downloaded video file")

    # transcript
    p.add_argument("--prefer-captions", action="store_true",
                   help="Use YouTube captions if present instead of Whisper")
    p.add_argument("--whisper-model", default="large-v3", help="faster-whisper model name")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="Compute device for Whisper/VLM")
    p.add_argument("--compute-type", default="auto",
                   help="faster-whisper compute type (auto -> float16 on cuda, int8 on cpu)")
    p.add_argument("--caption-langs", default="en",
                   help="Comma-separated caption language preference")

    # frames
    p.add_argument("--frames", default="scene", choices=["scene", "interval"],
                   help="Keyframe extraction mode")
    p.add_argument("--interval", type=int, default=30, help="Seconds between frames (interval mode)")
    p.add_argument("--scene-threshold", type=float, default=0.4,
                   help="Scene-change sensitivity, 0-1 (lower = more frames)")
    p.add_argument("--max-frames", type=int, default=60,
                   help="Cap on extracted frames (0 = unlimited)")

    # descriptions
    p.add_argument("--describe", action="store_true",
                   help="Describe each frame with a local vision model")
    p.add_argument("--vlm-model", default="vikhyatk/moondream2",
                   help="HuggingFace VLM used for --describe")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    require_ffmpeg()

    video_id = parse_video_id(args.url)
    workdir = Path(args.workdir).expanduser().resolve()
    vault = Path(args.vault).expanduser().resolve()
    notes_dir = vault / args.subdir
    notes_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    compute_type = args.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    # 1. download
    media, info = download_video(args.url, workdir, args.max_height)
    video_id = info.get("id", video_id) or slugify(info.get("title", "video"))

    # 2. transcript
    transcript_source = "whisper"
    segments: list[dict] = []
    if args.prefer_captions and video_id:
        try:
            segments = transcribe_captions(video_id, args.caption_langs.split(","))
            transcript_source = "youtube-captions"
        except Exception as exc:  # noqa: BLE001
            log(f"captions unavailable ({exc}); falling back to Whisper")
    if not segments:
        segments, _ = transcribe_whisper(media, args.whisper_model, device, compute_type)
        transcript_source = "whisper"

    # 3. frames
    frames_dir = notes_dir / f"{video_id}-frames"
    if args.frames == "scene":
        frames = extract_frames_scene(media, frames_dir, args.scene_threshold, args.max_frames)
    else:
        frames = _thin_frames(
            extract_frames_interval(media, frames_dir, args.interval), args.max_frames
        )

    # 4. optional descriptions
    if args.describe:
        describe_frames(frames, args.vlm_model, device)

    # 5. write note
    markdown = build_markdown(info, segments, frames, transcript_source, args.url)
    note_path = notes_dir / f"{slugify(info.get('title', video_id))}.md"
    note_path.write_text(markdown, encoding="utf-8")
    log(f"wrote note -> {note_path}")
    log(f"frames     -> {frames_dir} ({len(frames)} images)")

    if not args.keep_video:
        media.unlink(missing_ok=True)
        log("removed cached video (use --keep-video to keep it)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
