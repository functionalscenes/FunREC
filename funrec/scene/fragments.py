"""Scene mode, stage 1: split a full video into static and dynamic fragments.

A vision-language model watches the whole video once and returns every interaction with an
articulated part: where it starts and ends, the articulation type and a label of the part. The
frames between the interactions become static fragments. Everything is written to
`<output_dir>/<scene_id>/scene/fragments.json`, which the later stages read. The interactions that
Gemini found are also written to `predicted_interactions.json` next to it.

`scene.fragments.source` chooses where the interactions come from:

- "gemini" (default): the video is sent to Gemini.
- "annotation": the annotated intervals of the dataset, with the ground-truth type.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from funrec.compute_articulation_type import ANSWER_ATTEMPTS, PROMPT_TASK, REQUEST_TIMEOUT_MS
from funrec.utils.articulation_type import (
    ARTICULATION_TYPES, articulation_from_annotation, get_gemini_api_key, normalise_articulation_type)

FRAGMENTS_FILE = "fragments.json"
ANSWER_FILE = "gemini_answer.json"
PREDICTED_INTERACTIONS_FILE = "predicted_interactions.json"
TIME_FORMATS = ("frame_number", "timestamp")
# Largest request video, so that the request stays below 20 MB in base64.
MAX_VIDEO_BYTES = 14_000_000
CRF_VALUES = (26, 30, 34, 38)  # x264 quality, higher is smaller

# The type and label rules are those of the articulation_type step, worded for a video.
_TYPE_AND_LABEL = PROMPT_TASK[PROMPT_TASK.index("Task 1, articulation type."):PROMPT_TASK.index("Output:")]
_TYPE_AND_LABEL = (_TYPE_AND_LABEL
                   .replace("Task 1, articulation type. Decide from the image or images in which",
                            "Articulation type. Decide from the moment at which")
                   .replace("unless the images clearly show them", "unless the video clearly shows them")
                   .replace("Task 2, label.", "Label."))

PROMPT_INTRO = (
    "You are an expert vision system for articulated object analysis.\n\n"
    "Input: one continuous egocentric video of an indoor scene. A person walks through the scene "
    "and, one after the other, moves articulated parts of the furniture and appliances with the "
    "hand: they open a door, drawer, lid or flap, usually look at it while it is open, and usually "
    "close it again. Between two interactions they walk or look around without moving any part.\n\n"
    "Task: list every interaction, in time order.\n"
    "- One interaction is the whole handling of ONE part: opening it, the time it stays open, and "
    "closing it again belong to the same interaction. Do not report the opening and the closing "
    "separately.\n"
    "- Two different parts are two interactions, also when they look the same (the first and the "
    "second drawer of one cabinet), belong to the same object or follow each other without a "
    "pause.\n"
    "- An interaction starts shortly before the hand touches the part, while the part is still at "
    "rest and in view. It ends when the part is at rest again and the hand has let go of it.\n"
    "- The camera moves all the time. Camera motion, walking past furniture and touching or "
    "carrying loose things are not interactions.\n"
    "- Interactions do not overlap.\n\n"
)

PROMPT_TIME = {
    "frame_number": (
        "Time: the number of every frame is written in yellow in the top left corner of the image. "
        "Give the start and the end of each interaction as these frame numbers, read from the "
        "image.\n\n"),
    "timestamp": (
        "Time: give the start and the end of each interaction as time in the video, in the format "
        "MM:SS.s (minutes, seconds, tenths of a second).\n\n"),
}

PROMPT_OUTPUT = (
    "Description: one short sentence that says which part was moved, so that a person could find "
    "it in the room, for example 'Open the second drawer from the top, left of the oven'.\n\n"
    "Output: return ONLY a valid JSON object, with no markdown fences, prose or explanation."
)


# ------------------------------ settings ------------------------------
def fragment_settings(config) -> Dict:
    cfg = dict((config.get("scene") or {}).get("fragments") or {})
    cfg.setdefault("source", "gemini")
    cfg.setdefault("gemini_model",
                   (config["model"].get("articulation_type") or {}).get("gemini_model", "gemini-3.8-flash"))
    cfg.setdefault("gemini_video_fps", 5)
    cfg.setdefault("recording_fps", 15)
    cfg.setdefault("gemini_video_height", 480)
    cfg.setdefault("time_format", "timestamp")
    cfg.setdefault("media_resolution", "low")
    cfg.setdefault("max_static_frames", 60)
    cfg.setdefault("min_interaction_frames", 15)
    cfg.setdefault("pad_start", 15)
    cfg.setdefault("pad_end", 15)
    for key in ("pad_start", "pad_end"):
        if int(cfg[key]) != cfg[key] or cfg[key] < 0:
            raise ValueError(f"scene.fragments.{key} is {cfg[key]!r}; expected a number of frames, 0 or more.")
    if cfg["source"] not in ("gemini", "annotation"):
        raise ValueError(f"scene.fragments.source is {cfg['source']!r}; expected 'gemini' or 'annotation'.")
    if cfg["time_format"] not in TIME_FORMATS:
        raise ValueError(f"scene.fragments.time_format is {cfg['time_format']!r}; expected one of {TIME_FORMATS}.")
    return cfg


def build_prompt(time_format: str) -> str:
    return PROMPT_INTRO + PROMPT_TIME[time_format] + _TYPE_AND_LABEL + PROMPT_OUTPUT


def answer_schema(time_format: str) -> Dict:
    time_type = {"type": "integer"} if time_format == "frame_number" else {"type": "string"}
    item = {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "start": time_type,
            "end": time_type,
            "articulation_type": {"type": "string", "enum": list(ARTICULATION_TYPES)},
            "object_label": {"type": "string"},
        },
        "required": ["description", "start", "end", "articulation_type", "object_label"],
    }
    return {
        "type": "object",
        "properties": {"interactions": {"type": "array", "items": item}},
        "required": ["interactions"],
    }


# ------------------------------ video ------------------------------
def write_request_video(data_loader, path: Path, settings: Dict) -> List[int]:
    """The video that is sent, compressed until it fits into one request. Returns the frames it holds."""
    for crf in CRF_VALUES:
        frame_ids = _encode_video(data_loader, path, settings, crf)
        size = path.stat().st_size
        if size <= MAX_VIDEO_BYTES:
            return frame_ids
        print(f"[fragments] The video has {size / 1e6:.1f} MB at quality {crf}, above the limit of one request")
    raise RuntimeError(
        f"The video does not fit into {MAX_VIDEO_BYTES / 1e6:.0f} MB. "
        "Lower scene.fragments.gemini_video_fps or gemini_video_height.")


def _encode_video(data_loader, path: Path, settings: Dict, crf: int) -> List[int]:
    """Every n-th frame, small, with its frame number when asked for.

    It plays in real time, so a timestamp t is frame t * recording_fps.
    """
    step = max(1, round(settings["recording_fps"] / settings["gemini_video_fps"]))
    frame_ids = data_loader.frame_ids[::step]
    height = int(settings["gemini_video_height"])
    width = int(round(data_loader.intrinsics.width * height / data_loader.intrinsics.height / 2)) * 2
    fps = settings["recording_fps"] / step
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
         str(path)], stdin=subprocess.PIPE)
    for frame_id in frame_ids:
        image = cv2.imread(str(data_loader.get_color_filepath(frame_id)), cv2.IMREAD_REDUCED_COLOR_2)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        if settings["time_format"] == "frame_number":
            scale = height / 480
            cv2.rectangle(image, (0, 0), (int(118 * scale), int(40 * scale)), (0, 0, 0), -1)
            cv2.putText(image, f"{frame_id:05d}", (int(6 * scale), int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1 * scale, (0, 255, 255), max(1, round(2 * scale)), cv2.LINE_AA)
        writer.stdin.write(image.tobytes())
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {path}.")
    return frame_ids


# ------------------------------ Gemini ------------------------------
def _to_frame(value, time_format: str, recording_fps: float) -> int:
    if time_format == "frame_number":
        return int(value)
    parts = re.findall(r"\d+(?:\.\d+)?", str(value))
    if not parts:
        raise ValueError(f"not a time: {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return int(round(seconds * recording_fps))


def parse_answer(text: Optional[str], settings: Dict) -> List[Dict]:
    """Interactions of Gemini's answer, with integer frames. Raises ValueError if it is unusable."""
    if not text or not text.strip():
        raise ValueError("Gemini returned no text")
    try:
        answer = json.loads(re.sub(r"^```\w*\s*|\s*```$", "", text.strip()))
    except json.JSONDecodeError as e:
        raise ValueError(f"Gemini's answer is not JSON ({e}): {text[:200]!r}") from None
    if not isinstance(answer, dict) or not isinstance(answer.get("interactions"), list):
        raise ValueError(f"Gemini's answer has no list 'interactions': {text[:200]!r}")
    interactions = []
    for item in answer["interactions"]:
        label = str(item.get("object_label") or "").strip()
        if not label:
            raise ValueError(f"an interaction has no object_label: {item}")
        interactions.append({
            "frame_start": _to_frame(item["start"], settings["time_format"], settings["recording_fps"]),
            "frame_end": _to_frame(item["end"], settings["time_format"], settings["recording_fps"]),
            "articulation_type": normalise_articulation_type(item.get("articulation_type"), " in Gemini's answer"),
            "object_label": label,
            "description": str(item.get("description") or "").strip(),
        })
    return interactions


def request_record(settings: Dict) -> Dict:
    """What decides the answer besides the frames; stored with it, so that a saved answer is reused
    only for the same request."""
    keys = {"gemini_model": "gemini_model", "video_fps": "gemini_video_fps", "source_fps": "recording_fps",
            "video_height": "gemini_video_height", "time_format": "time_format",
            "media_resolution": "media_resolution"}  # name in the file: name of the setting
    return {**{name: settings[key] for name, key in keys.items()},
            "prompt_sha256": hashlib.sha256(build_prompt(settings["time_format"]).encode()).hexdigest()}


def query_gemini(config, data_loader, scene_dir: Path, client=None) -> Dict:
    """Ask Gemini for the interactions of the video. An answer on disk to the same request is used again."""
    settings = fragment_settings(config)
    request = request_record(settings)
    answer_path = scene_dir / ANSWER_FILE
    if answer_path.exists():
        saved = json.loads(answer_path.read_text())
        if saved.get("request") == request:
            print(f"[fragments] Using the saved answer in {answer_path}")
            return saved
        n = 1
        while (backup := answer_path.with_name(f"gemini_answer_backup{n}.json")).exists():
            n += 1
        answer_path.rename(backup)

    from google import genai
    from google.genai import types

    if client is None:
        client = genai.Client(
            api_key=get_gemini_api_key(),
            http_options=types.HttpOptions(timeout=3 * REQUEST_TIMEOUT_MS, retry_options=types.HttpRetryOptions()))

    video_path = scene_dir / "request_video.mp4"
    write_request_video(data_loader, video_path, settings)
    video = types.Part(
        inline_data=types.Blob(data=video_path.read_bytes(), mime_type="video/mp4"),
        video_metadata=types.VideoMetadata(fps=settings["gemini_video_fps"]))
    size = video_path.stat().st_size
    print(f"[fragments] Sending {size / 1e6:.1f} MB of video to {settings['gemini_model']}")
    video_path.unlink()

    contents = [video, build_prompt(settings["time_format"])]
    generate = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=answer_schema(settings["time_format"]),
        media_resolution=f"MEDIA_RESOLUTION_{settings['media_resolution'].upper()}")
    raw, problem = [], None
    for attempt in range(1, ANSWER_ATTEMPTS + 1):
        response = client.models.generate_content(
            model=settings["gemini_model"], contents=contents, config=generate)
        raw.append({"text": response.text})
        try:
            saved = {"request": request, "raw": raw, "interactions": parse_answer(response.text, settings)}
            answer_path.write_text(json.dumps(saved, indent=2))
            return saved
        except (ValueError, KeyError) as e:
            problem = e
            print(f"[fragments] Unusable answer (attempt {attempt}/{ANSWER_ATTEMPTS}): {e}")
    (scene_dir / "gemini_unusable.json").write_text(json.dumps({"request": request, "raw": raw}, indent=2))
    raise RuntimeError(f"Gemini gave no usable answer in {ANSWER_ATTEMPTS} attempts. Last problem: {problem}")


# ------------------------------ fragments ------------------------------
def clean_interactions(interactions: List[Dict], first: int, last: int, min_frames: int) -> List[Dict]:
    """Sorted, inside the video and free of overlap; two that overlap are cut halfway."""
    items = []
    for item in interactions:
        start, end = max(first, int(item["frame_start"])), min(last, int(item["frame_end"]))
        if end - start + 1 >= min_frames:
            items.append({**item, "frame_start": start, "frame_end": end})
    items.sort(key=lambda i: (i["frame_start"], i["frame_end"]))
    for a, b in zip(items[:-1], items[1:]):
        if b["frame_start"] <= a["frame_end"]:
            middle = (a["frame_end"] + b["frame_start"]) // 2
            a["frame_end"], b["frame_start"] = middle, middle + 1
    return [i for i in items if i["frame_end"] - i["frame_start"] + 1 >= min_frames]


def pad_interactions(interactions: List[Dict], first: int, last: int, pad_start: int,
                     pad_end: int) -> List[Dict]:
    """Every interval made longer by the two offsets, inside the video.

    The added frames show the part before the hand reaches it and after the hand has left it. Where
    two padded intervals meet, the gap between them is divided, so that no interval reaches into the
    unpadded one of its neighbour. Expects the output of clean_interactions.
    """
    items = [{**i, "frame_start": max(first, i["frame_start"] - pad_start),
              "frame_end": min(last, i["frame_end"] + pad_end)} for i in interactions]
    for k in range(len(items) - 1):
        a, b = items[k], items[k + 1]
        if b["frame_start"] <= a["frame_end"]:
            middle = (a["frame_end"] + b["frame_start"]) // 2
            middle = min(max(middle, interactions[k]["frame_end"]), interactions[k + 1]["frame_start"] - 1)
            a["frame_end"], b["frame_start"] = middle, middle + 1
    return items


def save_predicted_interactions(path: Path, interactions: List[Dict], settings: Dict) -> None:
    """The interactions as they are used, offsets included, in the form that toolkit.dataset reads for a
    recording without annotations. Gemini's own times stay in gemini_answer.json."""
    path.write_text(json.dumps({
        "source": "gemini",
        "gemini_model": settings["gemini_model"],
        "pad_start": settings["pad_start"],
        "pad_end": settings["pad_end"],
        "interactions": [{
            "interaction_id": k,
            "frame_start": f"{i['frame_start']:05d}",
            "frame_end": f"{i['frame_end']:05d}",
            **{key: i[key] for key in ("description", "articulation_type", "object_label")},
        } for k, i in enumerate(interactions, start=1)],
    }, indent=2) + "\n")


def build_fragments(interactions: List[Dict], frame_ids: List[int], frame_every: int,
                    max_static_frames: int) -> List[Dict]:
    """Fragments that cover the video, each with the list of frames it is processed on.

    A dynamic fragment has exactly the frames that the single-interaction mode uses for the same
    interval. A static fragment fills the gap and also holds the last frame of the fragment before
    it and the first frame of the one after it. Neighbouring fragments thus always share a frame,
    whose two poses give the transform between them without any matching.
    """
    fragments: List[Dict] = []

    def add(kind, frames, **extra):
        fragments.append({"fragment_id": len(fragments), "type": kind, "frames": frames, **extra})

    def add_static(frames):
        if len(frames) < 2:
            return
        pieces = max(1, -(-(len(frames) - 1) // max_static_frames))
        cuts = [round(i * (len(frames) - 1) / pieces) for i in range(pieces + 1)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            add("static", frames[a:b + 1])

    available = set(frame_ids)
    previous = None  # last frame that is covered
    for k, item in enumerate(interactions, start=1):
        frames = [f for f in range(item["frame_start"], item["frame_end"] + 1, frame_every)
                  if f in available]
        if len(frames) < 2:
            continue
        begin = frame_ids[0] if previous is None else previous
        gap = [f for f in range(begin, frames[0], frame_every) if f in available]
        if gap:
            add_static(gap + [frames[0]])
        add("dynamic", frames, interaction_id=int(item.get("interaction_id", k)),
            **{key: item[key] for key in ("articulation_type", "object_label", "description", "status")
               if key in item})
        previous = frames[-1]
    begin = frame_ids[0] if previous is None else previous
    add_static([f for f in range(begin, frame_ids[-1] + 1, frame_every) if f in available])
    return fragments


def interactions_from_annotation(data_loader) -> List[Dict]:
    items = []
    for interval in data_loader.get_interaction_intervals(as_int=True):
        item = {"interaction_id": interval["interaction_id"], "frame_start": interval["start"],
                "frame_end": interval["end"], "description": interval["description"], "status": interval["status"]}
        try:
            item["articulation_type"], item["object_label"] = articulation_from_annotation(
                data_loader, interval["interaction_id"])
        except FileNotFoundError:  # excluded interactions have no part files
            pass
        items.append(item)
    return items


def compute_fragments(config, data_loader, scene_dir: Path, client=None) -> Dict:
    settings = fragment_settings(config)
    scene_dir.mkdir(parents=True, exist_ok=True)
    result = {"source": settings["source"]}
    if settings["source"] == "annotation":
        interactions = interactions_from_annotation(data_loader)
    else:
        answer = query_gemini(config, data_loader, scene_dir, client)
        result["request"] = answer["request"]
        interactions = answer["interactions"]
    first, last = data_loader.frame_ids[0], data_loader.frame_ids[-1]
    interactions = clean_interactions(interactions, first, last, settings["min_interaction_frames"])
    if settings["source"] == "gemini":  # annotated intervals are used as they are
        interactions = pad_interactions(interactions, first, last, settings["pad_start"], settings["pad_end"])
        save_predicted_interactions(scene_dir / PREDICTED_INTERACTIONS_FILE, interactions, settings)
    video_cfg = config["video_sequence"]
    result["fragments"] = build_fragments(
        interactions, data_loader.frame_ids, video_cfg["frame_every"],
        settings["max_static_frames"])
    (scene_dir / FRAGMENTS_FILE).write_text(json.dumps(result, indent=1))
    dynamic = [f for f in result["fragments"] if f["type"] == "dynamic"]
    print(f"[fragments] {len(dynamic)} dynamic and {len(result['fragments']) - len(dynamic)} static fragments")
    for f in dynamic:
        print(f"  {f['interaction_id']:3d}  {f['frames'][0]:05d}-{f['frames'][-1]:05d}  "
              f"{f.get('articulation_type', '?'):9s}  {f.get('object_label', '?')}: {f.get('description', '')}")
    return result


def load_fragments(scene_dir: Path) -> Dict:
    path = Path(scene_dir) / FRAGMENTS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the fragments stage first.")
    return json.loads(path.read_text())
