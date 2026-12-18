import hashlib
import json

import cv2
import numpy as np

from funrec.utils.articulation_type import (
    ARTICULATION_TYPES,
    articulation_from_annotation,
    articulation_from_saved_prediction,
    get_articulation_source,
    get_gemini_api_key,
    normalise_articulation_type,
    save_articulation_result,
)
from funrec.utils.common import get_frame_ids

# Sent as the response schema, so the type can only be one of the two.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "articulation_type": {"type": "string", "enum": list(ARTICULATION_TYPES)},
        "object_label": {"type": "string"},
    },
    "required": ["articulation_type", "object_label"],
}
ANSWER_ATTEMPTS = 3  # how often Gemini is asked for an answer that can be used
REQUEST_TIMEOUT_MS = 120_000  # per HTTP request; the client retries timeouts, 429 and 5xx itself

# The task is the same for both kinds of video; only the description of the input differs.
PROMPT_TASK = (
    "How to read the images:\n"
    "- They are in time order and evenly spaced over the video. The part usually starts at rest, "
    "is moved, and is often moved back. It may therefore look closed in the first and last images "
    "and be displaced in only one or two images in between. One image that shows the part "
    "displaced is enough evidence.\n"
    "- The camera moves during the video, so the whole scene shifts from image to image. That is "
    "not part motion. Look for the part whose position changes relative to the object it belongs "
    "to.\n\n"
    "Task 1, articulation type. Decide from the image or images in which the part is furthest "
    "from its rest position:\n"
    "- 'revolute': the part turns about a hinge. One edge stays attached to the object while the "
    "opposite edge swings away, so the part stands at an angle to the surface it closes against "
    "and the gap between the part and the object is wedge-shaped. The hinge can be on a side "
    "(most doors) or at the bottom or top (oven and dishwasher doors, flaps, lids).\n"
    "- 'prismatic': the part slides straight without turning. Its front stays parallel to the "
    "surface it closes against and all of it moves by the same amount. Pulling it out shows the "
    "sides, the bottom or the contents of a box, tray or rack behind the front (drawers, pull-out "
    "racks, sliding doors).\n"
    "A flat panel that stands in front of its object with nothing box-like attached behind it is "
    "a hinged door seen while open, not a drawer. Doors of cabinets, fridges, freezers, ovens, "
    "microwaves, dishwashers, washing machines and rooms are hinged unless the images clearly "
    "show them sliding.\n\n"
    "Task 2, label. Name the moving part with a short everyday noun phrase, such as 'cabinet "
    "door', 'drawer', 'fridge door', 'oven door' or 'dishwasher rack'. The label is given as a "
    "text prompt to an image segmentation model that must find this part in the frames. So name "
    "the part that moves, not the whole object, use the name most people would use for what is "
    "seen, and add no colour, position or other description. The label must agree with the type: "
    "a part that turns is a door, lid or flap; a part that slides is a drawer, rack or tray, or a "
    "sliding door.\n\n"
    "Output: return ONLY a valid JSON object, with no markdown fences, prose, or explanation:\n"
    '{"articulation_type": "revolute" | "prismatic", "object_label": "<short noun phrase>"}'
)

PROMPT_REAL_VIDEO = (
    "You are an expert vision system for articulated object analysis.\n\n"
    "Input: frames from a real-world video in which a person moves one articulated part of an "
    "object, for example opens and closes a door or a drawer. Exactly one part moves. The "
    "person's hand is on or near that part while it moves, which helps to find it. The hand and "
    "the arm are not the part.\n\n"
) + PROMPT_TASK

PROMPT_SYNTHETIC_VIDEO = (
    "You are an expert vision system for articulated object analysis.\n\n"
    "Input: frames from a rendered (synthetic) video of an indoor scene in which one articulated "
    "part of an object moves, for example a door or a drawer opens and closes. Exactly one part "
    "moves. No person is shown: the part moves by itself, so nothing points at it. Compare the "
    "images and find the one part that is displaced relative to its object in some of them. "
    "Rendered objects can look plain: an appliance may be an untextured box, and an opened part "
    "may reveal an empty interior. Judge by geometry, that is whether the part tilts or stays "
    "parallel, not by texture or detail.\n\n"
) + PROMPT_TASK

PROMPTS = {"real": PROMPT_REAL_VIDEO, "synthetic": PROMPT_SYNTHETIC_VIDEO}


def compute_articulation_type(config, data_loader, interaction_id):
    """Write the articulation type and the object label to articulation_type/result.json.

    `model.articulation_type.source` chooses where they come from: "gemini" (default),
    "annotation" (ground-truth type and a part noun from the interaction description; no API
    call) or "saved" (type and label in predicted_interactions.json; no API call).
    """
    source = get_articulation_source(config)
    print(f"[articulation_type] Source: {source}")

    extra = {}
    if source == "annotation":
        articulation_type, object_label = articulation_from_annotation(data_loader, interaction_id)
        print("[articulation_type] Gemini is not called: the type is the ground-truth type and the "
              "label is written from the interaction description.")
    elif source == "saved":
        articulation_type, object_label = articulation_from_saved_prediction(data_loader, interaction_id)
        print("[articulation_type] Gemini is not called: type and label are read from "
              "predicted_interactions.json.")
    else:
        articulation_type, object_label = query_gemini(config, data_loader, interaction_id)
        extra.update(request_settings(config))

    print(f"[articulation_type] Result: type={articulation_type}, label={object_label}")
    result_path = save_articulation_result(config, articulation_type, object_label, source, **extra)
    print(f"[articulation_type] Saved to {result_path}")


def _gemini_model(config):
    return config.get("model", {}).get("articulation_type", {}).get("gemini_model", "gemini-3.8-flash")


def _num_images(config):
    return config.get("model", {}).get("articulation_type", {}).get("num_images", 8)


def _prompt(config):
    """The prompt for the kind of video, video_sequence.video_type ("real" or "synthetic")."""
    video_type = config.get("video_sequence", {}).get("video_type", "real")
    if video_type not in PROMPTS:
        raise ValueError(
            f"Unknown video_sequence.video_type: {video_type!r}. "
            f"Expected one of {sorted(PROMPTS)}."
        )
    return PROMPTS[video_type]


def request_settings(config):
    """The settings of the request that are saved with the answer in result.json."""
    return {
        "gemini_model": _gemini_model(config),
        "num_images": _num_images(config),
        "prompt_sha256": hashlib.sha256(_prompt(config).encode()).hexdigest(),
    }


def parse_gemini_answer(text):
    """(articulation_type, object_label) from Gemini's answer. Raises ValueError if it is unusable."""
    if not text or not text.strip():
        raise ValueError("Gemini returned no text")
    text = text.strip()
    if text.startswith("```"):  # a fenced block
        text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("```"))
    try:
        answer = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Gemini's answer is not JSON ({e}): {text[:200]!r}") from None
    if not isinstance(answer, dict):
        raise ValueError(f"Gemini's answer is not a JSON object: {text[:200]!r}")
    articulation_type = normalise_articulation_type(
        answer.get("articulation_type"), where=" in Gemini's answer")
    object_label = str(answer.get("object_label") or "").strip()
    if not object_label:
        raise ValueError(f"Gemini's answer has no object_label: {text[:200]!r}")
    return articulation_type, object_label


def ask_gemini(client, model, contents, attempts=ANSWER_ATTEMPTS):
    """Ask until the answer is usable, at most `attempts` times.

    HTTP errors are not handled here: the client retries timeouts, 429 and 5xx itself, and
    anything else (a bad key, a request that is too large) is raised as is.
    """
    from google.genai import types

    request = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=ANSWER_SCHEMA,
    )
    problem = None
    for attempt in range(1, attempts + 1):
        response = client.models.generate_content(model=model, contents=contents, config=request)
        print(f"[articulation_type] Raw response: {response.text}")
        try:
            return parse_gemini_answer(response.text)
        except ValueError as e:
            problem = e
            print(f"[articulation_type] Unusable answer (attempt {attempt}/{attempts}): {e}")
    raise RuntimeError(f"Gemini gave no usable answer in {attempts} attempts. Last problem: {problem}")


def query_gemini(config, data_loader, interaction_id, client=None):
    """Ask Gemini for the articulation type and a label of the moving part.

    The sampled frames go inline in the request as JPEG bytes.
    Returns (articulation_type, object_label), normalised.
    """
    from google.genai import types

    num_images = _num_images(config)
    gemini_model = _gemini_model(config)
    prompt = _prompt(config)
    print(f"[articulation_type] Using '{config.get('video_sequence', {}).get('video_type', 'real')}' prompt")

    # Get frames for this interaction
    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    N_frames = len(frame_ids)

    # Sample num_images frames uniformly
    if N_frames <= num_images:
        sampled_indices = list(range(N_frames))
    else:
        sampled_indices = np.linspace(0, N_frames - 1, num_images, dtype=int).tolist()
    sampled_frame_ids = [frame_ids[i] for i in sampled_indices]

    print(f"[articulation_type] Sampling {len(sampled_frame_ids)} frames from {N_frames} total")
    print(f"[articulation_type] Using Gemini model: {gemini_model}")

    images = []
    for frame_id in sampled_frame_ids:
        rgb = data_loader.load_color(frame_id=frame_id)
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError(f"Could not encode frame {frame_id} as JPEG.")
        images.append(types.Part.from_bytes(data=jpeg.tobytes(), mime_type="image/jpeg"))

    if client is None:
        from google import genai

        client = genai.Client(
            api_key=get_gemini_api_key(),
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(),  # 5 attempts, exponential backoff
            ),
        )

    print("[articulation_type] Querying Gemini...")
    return ask_gemini(client, gemini_model, [*images, prompt])
