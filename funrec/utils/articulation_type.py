"""The articulation type and the object label of an interaction.

Both are written once, by the `articulation_type` step, to
`{output_dir}/articulation_type/result.json`, and every later step reads them from
there. `model.articulation_type.source` chooses where the step takes them from:

- "gemini" (default): Gemini is asked.
- "annotation": the ground-truth type of the dataset and a part noun written from the
  interaction description. No API call.
- "saved": the type and label in `predicted_interactions.json` in the folder of a recording
  without annotations: an earlier answer of Gemini, or values written by hand. No API call.

The file records its source.

Gemini's API key is read from the GEMINI_API_KEY environment variable.
"""
import json
import os
import re
from pathlib import Path

ARTICULATION_TYPES = ("prismatic", "revolute")
SOURCES = ("gemini", "annotation", "saved")
DEFAULT_SOURCE = "gemini"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

_RESULT_FILE = "result.json"
_HOW_TO_PRODUCE = (
    "Run the `articulation_type` step first. To run it without calling Gemini, set "
    "model.articulation_type.source to \"annotation\" (or pass --articulation_source annotation)."
)


# ------------------------------ config ------------------------------
def get_articulation_source(config) -> str:
    """The configured source of the articulation type and object label."""
    source = (config.get("model", {}).get("articulation_type") or {}).get("source", DEFAULT_SOURCE)
    if source not in SOURCES:
        raise ValueError(
            f"Unknown model.articulation_type.source: {source!r}. "
            f"Expected one of: {', '.join(SOURCES)}."
        )
    return source


def get_gemini_api_key() -> str:
    """Gemini's API key, from the GEMINI_API_KEY environment variable."""
    key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    if key:
        return key
    raise RuntimeError(
        f"No Gemini API key: set the {GEMINI_API_KEY_ENV} environment variable (INSTALL.md, section 5). "
        "To run without Gemini, set the articulation source to annotation "
        "(--articulation_source annotation), "
        "or to saved for a recording of your own whose predicted_interactions.json holds the type and label."
    )


def check_gemini_key(config) -> None:
    """Raise now, before any model is loaded, if Gemini will be asked and has no key."""
    if get_articulation_source(config) == "gemini":
        get_gemini_api_key()


def articulation_result_path(config) -> Path:
    subdir = config["output"].get("articulation_type", "articulation_type")
    return Path(config["output"]["output_dir"]) / subdir / _RESULT_FILE


# ------------------------------ result file ------------------------------
def normalise_articulation_type(articulation_type, where: str = "") -> str:
    art_type = str(articulation_type).strip().lower()
    if art_type not in ARTICULATION_TYPES:
        raise ValueError(
            f"Unexpected articulation type {articulation_type!r}{where}. "
            f"Expected one of: {', '.join(ARTICULATION_TYPES)}."
        )
    return art_type


def save_articulation_result(config, articulation_type, object_label, source, **extra) -> Path:
    """Write result.json. Raises before writing if the type is not prismatic or revolute."""
    result = {
        "articulation_type": normalise_articulation_type(articulation_type),
        "object_label": str(object_label).strip(),
        "source": source,
        **extra,
    }
    path = articulation_result_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return path


def load_articulation_result(config) -> dict:
    path = articulation_result_path(config)
    if not path.exists():
        raise FileNotFoundError(f"No articulation_type result at {path}. {_HOW_TO_PRODUCE}")
    with open(path, "r") as f:
        result = json.load(f)
    result["articulation_type"] = normalise_articulation_type(
        result.get("articulation_type"), where=f" in {path}")
    return result


def load_articulation_type(config) -> str:
    """The articulation type ("prismatic" or "revolute") that the articulation_type step wrote."""
    return load_articulation_result(config)["articulation_type"]


def resolve_object_text_query(config) -> str:
    """The SAM 3 text prompt for the interacted object.

    The label of the articulation_type step if it ran, else `model.object_segmentation.text_query`.
    Raises if neither gives one.
    """
    path = articulation_result_path(config)
    if path.exists():
        label = str(load_articulation_result(config).get("object_label", "")).strip()
        if label:
            print(f"[object_segmentation] Using object label from articulation_type: '{label}'")
            return label
    text_query = (config.get("model", {}).get("object_segmentation") or {}).get("text_query")
    if text_query:
        print(f"[object_segmentation] No articulation_type label at {path}, "
              f"using config text_query: '{text_query}'")
        return text_query
    raise RuntimeError(
        f"[object_segmentation] No text prompt for SAM 3: there is no articulation_type label at "
        f"{path} and model.object_segmentation.text_query is not set. {_HOW_TO_PRODUCE}"
    )


# ------------------------------ source: annotation ------------------------------
_PREPOSITION = (r"\b(of|on|in|below|under|above|next|to|located|between|at|from|directly|beside|"
                r"near|with|containing|that|by)\b|,")
_REVOLUTE_APPLIANCES = {
    "washing machine": "washing machine door",
    "dryer": "dryer door",
    "oven": "oven door",
    "stove": "oven door",
}


def part_label_from_description(description: str, articulation_type: str) -> str:
    """A short noun phrase for the moving part, written from the interaction description.

    Rule-based counterpart of the label Gemini gives. Descriptions that name the part ("Open the
    drawer below the sink") give that part. For those that name the object only ("open and close
    the bottom cabinet"), the articulation type decides between its door and its drawer.
    """
    prismatic = articulation_type == "prismatic"
    s = description.lower().strip()
    s = re.sub(r"^open and close\s+(the\s+)?", "", s)
    s = re.sub(r"^(pull open|pull out|pull down|lift up|lift open|open|close)\s+(the\s+)?", "", s)
    s = re.sub(r"\b(second|third)\s+(to top|from the (right|left))\b", "", s)
    m = re.search(_PREPOSITION, s)
    head = s[:m.start()] if m else s  # the noun phrase before the first preposition

    if s == "door":
        return "door"
    if "laptop" in s and "lid" in s:
        return "laptop lid"
    if "suitcase" in head:
        return "suitcase lid"
    if "lid" in head:
        if "headphones case" in s:
            return "case lid"
        if "pouch" in s:
            return "pouch lid"
        if "laundry basket" in s:
            return "basket lid"
        if re.search(r"\bbox\b", s):
            return "box lid"
        return "lid"
    if re.search(r"\bbox\b", head):
        return "box lid"
    if "wire basket" in head:
        return "wire basket"
    if "drawer" in head:
        return "drawer"
    if "pull-out" in head or "pantry" in head:
        return "pull-out cabinet"
    if "freezer" in head:
        return "freezer door"
    if "fridge" in head or "refrigerator" in head:
        return "fridge door"
    if "microwave" in head:
        return "microwave door"
    if "door" in head or "flap" in head:
        door_of = s[len(head):]
        if ("dishwasher" in head or door_of.startswith("of the dishwasher")
                or "door of the dishwasher" in s or "door of the integrated dishwasher" in s):
            return "dishwasher door"
        if (re.match(r"\s*of the (tall |built-in |under-counter |small |upper |lower )*(built-in )?"
                     r"(refrigerator|fridge)", door_of) or "under-counter fridge" in head):
            return "fridge door"
        if "oven door" in head:
            return "oven door"
        if "microwave" in door_of[:40]:
            return "microwave door"
        if "dryer" in door_of[:30]:
            return "dryer door"
        if "wardrobe" in head or "closet" in head:
            return "wardrobe door"
        return "cabinet door"
    if "dishwasher" in head:
        return "dishwasher rack" if prismatic else "dishwasher door"
    # The description names the object only.
    if prismatic:
        return "drawer"
    for appliance, label in _REVOLUTE_APPLIANCES.items():
        if appliance in head:
            return label
    return "cabinet door"


def articulation_from_annotation(data_loader, interaction_id: int):
    """(articulation type, object label) from the dataset annotations: the ground-truth type
    and a part noun written from the interaction description."""
    art_type = normalise_articulation_type(
        data_loader.get_part_articulation_params(interaction_id).articulation_type,
        where=f" in the annotation of interaction {interaction_id}")
    description = ""
    for interval in data_loader.get_interaction_intervals():
        if int(interval["interaction_id"]) == int(interaction_id):
            description = interval.get("description", "") or ""
            break
    return art_type, part_label_from_description(description, art_type)


# ------------------------------ source: saved ------------------------------
def articulation_from_saved_prediction(data_loader, interaction_id: int):
    """(articulation type, object label) from predicted_interactions.json of the recording."""
    if not data_loader.interactions_are_predicted:
        raise FileNotFoundError(
            f"The articulation source \"saved\" needs a recording whose interactions come from "
            f"predicted_interactions.json; {data_loader.root} is not one."
        )
    for interaction in data_loader.interactions:
        if int(interaction["interaction_id"]) == int(interaction_id):
            where = f" in predicted_interactions.json, interaction {interaction_id}"
            label = str(interaction.get("object_label") or "").strip()
            if not label:
                raise ValueError(f"No object_label{where}.")
            return normalise_articulation_type(interaction.get("articulation_type"), where=where), label
    raise ValueError(f"No interaction {interaction_id} in predicted_interactions.json of {data_loader.root}.")
