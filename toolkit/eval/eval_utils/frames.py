"""The frame check shared by every task of the evaluator."""

MAX_LISTED_FRAMES = 5


def require_every_gt_frame(gt_frames, pred_frames, what, frame_start, frame_end, frame_every):
    """Raise ValueError unless every GT frame of the scored window has a prediction.

    Scores are averages over the GT frames, so each of them needs a prediction.
    """
    missing = sorted(set(gt_frames) - set(pred_frames))
    if not missing:
        return
    listed = ", ".join(f"{f:05d}" for f in missing[:MAX_LISTED_FRAMES])
    if len(missing) > MAX_LISTED_FRAMES:
        listed += ", ..."
    raise ValueError(
        f"{what}: {len(missing)} of {len(set(gt_frames))} GT frames in [{frame_start}, "
        f"{frame_end}] (every {frame_every}) have no prediction: {listed}. Every GT frame "
        f"must be predicted. If the method ran on another frame sampling, set --frame_every "
        f"to the value it used."
    )
