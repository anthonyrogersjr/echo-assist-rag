"""
video_classifier.py — Loads the trained MI/Normal classifier and runs
inference on an uploaded DICOM echo video.

Frame extraction here mirrors preprocess_echo.py (color handling, resize)
so inference sees the same kind of input the model was trained on.
Prediction is done by averaging per-frame softmax probabilities across a
handful of sampled frames from the video (a simple ensemble over frames).

DECISION THRESHOLD HISTORY (kept for context, since this changed twice):
1. Originally plain argmax (equivalent to a 0.5 cutoff on MI probability).
   At 0.5, sensitivity was only 0.792 — missed ~21% of true MI cases.
2. Lowered to MI_THRESHOLD=0.10 to fix that, without retraining.
3. The model was then RETRAINED with class-weighted loss (see
   train_classifier.py) to fix the same MI/Normal imbalance at the source
   rather than only at the decision boundary. Combined with the still-active
   0.10 threshold, this over-corrected badly: specificity collapsed to 0.183
   (most true Normal cases got flagged as MI).
4. Reverted to MI_THRESHOLD=0.50 for this class-weighted model — at 0.50,
   the class-weighted model already achieves sensitivity 0.940 (better than
   step 1's 0.792) with specificity holding at 0.507, without needing
   additional threshold compensation on top.

Takeaway worth keeping in mind if this model is ever retrained again:
fixing class imbalance in training and fixing it via decision threshold are
BOTH valid on their own, but stacking both without re-checking is what
caused step 3's over-correction. If you change the training procedure
again, re-run tune_threshold.py before assuming 0.50 (or any other prior
value) is still the right cutoff for the new model's probability
distribution.
"""
import io
from pathlib import Path
from typing import Union

import numpy as np
import pydicom
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = "mi_classifier.pt"
N_FRAMES = 16  # doesn't need to match training extraction counts exactly —
               # this just controls how many frames we average over at inference
IMG_SIZE = 224

# See "DECISION THRESHOLD HISTORY" in the module docstring above for why
# this is 0.50 and not 0.10 or plain argmax.
MI_THRESHOLD = 0.60

_INFER_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = None
_classes = None
_device = None


def _to_rgb(ds, arr: np.ndarray, force_convert: bool = False) -> np.ndarray:
    """Same logic as preprocess_echo.py's to_rgb — see that file for why
    this defaults to NOT converting (pylibjpeg-libjpeg already outputs RGB)."""
    if not force_convert:
        return arr
    photometric = getattr(ds, "PhotometricInterpretation", "")
    if photometric.startswith("YBR"):
        try:
            from pydicom.pixel_data_handlers.util import convert_color_space
            arr = convert_color_space(arr, photometric, "RGB")
        except Exception:
            import cv2
            arr = cv2.cvtColor(arr, cv2.COLOR_YCrCb2RGB)
    return arr


def _extract_frames(source: Union[str, Path, bytes], n_frames: int = N_FRAMES,
                     size: int = IMG_SIZE, force_ybr_convert: bool = False):
    """Accepts either a file path or raw bytes (e.g. straight from an
    UploadFile) so the API endpoint doesn't need to write a temp file.

    FIX for large-video memory crashes: previously this called
    ds.pixel_array, which decodes the ENTIRE multi-frame video into one big
    array before we ever picked out the ~16 frames actually needed — for an
    unusually long video (e.g. 517 frames), that's 4+ GiB just to throw most
    of it away immediately. Now we read the frame COUNT from metadata first
    (cheap, no pixel decode at all), then decode only the specific frames we
    need.

    [VERIFY on your machine] This uses pydicom's per-frame indexed decoding
    (pydicom.pixels.pixel_array(ds, index=i)), available in modern pydicom
    (3.x+). If your installed version doesn't support it, this falls back
    to the old whole-array behavior automatically — meaning normal-sized
    videos keep working exactly as before either way, but unusually large
    ones will still fail with the old memory error until pydicom is
    upgraded. Run check_frame_decode_method.py to see which path is
    actually active on your machine.
    """
    if isinstance(source, (bytes, bytearray)):
        ds = pydicom.dcmread(io.BytesIO(source), force=True)
    else:
        ds = pydicom.dcmread(str(source), force=True)

    # Reading NumberOfFrames is just a metadata tag lookup — it does NOT
    # trigger pixel data decoding, so this is cheap even for huge videos.
    total = int(getattr(ds, "NumberOfFrames", 1))
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)

    try:
        from pydicom.pixels import pixel_array as _pixel_array_indexed
        frames = []
        for i in idxs:
            frame = _pixel_array_indexed(ds, index=int(i))
            frame = _to_rgb(ds, frame, force_convert=force_ybr_convert)
            img = Image.fromarray(frame).convert("RGB").resize((size, size))
            frames.append(img)
        return frames
    except (ImportError, TypeError, AttributeError) as e:
        print(f"[video_classifier] Per-frame decoding unavailable ({type(e).__name__}: {e}) "
              f"— falling back to whole-array decode. This works fine for normal-sized "
              f"videos but will still hit a memory error on unusually large ones "
              f"(500+ frames) until pydicom is upgraded to a version supporting "
              f"pydicom.pixels.pixel_array(ds, index=...).")
        arr = ds.pixel_array
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        frames = []
        for i in idxs:
            frame = _to_rgb(ds, arr[i], force_convert=force_ybr_convert)
            img = Image.fromarray(frame).convert("RGB").resize((size, size))
            frames.append(img)
    return frames


def _build_model(num_classes: int, has_dropout_head: bool):
    model = models.resnet18(weights=None)
    if has_dropout_head:
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _load_model():
    global _model, _classes, _device
    if _model is not None:
        return
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=_device, weights_only=False)
    classes = ckpt["classes"]
    state_dict = ckpt["model_state"]

    # Detect architecture from the checkpoint's own weight names rather than
    # trusting an "arch" tag that may be missing or stale for checkpoints
    # saved between when dropout was added and when the tag was added.
    has_dropout_head = "fc.1.weight" in state_dict
    model = _build_model(len(classes), has_dropout_head)
    model.load_state_dict(state_dict)
    model = model.to(_device).eval()
    _model, _classes = model, classes


def _decide_label(per_class: dict) -> str:
    """
    Decide the predicted label from per-class probabilities.

    Binary MI vs Normal case: uses MI_THRESHOLD instead of plain argmax —
    predicts "MI" whenever its probability is >= MI_THRESHOLD, not just
    when it's the higher of the two. See the module docstring's "DECISION
    THRESHOLD HISTORY" for why this value is what it is.

    Falls back to plain argmax if the class set isn't exactly {"MI",
    "Normal"} (e.g. if this is ever extended to more classes), so this
    doesn't silently misbehave outside the binary case it was tuned for.
    """
    classes = set(per_class.keys())
    if classes == {"MI", "Normal"}:
        return "MI" if per_class["MI"] >= MI_THRESHOLD else "Normal"
    return max(per_class, key=per_class.get)


def classify_video(source: Union[str, Path, bytes], force_ybr_convert: bool = False) -> dict:
    """
    Run the trained classifier on a DICOM echo video.

    Returns:
        {
            "label": "MI" | "Normal",
            "confidence": float,               # probability of the PREDICTED class
                                                 # (may be < 0.5 for "MI" if MI_THRESHOLD < 0.5 —
                                                 # this is expected, not a bug; see module docstring)
            "per_class": {"MI": float, "Normal": float},
            "n_frames_used": int,
        }
    """
    _load_model()
    frames = _extract_frames(source, force_ybr_convert=force_ybr_convert)
    if not frames:
        raise ValueError("No frames could be extracted from this video")

    batch = torch.stack([_INFER_TF(f) for f in frames]).to(_device)
    with torch.no_grad():
        logits = _model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    mean_probs = probs.mean(axis=0)
    per_class = {c: float(p) for c, p in zip(_classes, mean_probs)}
    predicted_label = _decide_label(per_class)

    return {
        "label": predicted_label,
        "confidence": per_class[predicted_label],
        "per_class": per_class,
        "n_frames_used": len(frames),
    }
