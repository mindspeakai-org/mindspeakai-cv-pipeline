"""Download and verify the pretrained models."""

import hashlib
import os
from pathlib import Path

from .network import download

_BASE = "https://storage.googleapis.com/mediapipe-models"
_ZOO = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/models"
)
_YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
_HF = "https://huggingface.co"

# name -> (url, sha256). Versions are pinned so landmarks stay comparable across recordings.
MODELS = {
    "pose": (
        f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    ),
    "hand": (
        f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    # Both are licensed for commercial use: YuNet under MIT, SFace under Apache 2.0.
    "face_detector": (
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_embedder": (
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    # People, objects and pets, from the YOLOX authors' release, under Apache 2.0. See scene.py.
    "yolox_nano": (
        f"{_YOLOX}/yolox_nano.onnx",
        "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    ),
    "yolox_tiny": (
        f"{_YOLOX}/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    "yolox_s": (
        f"{_YOLOX}/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "yolox_m": (
        f"{_YOLOX}/yolox_m.onnx",
        "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
    ),
    # D-FINE (Apache 2.0) and RT-DETRv2 (Apache 2.0), trained on COCO by their authors and
    # converted to ONNX by Hugging Face's onnx-community, at pinned commits. (Its other D-FINE
    # nano conversion, dfine_n_coco-ONNX, scores people far too low: a faulty conversion.)
    "dfine_n": (
        f"{_HF}/onnx-community/dfine-nano-coco-ONNX/resolve/"
        "89df95b0e8575ff9879f13351bafe69bbe8e6823/onnx/model.onnx",
        "f7febe9695cd6f71120abbeb0642d3d6b6c6bcc36f0ba1d79b66d302b5860814",
    ),
    "dfine_s": (
        f"{_HF}/onnx-community/dfine_s_coco-ONNX/resolve/"
        "a3cf03147a9b86c78475139115c8ac142577352d/onnx/model.onnx",
        "cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238",
    ),
    "rtdetr_v2_r18": (
        f"{_HF}/onnx-community/rtdetr_v2_r18vd-ONNX/resolve/"
        "936f90b6a476c6da4dfe053fc521af55285976ba/onnx/model.onnx",
        "583a236ac21c95a7fd94f284fc21485e42355bfef82c27011ba78fbc09ee87e2",
    ),
    # MoViNet-A0-Stream (Apache 2.0), trained on Kinetics-600 by Google and converted to ONNX from
    # its weights by others, at a pinned commit. See video_actions.py.
    "movinet_a0": (
        f"{_HF}/mlboydaisuke/MoViNet-A0-Stream-OpenVINO/resolve/"
        "450fb52a2a5c2684f2283718c5fa5a5c209f6e79/movinet_a0_stream.onnx",
        "65afaf7f1f9f1ea3f200162e9b3c6b907ae27bfb246d3b6f789469ea98346928",
    ),
}


def models_dir() -> Path:
    default = Path.home() / ".cache" / "cvpipeline" / "models"
    return Path(os.environ.get("CVPIPELINE_MODELS", default))


def model_path(name: str) -> Path:
    """Where a model is kept, whether or not it has been downloaded yet."""
    url = MODELS[name][0]
    filename = url.rsplit("/", 1)[1]
    # A generic `model.onnx` (as Hugging Face names them) is kept under the model's own name
    return models_dir() / (f"{name}.onnx" if filename == "model.onnx" else filename)


def ensure_model(name: str) -> Path:
    """Return the local path of a model, downloading it on first use."""
    url, expected = MODELS[name]
    path = model_path(name)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = download(url)
    except OSError as error:
        raise RuntimeError(
            f"The {name} model isn't here yet and couldn't be downloaded ({error})."
            " Connect to the internet, then start the program again"
        ) from error
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Checksum mismatch for {name} model: got {actual}")
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return path
