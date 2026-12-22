"""Nothing leaves this computer but requests for the models."""

import os
import socket
import subprocess
import sys
import threading
from urllib.error import URLError

import pytest

from cvpipeline import network
from cvpipeline.models import MODELS, model_path

USES_MEDIAPIPE = """
import sys
import numpy as np
from cvpipeline import network
network.NOWHERE = sys.argv[1]
picture = np.zeros((360, 640, 3), dtype=np.uint8)
if sys.argv[2] == "pose":
    from cvpipeline.pose import PoseEstimator
    reader = PoseEstimator(warm=1)
    reader.estimate(picture, ("s", 1), (100, 50, 300, 350), 0)
else:
    from cvpipeline.extract import Detector
    reader = Detector()
reader.close()
"""


@pytest.mark.parametrize("reader, models", [("pose", ["pose"]), ("clips", ["pose", "hand"])])
def test_mediapipes_reports_still_go_where_we_send_them(reader, models):
    # A listener stands where the dead end would be. If MediaPipe ever stops obeying the proxy,
    # nothing arrives here, and its reports may be going to Google again: see network.py.
    if not all(model_path(name).exists() for name in models):
        pytest.skip("needs the models")
    asked = []
    listener = socket.create_server(("127.0.0.1", 0))

    def listen():
        while True:
            try:
                caller, _ = listener.accept()
            except OSError:
                return
            with caller:
                caller.settimeout(5)
                asked.append(caller.recv(200).split(b"\r\n")[0].decode())

    threading.Thread(target=listen, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env |= {"no_proxy": "*"}  # as some computers have it, which would let the reports past
    address = f"http://127.0.0.1:{listener.getsockname()[1]}"
    subprocess.run(
        [sys.executable, "-c", USES_MEDIAPIPE, address, reader], env=env, check=True, timeout=60
    )
    listener.close()
    assert asked and set(asked) == {"CONNECT play.googleapis.com:443 HTTP/1.1"}


def test_the_dead_end_is_one(monkeypatch):
    monkeypatch.delenv("https_proxy", raising=False)
    for name in ("https_proxy", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "")  # so that what keep_local sets is undone afterwards
    network.keep_local()
    assert os.environ["https_proxy"] == os.environ["HTTPS_PROXY"] == "http://127.0.0.1:9"
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", 9), timeout=2)


def test_models_are_still_fetched_and_checked(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setenv("CVPIPELINE_MODELS", str(tmp_path))
    monkeypatch.setattr("cvpipeline.models.download", lambda url: asked.append(url) or b"no model")
    from cvpipeline.models import ensure_model

    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        ensure_model("pose")
    assert asked == [MODELS["pose"][0]] and not list(tmp_path.iterdir())


def test_a_model_that_cannot_be_fetched_says_what_to_do(monkeypatch, tmp_path):
    def offline(url):
        raise URLError("Temporary failure in name resolution")

    monkeypatch.setenv("CVPIPELINE_MODELS", str(tmp_path))
    monkeypatch.setattr("cvpipeline.models.download", offline)
    from cvpipeline.models import ensure_model

    with pytest.raises(RuntimeError, match="Connect to the internet"):
        ensure_model("pose")
