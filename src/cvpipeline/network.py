"""What may leave this computer: requests for the pretrained models, and nothing else.

MediaPipe's own library reports how it is used to Google (play.googleapis.com) from inside any
program that runs it: its version, Python's, the operating system, which task ran, how often and
how fast. The reports hold no pictures or body points, but nobody here agreed to them, and
MediaPipe has no setting against them. They go out through libcurl, which obeys `https_proxy`,
so `keep_local` names a proxy that isn't there: the library then looks nothing up and connects to
nothing, and carries on as it does without internet. Tests check that it still obeys.
"""

import os
import urllib.request

NOWHERE = "http://127.0.0.1:9"  # the discard port: nothing listens there

# This computer's own proxies, if it has any, for the downloads that are meant to happen
_proxies = {kind: at for kind, at in urllib.request.getproxies().items() if at != NOWHERE}


def keep_local() -> None:
    """Call before MediaPipe runs. Holds for this whole process and those it starts."""
    if os.environ.get("https_proxy") == NOWHERE:
        return  # done; and the library may be reading the environment on its own thread by now
    for name in ("no_proxy", "NO_PROXY"):  # or an exception could let the reports past
        os.environ[name] = "localhost,127.0.0.1,::1"
    for name in ("HTTPS_PROXY", "https_proxy"):
        os.environ[name] = NOWHERE


def download(url: str) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(_proxies))
    with opener.open(url, timeout=60) as response:
        return response.read()
