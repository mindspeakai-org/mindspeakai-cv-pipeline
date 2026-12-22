import ctypes
import hashlib

import pytest

from cvpipeline import gles


@pytest.fixture
def system(monkeypatch, tmp_path):
    """A Linux system whose libraries are the names in `present`, and nothing else."""
    monkeypatch.setattr(gles, "_loaded", None)
    monkeypatch.setattr(gles.sys, "platform", "linux")
    monkeypatch.setenv("CVPIPELINE_MODELS", str(tmp_path / "models"))
    monkeypatch.delenv("CVPIPELINE_GLES", raising=False)
    monkeypatch.setattr(gles, "SNAPS", str(tmp_path / "snap/*/lib" / gles.LIBRARY))
    present, loaded = set(), []

    def load(name, mode=0):
        if name not in present:
            raise OSError(f"{name}: cannot open shared object file")
        loaded.append(name)

    monkeypatch.setattr(ctypes, "CDLL", load)
    return tmp_path, present, loaded


def library(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return str(path)


def test_the_systems_own_comes_first(system):
    _, present, loaded = system
    present.add(gles.LIBRARY)
    assert gles.ensure() == "system"
    assert loaded == [gles.LIBRARY]
    assert gles.ensure() == "system" and len(loaded) == 1  # loaded once


def test_a_snap_is_used_mesas_first_without_its_dispatch(system):
    root, present, loaded = system
    present.add(library(root / "snap/code/lib" / gles.LIBRARY))
    library(root / "snap/mesa-2404/lib" / gles.DISPATCH)  # may need a newer C library
    mesa = library(root / "snap/mesa-2404/lib" / gles.LIBRARY)
    present.add(mesa)
    assert gles.ensure() == mesa
    assert loaded == [mesa]


def test_a_named_file_beats_the_cache_and_the_snaps(system, monkeypatch):
    root, present, _ = system
    named = library(root / "elsewhere" / gles.LIBRARY)
    present |= {named, library(gles.libs_dir() / gles.LIBRARY)}
    monkeypatch.setenv("CVPIPELINE_GLES", named)
    assert gles.ensure() == named


def test_a_fetched_copy_brings_its_dispatch_where_the_system_has_none(system):
    _, present, loaded = system
    fetched = library(gles.libs_dir() / gles.LIBRARY)
    dispatch = library(gles.libs_dir() / gles.DISPATCH)
    present |= {fetched, dispatch}
    assert gles.ensure() == fetched
    assert loaded == [dispatch, fetched]


def test_nowhere_to_be_found_says_what_to_do(system):
    with pytest.raises(gles.MissingLibrary) as error:
        gles.ensure()
    assert "sudo apt install libgles2" in str(error.value)
    assert "cvdoctor --fetch-gles" in str(error.value)


def test_other_systems_need_nothing(system, monkeypatch):
    monkeypatch.setattr(gles.sys, "platform", "darwin")
    assert gles.ensure() == "not needed"


def test_the_doctor_looks_for_each_model_where_it_is_kept(system, monkeypatch):
    """D-FINE's file is published as `model.onnx` and kept under its own name."""
    from cvpipeline import doctor, models
    from cvpipeline.models import model_path

    tmp_path, _, _ = system
    kept = model_path("dfine_n")
    assert kept == tmp_path / "models" / "dfine_n.onnx"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"")
    url, _ = models.MODELS["dfine_n"]
    monkeypatch.setitem(models.MODELS, "dfine_n", (url, hashlib.sha256(b"").hexdigest()))
    (tmp_path / "models" / "pose_other.task").write_bytes(b"")  # not the pose model
    monkeypatch.setattr(doctor, "NEEDED", ("dfine_n", "pose"))
    found = {what: (fine, detail) for what, fine, detail in doctor.checks()}
    assert found["model dfine_n"] == (True, "found")
    assert found["model pose"] == (
        False,
        "not downloaded yet: run `cvdoctor --download` with internet access",
    )
    assert "pose landmarker starts" not in found  # no libGLESv2 here, so MediaPipe isn't tried


def test_the_doctor_hides_mediapipes_noise_but_not_its_failures(capfd):
    import os

    from cvpipeline import doctor

    with pytest.raises(RuntimeError, match="no landmarker"):
        with doctor._quiet():
            os.write(2, b"INFO: noise from C++\n")
            raise RuntimeError("no landmarker")
    os.write(2, b"after\n")
    assert capfd.readouterr().err == "after\n"
