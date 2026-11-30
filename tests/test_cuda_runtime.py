import os

from whisper_realtime.cuda_runtime import (
    prepare_cuda_runtime,
    reset_cuda_runtime_for_tests,
    wsl_ptx_compiler,
)


def test_missing_driver_directory_is_a_no_op(tmp_path):
    assert wsl_ptx_compiler(tmp_path) is None


def test_prepare_loads_the_newest_driver_compiler(tmp_path, monkeypatch):
    reset_cuda_runtime_for_tests()
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()
    old_lib = old / "libnvidia-ptxjitcompiler.so.1"
    new_lib = new / "libnvidia-ptxjitcompiler.so.1"
    old_lib.write_bytes(b"old")
    new_lib.write_bytes(b"new")
    os.utime(old_lib, (1, 1))
    os.utime(new_lib, (2, 2))
    loaded: list[str] = []
    monkeypatch.setattr(
        "whisper_realtime.cuda_runtime.ctypes.CDLL",
        lambda path, mode=0: loaded.append(path),
    )
    try:
        assert prepare_cuda_runtime(tmp_path) == new_lib
        assert loaded == [str(new_lib)]
        assert prepare_cuda_runtime(tmp_path) is None
    finally:
        reset_cuda_runtime_for_tests()
