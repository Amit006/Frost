"""Ensure CUDA libraries (cuBLAS) are on the DLL search path.

Call patch_cuda_path() before importing ctranslate2 / faster_whisper.
"""
import os
import sys


def patch_cuda_path() -> None:
    venv = os.path.dirname(os.path.dirname(sys.executable))
    cublas_bin = os.path.join(venv, "Lib", "site-packages", "nvidia", "cublas", "bin")
    if not os.path.isdir(cublas_bin):
        return
    if cublas_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = cublas_bin + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(cublas_bin)
    except (OSError, AttributeError):
        pass
