from __future__ import annotations

import sys
import pybind11
from setuptools import Extension, setup


def _cpp_compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/std:c++17", "/O2", "/EHsc"]
    return ["-std=c++17", "-O3", "-fvisibility=hidden", "-Wall", "-Wextra"]


ext_modules = [
    Extension(
        "evrp_bpc._espprc_core",
        sources=["src/evrp_bpc/cpp/espprc_core.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=_cpp_compile_args(),
    )
]

setup(ext_modules=ext_modules)
