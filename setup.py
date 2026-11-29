"""Build the optional C++ memory core:  python setup.py build_ext --inplace

Needs a C++17 compiler (MSVC on Windows, g++ or clang++ elsewhere) and pybind11
(`pip install pybind11`). Without the compiled `_memcore` module, memory.py
uses its pure-Python implementation.
"""

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="temporal-memory-core",
    version="0.1.0",
    ext_modules=[Pybind11Extension("_memcore", ["cpp/memcore.cpp"], cxx_std=17)],
    cmdclass={"build_ext": build_ext},
    py_modules=[],
)
