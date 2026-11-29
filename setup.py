"""Build the C++ memory engine (tmem/_memcore):

    pip install pybind11
    python setup.py build_ext --inplace

Needs a C++17 compiler: MSVC on Windows, g++ or clang++ elsewhere.
"""

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="temporal-memory",
    version="1.0.0",
    packages=["tmem", "robofac"],
    ext_modules=[Pybind11Extension("tmem._memcore", ["cpp/memcore.cpp"], cxx_std=17)],
    cmdclass={"build_ext": build_ext},
)
