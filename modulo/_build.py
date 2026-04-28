"""Build _cmod.py into an in-place compiled Cython extension.

Run from the repo root:
    python modulo/_build.py
"""

import os
import sys

# Must run from inside the modulo/ directory so the .so lands next to _cmod.py
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from setuptools import Extension, setup
from Cython.Build import cythonize

setup(
    name="_cmod_build",
    script_args=["build_ext", "--inplace"],
    ext_modules=cythonize(
        [Extension("_cmod", ["_cmod.py"])],
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "nonecheck": False,
            "initializedcheck": False,
            "cdivision": True,
        },
        annotate=False,
    ),
)
