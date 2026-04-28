"""
modulo — integer modular arithmetic for Python.

Usage:
    from modulo import mod
    x = mod(7, 11)      # 7 mod 11
    print(x ** 100)     # fast modular exponentiation

The package automatically uses a compiled Cython backend (_cmod) when
available, falling back to pure Python (_mod) otherwise.  Both expose
exactly the same API.
"""

try:
    from modulo._cmod import mod  # type: ignore[import]
    _backend = "cython"
except ImportError:
    from modulo._mod import mod
    _backend = "python"

__all__ = ["mod"]
__version__ = "0.2.0"
