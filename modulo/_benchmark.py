"""Benchmark modulo._mod (Python) vs modulo._cmod (compiled Cython)."""

import random
import timeit

import modulo._cmod as _cmod
from modulo._cmod import mod as CMod
from modulo._mod import mod as PyMod


def check_compiled_module() -> None:
    module_path = _cmod.__file__
    print(f"_cmod loaded from: {module_path}")
    if module_path.endswith(".py"):
        print("WARNING: _cmod is not compiled; benchmark will measure Python fallback.")
        print("Build it with:")
        print("  python modulo/_build.py")


def check_parity(samples: int = 25000) -> None:
    """Verify both implementations agree for representative int64-sized inputs."""
    random.seed(123)
    for _ in range(samples):
        n = random.randint(2, 2_000_000_000)
        a = random.randint(-2_000_000_000, 2_000_000_000)
        b = random.randint(-2_000_000_000, 2_000_000_000)
        e = random.randint(-80, 80)

        px, py = PyMod(a, n), PyMod(b, n)
        cx, cy = CMod(a, n), CMod(b, n)

        assert (px + py).value == (cx + cy).value
        assert (px - py).value == (cx - cy).value
        assert (px - b).value == (cx - b).value
        assert (px * py).value == (cx * cy).value

        try:
            pv = (px / py).value
        except ValueError:
            pv = None
        try:
            cv = (cx / cy).value
        except ValueError:
            cv = None
        assert pv == cv

        try:
            pp = (px ** e).value
        except ValueError:
            pp = None
        try:
            cp = (cx ** e).value
        except ValueError:
            cp = None
        assert pp == cp


def measure(fn, number: int, repeat: int = 9) -> float:
    return min(timeit.repeat(fn, number=number, repeat=repeat)) / number


def benchmark_operations() -> None:
    n = 1_000_000_007
    a = 123_456_789
    b = 987_654_321
    c = 1_234_567
    exp = 1_234_567

    px, py, pz = PyMod(a, n), PyMod(b, n), PyMod(c, n)
    cx, cy, cz = CMod(a, n), CMod(b, n), CMod(c, n)

    cases = [
        ("construct", lambda: PyMod(a, n), lambda: CMod(a, n), 450_000),
        ("add(mod,mod)", lambda: px + py, lambda: cx + cy, 800_000),
        ("sub(mod,mod)", lambda: px - py, lambda: cx - cy, 800_000),
        ("sub(mod,int)", lambda: px - b, lambda: cx - b, 800_000),
        ("mul(mod,mod)", lambda: px * py, lambda: cx * cy, 800_000),
        ("div(mod,mod)", lambda: px / pz, lambda: cx / cz, 260_000),
        ("inverse", lambda: pz._inverse(), lambda: cz._inverse(), 260_000),
        ("pow(+)", lambda: px**exp, lambda: cx**exp, 50_000),
        ("pow(-)", lambda: px ** -123, lambda: cx ** -123, 70_000),
    ]

    print("\noperation | Python us/op | Cython us/op | speedup")
    print("-" * 66)
    for label, f_py, f_cy, num in cases:
        py_us = measure(f_py, num) * 1e6
        cy_us = measure(f_cy, num) * 1e6
        print(f"{label:14s} | {py_us:12.3f} | {cy_us:12.3f} | {py_us/cy_us:6.2f}x")


def factorial_mod_py(a: int, n: int) -> int:
    if a >= n:
        return 0
    result = PyMod(1, n)
    for i in range(2, a + 1):
        result = result * PyMod(i, n)
        if result.value == 0:
            return 0
    return result.value


def factorial_mod_cy(a: int, n: int) -> int:
    if a >= n:
        return 0
    result = CMod(1, n)
    for i in range(2, a + 1):
        result = result * CMod(i, n)
        if result.value == 0:
            return 0
    return result.value


def benchmark_macro() -> None:
    a, n = 500, 1_000_003
    py_macro = measure(lambda: factorial_mod_py(a, n), 3000, repeat=7) * 1e6
    cy_macro = measure(lambda: factorial_mod_cy(a, n), 3000, repeat=7) * 1e6

    print("\nmacro factorial_mod-like workload")
    print("-" * 66)
    print(f"Python us/call: {py_macro:.3f}")
    print(f"Cython us/call: {cy_macro:.3f}")
    print(f"Speedup: {py_macro/cy_macro:.2f}x")


def benchmark_tower_pow() -> None:
    n = 1_000_000_007
    a = 123_456_789

    print("\ntower_pow vs naive a^(b^c)  — full operation including b^c construction")
    print("=" * 66)

    for b, c, num in [(10, 500, 5_000), (2, 50_000, 200), (10_000, 100, 5_000)]:
        py_x = PyMod(a, n)
        cy_x = CMod(a, n)
        assert py_x.tower_pow(b, c).value == cy_x.tower_pow(b, c).value

        cases = [
            ("tower_pow Py", lambda: py_x.tower_pow(b, c), num),
            ("tower_pow Cy", lambda: cy_x.tower_pow(b, c), num),
            # naive includes constructing b^c each call
            ("naive ** Py",  lambda: py_x ** (b ** c),     num),
            ("naive ** Cy",  lambda: cy_x ** (b ** c),     num),
        ]

        bc_bits = (b ** c).bit_length()
        print(f"\nb={b}, c={c}  (b^c is a {bc_bits}-bit number)")
        print("-" * 56)
        results = {}
        for label, fn, n_reps in cases:
            us = measure(fn, n_reps) * 1e6
            results[label] = us
            print(f"{label:20s} | {us:10.3f} us/op")
        print(f"speedup (Py):  {results['naive ** Py'] / results['tower_pow Py']:.1f}x")
        print(f"speedup (Cy):  {results['naive ** Cy'] / results['tower_pow Cy']:.1f}x")


if __name__ == "__main__":
    check_compiled_module()
    check_parity()
    benchmark_operations()
    benchmark_macro()
    benchmark_tower_pow()
