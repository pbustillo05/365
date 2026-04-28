"""Discussion 3 — Fractions and lazy simplification: benchmarking FastFraction vs stdlib Fraction."""

import timeit
import random
from fractions import Fraction
from math import gcd


class FastFraction:
    """Fraction with delayed GCD simplification — reduce only when needed."""

    __slots__ = ("numerator", "denominator", "_simplified")

    def __init__(self, numerator, denominator=1, *, simplify=True):
        if denominator == 0:
            raise ZeroDivisionError("Denominator cannot be zero.")
        self.numerator = numerator
        self.denominator = denominator
        self._simplified = False
        if simplify:
            self.simplify()

    def simplify(self):
        if not self._simplified:
            g = gcd(self.numerator, self.denominator)
            if g > 1:
                self.numerator //= g
                self.denominator //= g
            if self.denominator < 0:
                self.numerator = -self.numerator
                self.denominator = -self.denominator
            self._simplified = True

    def __add__(self, other):
        if not isinstance(other, FastFraction):
            other = FastFraction(other)
        return FastFraction(
            self.numerator * other.denominator + self.denominator * other.numerator,
            self.denominator * other.denominator,
            simplify=False,
        )

    def __mul__(self, other):
        if not isinstance(other, FastFraction):
            other = FastFraction(other)
        return FastFraction(
            self.numerator * other.numerator,
            self.denominator * other.denominator,
            simplify=False,
        )

    def __str__(self):
        self.simplify()
        return f"{self.numerator}/{self.denominator}"

    def __eq__(self, other):
        if not isinstance(other, FastFraction):
            other = FastFraction(other)
        self.simplify()
        other.simplify()
        return self.numerator == other.numerator and self.denominator == other.denominator


# ── Matrix multiply ────────────────────────────────────────────────────────────

def make_matrix(size, frac_cls):
    return [
        [frac_cls(random.randint(1, 10_000_000), random.randint(1, 1_000_000))
         for _ in range(size)]
        for _ in range(size)
    ]


def matmul(A, B):
    n = len(A)
    C = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            total = A[i][0] * B[0][j]
            for k in range(1, n):
                total = total + A[i][k] * B[k][j]
            C[i][j] = total
    return C


def run_bench(size=50):
    def bench_fraction():
        A = make_matrix(size, Fraction)
        B = make_matrix(size, Fraction)
        return matmul(A, B)

    def bench_fastfraction():
        A = make_matrix(size, FastFraction)
        B = make_matrix(size, FastFraction)
        C = matmul(A, B)
        for row in C:
            for x in row:
                x.simplify()
        return C

    t_frac = timeit.timeit(bench_fraction, number=1)
    t_fast = timeit.timeit(bench_fastfraction, number=1)
    print(f"Matrix size {size}x{size}")
    print(f"  stdlib Fraction:  {t_frac:.3f}s")
    print(f"  FastFraction:     {t_fast:.3f}s")
    print(f"  Speedup: {t_frac/t_fast:.2f}x")


if __name__ == "__main__":
    run_bench()
