"""Discussion 2 — Modular arithmetic: factorial mod n, and divisibility micro-benchmarks."""

import timeit
import random
from modulo import mod


# ── Factorial mod n ────────────────────────────────────────────────────────────

def factorial_mod(a: int, n: int) -> int:
    """
    Compute a! mod n.

    Observations:
    - If a >= n, then n divides a!, so the result is 0.
    - Otherwise accumulate in mod arithmetic so intermediates stay small.
    """
    if not (isinstance(a, int) and isinstance(n, int) and a >= 1 and n >= 1):
        raise ValueError("Both a and n must be positive integers.")
    if a >= n:
        return 0
    result = mod(1, n)
    for i in range(2, a + 1):
        result = result * mod(i, n)
        if result.value == 0:
            return 0
    return result.value


# ── Divisibility-by-8 micro-benchmark ─────────────────────────────────────────

def is_div8_bitwise(n): return (n & 7) == 0
def is_div8_mod(n):     return n % 8 == 0
def is_div8_last3(n):   return (n % 1000) % 8 == 0


def run_bench():
    SMALL = [random.randint(0, 10**6) for _ in range(1_000_000)]
    LARGE = [random.randint(10**15, 10**18) for _ in range(1_000_000)]

    def bench(fn, numbers):
        return timeit.timeit(lambda: [fn(n) for n in numbers], number=10) / 10

    for label, numbers in [("Small (0–10^6)", SMALL), ("Large (10^15–10^18)", LARGE)]:
        print(f"\n--- {label} ---")
        print(f"{'Function':<28} {'Avg time (s)':>14} {'Relative':>10}")
        print("-" * 54)
        results = {
            "is_div8_bitwise (& 7)": bench(is_div8_bitwise, numbers),
            "is_div8_mod (% 8)":     bench(is_div8_mod, numbers),
            "is_div8_last3 (% 1000)":bench(is_div8_last3, numbers),
        }
        baseline = results["is_div8_mod (% 8)"]
        for name, t in results.items():
            print(f"{name:<28} {t:>14.6f} {t/baseline:>9.3f}x")


if __name__ == "__main__":
    print("Wilson's theorem check (p-1)! ≡ -1 (mod p) for primes p:")
    for n in range(2, 20):
        v = factorial_mod(n - 1, n)
        print(f"  ({n-1})! mod {n} = {v}")
    run_bench()
