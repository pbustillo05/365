"""Discussion 1 — Recursion: Tower of Hanoi and perfect powers."""

import re
import math


def hanoi(n, A, B, C):
    """Return the list of moves to transfer n discs from peg A to peg B via C."""
    if n == 1:
        return [f"{A} to {B}"]
    def switch(step):
        return re.sub(
            rf"{re.escape(A)}|{re.escape(B)}|{re.escape(C)}",
            lambda m: {A: C, B: A, C: B}[m.group(0)],
            step,
        )
    first_steps = hanoi(n - 1, A, C, B)
    last_steps = [switch(step) for step in first_steps]
    return first_steps + [f"{A} to {B}"] + last_steps


def is_power(n):
    """
    If n = a^b for integers a >= 2 and prime b >= 2, return (a, b).
    Otherwise return None.
    """
    if n < 4:
        return None

    max_b = math.floor(math.log2(n))

    sieve = bytearray([1]) * (max_b + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, math.isqrt(max_b) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    primes = [i for i in range(2, max_b + 1) if sieve[i]]

    def iroot(n, b):
        if b == 2:
            return math.isqrt(n)
        x = int(round(n ** (1 / b)))
        while True:
            x1 = ((b - 1) * x + n // x ** (b - 1)) // b
            if x1 >= x:
                break
            x = x1
        return x

    for b in primes:
        a = iroot(n, b)
        if a >= 2 and a**b == n:
            return (a, b)
    return None


if __name__ == "__main__":
    print("Hanoi(3):", hanoi(3, "A", "B", "C"))
    print("is_power(8):", is_power(8))    # (2, 3)
    print("is_power(12):", is_power(12))  # None
