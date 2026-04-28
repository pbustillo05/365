"""Pure-Python implementation of the mod class."""

try:
    import gmpy2 as _gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

_GMPY2_THRESHOLD = 256  # exponent > this → gmpy2 wins (break-even ~128)


class mod:
    """An integer modulo n, supporting standard arithmetic operations."""

    __slots__ = ("value", "n")

    def __init__(self, value: int, n: int):
        if n <= 0:
            raise ValueError("Modulus n must be a positive integer.")
        self.n = n
        self.value = value % n

    def __repr__(self):
        return f"{self.value} (mod {self.n})"

    def __eq__(self, other):
        if isinstance(other, int):
            return self.value == other % self.n
        if isinstance(other, mod):
            return self.value == other.value and self.n == other.n
        return NotImplemented

    # --- arithmetic ---

    def __neg__(self):
        return mod(-self.value, self.n)

    def __add__(self, other):
        self._check(other)
        return mod(self.value + other.value, self.n)

    def __sub__(self, other):
        if isinstance(other, int):
            return mod(self.value - other, self.n)
        self._check(other)
        return mod(self.value - other.value, self.n)

    def __mul__(self, other):
        self._check(other)
        return mod(self.value * other.value, self.n)

    def __truediv__(self, other):
        self._check(other)
        try:
            inverse = pow(other.value, -1, self.n)
        except ValueError:
            raise ValueError(f"{other.value} is not invertible modulo {self.n}.") from None
        return mod(self.value * inverse, self.n)

    def __pow__(self, exponent: int):
        if not isinstance(exponent, int):
            raise TypeError("Exponent must be an integer.")
        try:
            if _HAS_GMPY2 and exponent > _GMPY2_THRESHOLD:
                return mod(int(_gmpy2.powmod(self.value, exponent, self.n)), self.n)
            return mod(pow(self.value, exponent, self.n), self.n)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{self.value} is not invertible modulo {self.n}.") from None

    def tower_pow(self, b: int, c: int) -> "mod":
        """Compute self^(b^c) mod n by raising to b exactly c times."""
        if c < 0:
            raise ValueError("c must be non-negative.")
        n = self.n
        if n == 1:
            return mod(0, n)
        if c == 0:
            return mod(self.value, n)
        if b == 0:
            return mod(1, n)
        if b == 1:
            return mod(self.value, n)
        if _HAS_GMPY2:
            bc_bits = c * b.bit_length()
            if bc_bits <= 1_000_000:
                return mod(int(_gmpy2.powmod(self.value, b**c, n)), n)
            if b > _GMPY2_THRESHOLD:
                v = _gmpy2.mpz(self.value)
                b_g, n_g = _gmpy2.mpz(b), _gmpy2.mpz(n)
                for _ in range(c):
                    v = _gmpy2.powmod(v, b_g, n_g)
                return mod(int(v), n)
        v = self.value
        for _ in range(c):
            v = pow(v, b, n)
        return mod(v, n)

    # --- helpers ---

    def _inverse(self):
        """Return the multiplicative inverse modulo n, if it exists."""
        try:
            return mod(pow(self.value, -1, self.n), self.n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {self.n}.") from None

    def _check(self, other):
        if not isinstance(other, mod) or self.n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
