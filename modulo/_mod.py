"""Pure-Python implementation of the mod class."""

try:
    import gmpy2 as _gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False


def _new_mod(value, n):
    """Create a mod without calling __init__ — value must already be reduced mod n."""
    m = mod.__new__(mod)
    m.value = value
    m.n = n
    return m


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

    def __hash__(self):
        return hash((self.value, self.n))

    def __int__(self):
        return int(self.value)

    def __index__(self):
        return int(self.value)

    def __eq__(self, other):
        if type(other) is mod:
            return self.value == other.value and self.n == other.n
        if type(other) is int:
            o = other
            if o < 0 or o >= self.n:
                o = o % self.n
            return self.value == o
        return NotImplemented

    # --- arithmetic ---

    def __neg__(self):
        if self.value == 0:
            return _new_mod(0, self.n)
        return _new_mod(self.n - self.value, self.n)

    def __add__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        n = self.n
        if n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        s = self.value + other.value
        if s >= n:
            s -= n
        return _new_mod(s, n)

    def __sub__(self, other):
        n = self.n
        if type(other) is int:
            d = self.value - other % n
            if d < 0:
                d += n
            return _new_mod(d, n)
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        if n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        d = self.value - other.value
        if d < 0:
            d += n
        return _new_mod(d, n)

    def __mul__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        n = self.n
        if n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        return _new_mod(self.value * other.value % n, n)

    def __truediv__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        n = self.n
        if n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        try:
            inverse = pow(other.value, -1, n)
        except ValueError:
            raise ValueError(f"{other.value} is not invertible modulo {n}.") from None
        return _new_mod(self.value * inverse % n, n)

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError("Exponent must be an integer.")
        n = self.n
        if exponent > 0:
            if _HAS_GMPY2:
                return _new_mod(int(_gmpy2.powmod(self.value, exponent, n)), n)
            return _new_mod(pow(self.value, exponent, n), n)
        if exponent == 0:
            return _new_mod(0 if n == 1 else 1, n)
        # negative exponent: compute inverse then raise to positive power
        try:
            inv = pow(self.value, -1, n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
        return _new_mod(pow(inv, -exponent, n), n)

    def tower_pow(self, b: int, c: int) -> "mod":
        """Compute self^(b^c) mod n by raising to b exactly c times."""
        if c < 0:
            raise ValueError("c must be non-negative.")
        n = self.n
        if n == 1:
            return _new_mod(0, n)
        if c == 0:
            return _new_mod(self.value, n)
        if b == 0:
            return _new_mod(1 % n, n)
        if b == 1:
            return _new_mod(self.value, n)
        if _HAS_GMPY2:
            bc_bits = c * b.bit_length()
            if bc_bits <= 1_000_000:
                # b^c fits in memory: one powmod call is faster than c iterations
                return _new_mod(int(_gmpy2.powmod(self.value, b ** c, n)), n)
            # astronomically large exponent: iterate to avoid materializing b^c
            v = _gmpy2.mpz(self.value)
            b_g = _gmpy2.mpz(b)
            n_g = _gmpy2.mpz(n)
            for _ in range(c):
                v = _gmpy2.powmod(v, b_g, n_g)
                if v == 0 or v == 1:
                    break
            return _new_mod(int(v), n)
        v = self.value
        for _ in range(c):
            v = pow(v, b, n)
            if v == 0 or v == 1:
                break
        return _new_mod(v, n)

    # --- helpers ---

    def _inverse(self):
        """Return the multiplicative inverse modulo n, if it exists."""
        try:
            return _new_mod(pow(self.value, -1, self.n), self.n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {self.n}.") from None

    def _check(self, other):
        if type(other) is not mod or self.n != other.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
