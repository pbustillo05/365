# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, initializedcheck=False, cdivision=True
import cython

try:
    import gmpy2 as _gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

_GMPY2_THRESHOLD = 256


@cython.cfunc
def _pow_mod_c(v: object, b: cython.Py_ssize_t, n: object) -> object:
    """Left-to-right square-and-multiply with a C-level bit loop.
    Assumes v is already reduced mod n and b >= 2."""
    # Find position of second-highest bit (MSB is always 1, so start below it)
    nbits: cython.Py_ssize_t = 0
    temp: cython.Py_ssize_t = b
    while temp > 1:
        nbits += 1
        temp >>= 1
    # result starts as v (representing a^1, the leading 1-bit of b)
    result: object = v
    bit: cython.Py_ssize_t
    for bit in range(nbits - 1, -1, -1):
        result = result * result % n
        if (b >> bit) & 1:
            result = result * v % n
    return result


@cython.cfunc
def _tower_pow_c(v: object, b: cython.Py_ssize_t, c: cython.Py_ssize_t, n: object) -> object:
    """Raise v to b^c mod n using a C-level outer loop and inlined pow."""
    i: cython.Py_ssize_t
    if b == 2:
        # Special case: one squaring per step, no function-call overhead
        for i in range(c):
            v = v * v % n
    else:
        for i in range(c):
            v = _pow_mod_c(v, b, n)
    return v


@cython.cclass
class mod:
    """Cython-optimized integer modulo n with the same API as modulo.mod."""

    value = cython.declare(object, visibility="public")
    n = cython.declare(object, visibility="public")

    def __init__(self, value: object, n: object):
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
            other_mod: mod = other
            return self.value == other_mod.value and self.n == other_mod.n
        return NotImplemented

    # --- arithmetic ---

    def __neg__(self):
        return mod(-self.value, self.n)

    def __add__(self, other):
        self._check(other)
        other_mod: mod = other
        return mod(self.value + other_mod.value, self.n)

    def __sub__(self, other):
        if isinstance(other, int):
            return mod(self.value - other, self.n)
        self._check(other)
        other_mod: mod = other
        return mod(self.value - other_mod.value, self.n)

    def __mul__(self, other):
        self._check(other)
        other_mod: mod = other
        return mod(self.value * other_mod.value % self.n, self.n)

    def __truediv__(self, other):
        self._check(other)
        other_mod: mod = other
        try:
            inverse = pow(other_mod.value, -1, self.n)
        except ValueError:
            raise ValueError(f"{other_mod.value} is not invertible modulo {self.n}.") from None
        return mod(self.value * inverse % self.n, self.n)

    def __pow__(self, exponent: int):
        if not isinstance(exponent, int):
            raise TypeError("Exponent must be an integer.")
        try:
            if _HAS_GMPY2 and exponent > _GMPY2_THRESHOLD:
                return mod(int(_gmpy2.powmod(self.value, exponent, self.n)), self.n)
            return mod(pow(self.value, exponent, self.n), self.n)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{self.value} is not invertible modulo {self.n}.") from None

    def tower_pow(self, b: int, c: int) -> 'mod':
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
                return mod(int(_gmpy2.powmod(self.value, b ** c, n)), n)
            if b > _GMPY2_THRESHOLD:
                v = _gmpy2.mpz(self.value)
                b_g, n_g = _gmpy2.mpz(b), _gmpy2.mpz(n)
                for _ in range(c):
                    v = _gmpy2.powmod(v, b_g, n_g)
                return mod(int(v), n)
        import sys
        if b <= sys.maxsize and c <= sys.maxsize:
            return mod(_tower_pow_c(self.value, b, c, n), n)
        v: object = self.value
        i: cython.Py_ssize_t
        for i in range(c):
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
        """Raise TypeError if other is not a mod object with the same modulus."""
        if not isinstance(other, mod):
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        if self.n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
