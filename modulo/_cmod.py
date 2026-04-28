# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, initializedcheck=False, cdivision=True
import cython
import sys

try:
    import gmpy2 as _gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

_MAXSIZE = sys.maxsize


@cython.cfunc
@cython.inline
def _new_mod(value: object, n: object) -> object:
    """Allocate a mod bypassing __init__ — value must already be fully reduced mod n."""
    m: mod = mod.__new__(mod)
    m.value = value
    m.n = n
    return m


@cython.cfunc
def _tower_pow_c(v: object, b: cython.Py_ssize_t, c: cython.Py_ssize_t, n: object) -> object:
    """Raise v to b^c mod n: C-level outer loop, built-in pow() for inner step."""
    i: cython.Py_ssize_t
    b_obj: object = b  # box once so pow() sees a Python int, not a C Py_ssize_t
    if b == 2:
        for i in range(c):
            v = v * v % n
            if v == 0 or v == 1:
                break
    else:
        for i in range(c):
            v = pow(v, b_obj, n)
            if v == 0 or v == 1:
                break
    return v


@cython.final
@cython.freelist(64)
@cython.cclass
class mod:
    """Cython-optimized integer modulo n with the same API as modulo._mod.mod."""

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
        if type(other) is mod:
            other_mod: mod = other
            return self.value == other_mod.value and self.n == other_mod.n
        if type(other) is int:
            o: object = other
            if o < 0 or o >= self.n:
                o = o % self.n
            return self.value == o
        return NotImplemented

    # --- arithmetic ---

    def __neg__(self):
        if self.value == 0:
            return _new_mod(self.value, self.n)
        return _new_mod(self.n - self.value, self.n)

    def __add__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        n: object = self.n
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        s: object = self.value + other_mod.value
        if s >= n:
            s = s - n
        return _new_mod(s, n)

    def __sub__(self, other):
        n: object = self.n
        if type(other) is int:
            o: object = other % n
            d: object = self.value - o
            if d < 0:
                d = d + n
            return _new_mod(d, n)
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        d: object = self.value - other_mod.value
        if d < 0:
            d = d + n
        return _new_mod(d, n)

    def __mul__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        n: object = self.n
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        return _new_mod(self.value * other_mod.value % n, n)

    def __truediv__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        n: object = self.n
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        if _HAS_GMPY2:
            try:
                inverse: object = int(_gmpy2.invert(other_mod.value, n))
            except ZeroDivisionError:
                raise ValueError(f"{other_mod.value} is not invertible modulo {n}.") from None
        else:
            try:
                inverse: object = pow(other_mod.value, -1, n)
            except ValueError:
                raise ValueError(f"{other_mod.value} is not invertible modulo {n}.") from None
        return _new_mod(self.value * inverse % n, n)

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError("Exponent must be an integer.")
        n: object = self.n
        if exponent > 2:  # Most common case first: large positive exponent
            if _HAS_GMPY2:
                return _new_mod(int(_gmpy2.powmod(self.value, exponent, n)), n)
            return _new_mod(pow(self.value, exponent, n), n)
        if exponent == 2:
            return _new_mod(self.value * self.value % n, n)
        if exponent == 1:
            return _new_mod(self.value, n)
        if exponent == 0:
            return _new_mod(0 if n == 1 else 1, n)
        # exponent < 0: compute inverse then raise
        if _HAS_GMPY2:
            try:
                inv: object = int(_gmpy2.invert(self.value, n))
            except ZeroDivisionError:
                raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
            return _new_mod(int(_gmpy2.powmod(inv, -exponent, n)), n)
        try:
            inv: object = pow(self.value, -1, n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
        return _new_mod(pow(inv, -exponent, n), n)

    def tower_pow(self, b: int, c: int) -> "mod":
        """Compute self^(b^c) mod n by raising to b exactly c times."""
        if c < 0:
            raise ValueError("c must be non-negative.")
        n: object = self.n
        if n == 1:
            return _new_mod(0, n)
        if c == 0:
            return _new_mod(self.value, n)
        if b == 0:
            return _new_mod(1 % n, n)
        if b == 1:
            return _new_mod(self.value, n)
        if _HAS_GMPY2:
            bc_bits: object = c * b.bit_length()
            if bc_bits <= 1_000_000:
                # b^c fits in memory: one powmod call beats c iterations
                return _new_mod(int(_gmpy2.powmod(self.value, b ** c, n)), n)
            # enormous exponent tower: iterate to avoid materializing b^c
            v: object = _gmpy2.mpz(self.value)
            n_g: object = _gmpy2.mpz(n)
            b_g: object = _gmpy2.mpz(b)
            for _ in range(c):
                v = _gmpy2.powmod(v, b_g, n_g)
                if v == 0 or v == 1:
                    break
            return _new_mod(int(v), n)
        if b <= _MAXSIZE and c <= _MAXSIZE:
            b_c: cython.Py_ssize_t = b
            c_c: cython.Py_ssize_t = c
            return _new_mod(_tower_pow_c(self.value, b_c, c_c, n), n)
        v2: object = self.value
        for _ in range(c):
            v2 = pow(v2, b, n)
            if v2 == 0 or v2 == 1:
                break
        return _new_mod(v2, n)

    # --- helpers ---

    def _inverse(self):
        """Return the multiplicative inverse modulo n, if it exists."""
        n: object = self.n
        if _HAS_GMPY2:
            try:
                return _new_mod(int(_gmpy2.invert(self.value, n)), n)
            except ZeroDivisionError:
                raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
        try:
            return _new_mod(pow(self.value, -1, n), n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {n}.") from None

    def _check(self, other):
        """Raise TypeError if other is not a mod object with the same modulus."""
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        if self.n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
