# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, initializedcheck=False, cdivision=True
import cython
import sys

try:
    import gmpy2 as _gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

_MAXSIZE = sys.maxsize
# Safe threshold for uint64 multiplication: (n-1)^2 < 2^64  ↔  n <= 2^32-1
# Stored as Python int so the __init__ comparison stays a fast Python-int check.
_U64_LIMIT = 4294967296  # 2^32


@cython.cfunc
@cython.inline
def _new_mod(value: object, n: object, n64: cython.ulonglong) -> object:
    """Allocate a mod bypassing __init__ — value must already be reduced mod n.
    n64 is the C-level copy of n when n < 2^32, else 0 (disables the fast path)."""
    m: mod = mod.__new__(mod)
    m.value = value
    m.n = n
    m._n64 = n64
    return m


@cython.cfunc
@cython.inline
def _pow_mod_u64(v: cython.ulonglong, e: cython.Py_ssize_t, n: cython.ulonglong) -> cython.ulonglong:
    """Modular exponentiation in pure C. Requires v < n < 2^32 and e > 0.
    Uses right-to-left binary method; all intermediates fit in uint64."""
    result: cython.ulonglong = 1
    while e > 0:
        if e & 1:
            result = result * v % n
        v = v * v % n
        e >>= 1
    return result


@cython.cfunc
def _tower_pow_c(v: object, b: cython.Py_ssize_t, c: cython.Py_ssize_t,
                 n: object, n64: cython.ulonglong) -> object:
    """Raise v to b^c mod n: C-level outer loop, built-in pow() for inner step.
    When n64 != 0 (n < 2^32) the b==2 case runs entirely in C registers."""
    i: cython.Py_ssize_t
    if n64 and b == 2:
        # Pure C squaring loop — no Python object allocation per step
        vv: cython.ulonglong = v
        for i in range(c):
            vv = vv * vv % n64
            if vv == 0 or vv == 1:
                break
        r: object = vv
        return r
    b_obj: object = b  # box once so pow() sees a Python int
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
    # C-level copy of n for the fast path (n < 2^32); 0 means slow path.
    _n64 = cython.declare(cython.ulonglong, visibility="private")

    def __init__(self, value: object, n: object):
        if n <= 0:
            raise ValueError("Modulus n must be a positive integer.")
        self.n = n
        self.value = value % n
        # Set C-level copy of n for the fast arithmetic path; 0 means slow path.
        if n < _U64_LIMIT:
            n64: cython.ulonglong = n
            self._n64 = n64
        else:
            self._n64 = 0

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
            return _new_mod(self.value, self.n, self._n64)
        return _new_mod(self.n - self.value, self.n, self._n64)

    def __add__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        n: object = self.n
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        nv: cython.ulonglong = self._n64
        if nv:  # C fast path: both values fit in uint64
            av: cython.ulonglong = self.value
            ov: cython.ulonglong = other_mod.value
            sv: cython.ulonglong = av + ov
            if sv >= nv:
                sv -= nv
            r: object = sv
            return _new_mod(r, n, nv)
        s: object = self.value + other_mod.value
        if s >= n:
            s = s - n
        return _new_mod(s, n, 0)

    def __sub__(self, other):
        n: object = self.n
        if type(other) is int:
            o: object = other % n
            nv: cython.ulonglong = self._n64
            if nv:
                av: cython.ulonglong = self.value
                ov: cython.ulonglong = o
                dv: cython.ulonglong = av - ov if av >= ov else av + nv - ov
                r: object = dv
                return _new_mod(r, n, nv)
            d: object = self.value - o
            if d < 0:
                d = d + n
            return _new_mod(d, n, 0)
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        nv2: cython.ulonglong = self._n64
        if nv2:
            av2: cython.ulonglong = self.value
            ov2: cython.ulonglong = other_mod.value
            dv2: cython.ulonglong = av2 - ov2 if av2 >= ov2 else av2 + nv2 - ov2
            r2: object = dv2
            return _new_mod(r2, n, nv2)
        d2: object = self.value - other_mod.value
        if d2 < 0:
            d2 = d2 + n
        return _new_mod(d2, n, 0)

    def __mul__(self, other):
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        n: object = self.n
        if n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        nv: cython.ulonglong = self._n64
        if nv:  # C fast path: product < n^2 < 2^64
            av: cython.ulonglong = self.value
            ov: cython.ulonglong = other_mod.value
            rv: cython.ulonglong = av * ov % nv
            r: object = rv
            return _new_mod(r, n, nv)
        return _new_mod(self.value * other_mod.value % n, n, 0)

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
        nv: cython.ulonglong = self._n64
        if nv:
            av: cython.ulonglong = self.value
            iv: cython.ulonglong = inverse
            rv: cython.ulonglong = av * iv % nv
            r: object = rv
            return _new_mod(r, n, nv)
        return _new_mod(self.value * inverse % n, n, 0)

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError("Exponent must be an integer.")
        n: object = self.n
        nv: cython.ulonglong = self._n64
        if exponent > 2:  # Most common case first: large positive exponent
            if nv and exponent <= _MAXSIZE:
                # Pure C modular exponentiation — fastest for n < 2^32
                ev: cython.Py_ssize_t = exponent
                vv: cython.ulonglong = self.value
                rv: cython.ulonglong = _pow_mod_u64(vv, ev, nv)
                r: object = rv
                return _new_mod(r, n, nv)
            if _HAS_GMPY2:
                return _new_mod(int(_gmpy2.powmod(self.value, exponent, n)), n, nv)
            return _new_mod(pow(self.value, exponent, n), n, nv)
        if exponent == 2:
            if nv:
                av: cython.ulonglong = self.value
                rv2: cython.ulonglong = av * av % nv
                r2: object = rv2
                return _new_mod(r2, n, nv)
            return _new_mod(self.value * self.value % n, n, 0)
        if exponent == 1:
            return _new_mod(self.value, n, nv)
        if exponent == 0:
            return _new_mod(0 if n == 1 else 1, n, nv)
        # exponent < 0: compute inverse then raise
        if _HAS_GMPY2:
            try:
                inv: object = int(_gmpy2.invert(self.value, n))
            except ZeroDivisionError:
                raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
            if nv and -exponent <= _MAXSIZE:
                ev2: cython.Py_ssize_t = -exponent
                inv_v: cython.ulonglong = inv
                r3: object = _pow_mod_u64(inv_v, ev2, nv)
                return _new_mod(r3, n, nv)
            return _new_mod(int(_gmpy2.powmod(inv, -exponent, n)), n, nv)
        try:
            inv: object = pow(self.value, -1, n)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
        if nv and -exponent <= _MAXSIZE:
            ev3: cython.Py_ssize_t = -exponent
            inv_v2: cython.ulonglong = inv
            r4: object = _pow_mod_u64(inv_v2, ev3, nv)
            return _new_mod(r4, n, nv)
        return _new_mod(pow(inv, -exponent, n), n, nv)

    def tower_pow(self, b: int, c: int) -> "mod":
        """Compute self^(b^c) mod n by raising to b exactly c times."""
        if c < 0:
            raise ValueError("c must be non-negative.")
        n: object = self.n
        if n == 1:
            return _new_mod(0, n, 0)
        if c == 0:
            return _new_mod(self.value, n, self._n64)
        if b == 0:
            return _new_mod(1 % n, n, self._n64)
        if b == 1:
            return _new_mod(self.value, n, self._n64)
        if _HAS_GMPY2:
            bc_bits: object = c * b.bit_length()
            if bc_bits <= 1_000_000:
                # b^c fits in memory: one powmod call is faster than c iterations
                return _new_mod(int(_gmpy2.powmod(self.value, b ** c, n)), n, self._n64)
            # enormous exponent tower: iterate to avoid materializing b^c
            v: object = _gmpy2.mpz(self.value)
            n_g: object = _gmpy2.mpz(n)
            b_g: object = _gmpy2.mpz(b)
            for _ in range(c):
                v = _gmpy2.powmod(v, b_g, n_g)
                if v == 0 or v == 1:
                    break
            return _new_mod(int(v), n, self._n64)
        if b <= _MAXSIZE and c <= _MAXSIZE:
            b_c: cython.Py_ssize_t = b
            c_c: cython.Py_ssize_t = c
            return _new_mod(_tower_pow_c(self.value, b_c, c_c, n, self._n64), n, self._n64)
        v2: object = self.value
        for _ in range(c):
            v2 = pow(v2, b, n)
            if v2 == 0 or v2 == 1:
                break
        return _new_mod(v2, n, self._n64)

    # --- helpers ---

    def _inverse(self):
        """Return the multiplicative inverse modulo n, if it exists."""
        n: object = self.n
        if _HAS_GMPY2:
            try:
                return _new_mod(int(_gmpy2.invert(self.value, n)), n, self._n64)
            except ZeroDivisionError:
                raise ValueError(f"{self.value} is not invertible modulo {n}.") from None
        try:
            return _new_mod(pow(self.value, -1, n), n, self._n64)
        except ValueError:
            raise ValueError(f"{self.value} is not invertible modulo {n}.") from None

    def _check(self, other):
        """Raise TypeError if other is not a mod object with the same modulus."""
        if type(other) is not mod:
            raise TypeError("Both operands must be mod objects with the same modulus.")
        other_mod: mod = other
        if self.n != other_mod.n:
            raise TypeError("Both operands must be mod objects with the same modulus.")
