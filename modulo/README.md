# modulo

Integer modular arithmetic for Python, with an optional compiled Cython backend.

## Installation

```bash
pip install -e .
```

To also build the fast Cython backend (TA-only):

```bash
pip install cython
python modulo/_build.py
```

The package automatically uses the compiled backend when available, silently
falling back to pure Python otherwise.  Check which is active:

```python
import modulo
print(modulo._backend)   # "cython" or "python"
```

---

## Quick start

```python
from modulo import mod

x = mod(7, 11)   # represents 7 (mod 11)
print(x)         # 7 (mod 11)
print(x ** 100)  # 2 (mod 11)  — fast modular exponentiation
```

---

## API reference

### Construction

```python
mod(value: int, n: int)
```

Creates the element `value mod n`.  `n` must be a positive integer; `value`
may be any integer (negative values are reduced automatically).

```python
mod(0, 5)    # 0 (mod 5)
mod(13, 5)   # 3 (mod 5)
mod(-1, 5)   # 4 (mod 5)
```

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `.value`  | `int` | Canonical representative in `[0, n)` |
| `.n`      | `int` | Modulus |

### Arithmetic operators

All binary operators require both operands to be `mod` objects **with the same
modulus**, except subtraction which also accepts a plain `int` on the right.

| Expression | Result | Notes |
|------------|--------|-------|
| `x + y`    | `mod`  | Addition mod n |
| `x - y`    | `mod`  | Subtraction mod n; `y` may be an `int` |
| `-x`       | `mod`  | Negation mod n |
| `x * y`    | `mod`  | Multiplication mod n |
| `x / y`    | `mod`  | Modular division — raises `ValueError` if `y` has no inverse |
| `x ** k`   | `mod`  | Exponentiation by integer `k`; negative `k` computes inverse then power |

```python
a = mod(3, 7)
b = mod(5, 7)

a + b   # 1 (mod 7)
a - b   # 5 (mod 7)
a * b   # 1 (mod 7)
a / b   # 2 (mod 7)   since 5 * 3 ≡ 1 (mod 7), so 3/5 = 3*3 = 9 ≡ 2
a ** 10 # 4 (mod 7)
a ** -1 # 5 (mod 7)   multiplicative inverse
```

### Tower power

```python
x.tower_pow(b: int, c: int) -> mod
```

Computes `x^(b^c) mod n` efficiently without materialising the (potentially
astronomical) exponent `b^c`.

```python
mod(2, 1_000_000_007).tower_pow(3, 1_000_000)   # 2^(3^1000000) mod 10^9+7
```

This is the recommended way to evaluate power towers in number-theory problems.

### Inverse

```python
x._inverse() -> mod
```

Returns the multiplicative inverse of `x` modulo `n`.  Equivalent to
`x ** -1`.  Raises `ValueError` if `gcd(x.value, n) != 1`.

```python
mod(3, 7)._inverse()   # 5 (mod 7)
```

### Comparison and conversion

```python
mod(3, 7) == mod(3, 7)   # True
mod(3, 7) == 3            # True   (int comparison reduces mod n first)
mod(3, 7) == mod(3, 11)   # False  (different moduli)

int(mod(3, 7))            # 3
```

`mod` objects are also hashable and support `__index__`, so they can be used
anywhere Python expects an integer index (e.g. `range(x)`, `list[x]`, etc.).

---

## Examples

### Fermat's little theorem

```python
from modulo import mod

p = 17
x = mod(5, p)
print(x ** (p - 1))   # 1 (mod 17)  — always 1 for prime p, gcd(5,p)=1
```

### Modular inverse via division

```python
a = mod(4, 15)
b = mod(7, 15)
print(a / b)   # 4 * 7^{-1} mod 15  = 4 * 13 = 52 ≡ 7 (mod 15)
```

### Discrete logarithm base 2 (brute-force)

```python
from modulo import mod

p, target = 1_000_000_007, 123456789
x = mod(1, p)
two = mod(2, p)
for k in range(p):
    x = x * two
    if x == target:
        print(f"2^{k+1} ≡ {target} (mod {p})")
        break
```

### Pollard's p-1 factoring

See `spring_26/examples/factor.py` for a complete demo that uses `mod` to
drive repeated modular exponentiations.

---

## Performance notes

* The **Cython backend** is 5–20× faster for large exponentiations and is
  recommended whenever you work with numbers above ~10⁶.
* The **pure-Python backend** optionally uses `gmpy2` (if installed) for
  `__pow__` and `tower_pow`, which closes most of the gap with Cython for
  very large inputs.
* Neither backend materialises big integers in tight loops; exponentiation
  always uses Python's built-in `pow(x, e, n)` three-argument form (O(log e)
  multiplications).
