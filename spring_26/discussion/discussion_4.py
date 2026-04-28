from modulo import mod, gcd
import random as randint

def not_minus_one(n, m):
    s = m
    while s & 1:
        s >>= 1
    while True:
        w = mod(0,n)
        while gcd(w.value, n) != 1:
            w = mod(randint(1, n - 1), n)
        while w.value != 1:
            w_previous = w
            w **= 2
        d = gcd(w_previous.value - 1, n)
        if d != 1:
            return d
        