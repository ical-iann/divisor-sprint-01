"""Divisor-sum sprint: exact sigma(X) for up to 128 values of X < 2^62.

Pipeline per value: strip prime factors <= 1000 with batched primorial
gcds, then factor the remaining cofactor with deterministic Miller-Rabin
(valid for < 2^64), perfect-square splitting, and Pollard-Brent rho with
batched gcds and deterministic restarts.  Sigma follows from the prime
factorisation.  Duplicate inputs are cached within the run.
"""

from math import gcd, isqrt
from os import environ, listdir, makedirs

# All primes up to 1000.
_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
    71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
    151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
    233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
    317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
    419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499,
    503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601,
    607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691,
    701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809,
    811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907,
    911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
)


def _chunks():
    """Group the small primes into primorial chunks below 2^128.

    One gcd against a chunk product reveals every prime in the chunk that
    divides n, which is far cheaper than trial-dividing by each prime.
    """
    chunks = []
    prod = 1
    group = []
    for p in _PRIMES:
        if prod * p >= 1 << 128:
            chunks.append((prod, tuple(group)))
            prod = 1
            group = []
        prod *= p
        group.append(p)
    if group:
        chunks.append((prod, tuple(group)))
    return chunks


_CHUNKS = _chunks()


def _is_prime(n):
    """Deterministic Miller-Rabin for n < 2^64.

    The caller guarantees n is coprime to every prime <= 1000 (small
    factors are stripped first, and rho factors / square roots of such an
    n inherit the property), apart from the tiny cases handled up front.
    Fewer bases are used below proven thresholds; the seven-base set
    {2, 325, 9375, 28178, 450775, 9780504, 1795265022} is deterministic
    for all n < 2^64.
    """
    if n < 4:
        return n > 1
    if n % 2 == 0:
        return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    if n < 3215031751:
        bases = (2, 3, 5, 7)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    elif n < 341550071728321:
        bases = (2, 3, 5, 7, 11, 13, 17)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    for a in bases:
        if a >= n:
            a %= n
            if a == 0:
                continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """Return a nontrivial factor of composite n via Pollard-Brent.

    Differences are accumulated into one product and a single gcd is taken
    per batch of 128 steps.  If a batch (or a whole polynomial, e.g. the
    x^2 + 1 walk starting at 2 on unlucky inputs) collapses to n, we first
    backtrack step by step and otherwise restart deterministically with
    the next constant and seed.
    """
    if n % 2 == 0:
        return 2
    c = 1
    seed = 2
    while True:
        y = seed
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                if lim >= 4:
                    # Unrolled by four with the product reduction delayed
                    # to once per group: q stays below ~2^310, so the
                    # multiplications are cheaper than a mod per step.
                    # lim is 128 or a power of two, hence divisible by 4
                    # whenever it is at least 4.
                    for _ in range(lim // 4):
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        q %= n
                else:
                    for _ in range(lim):
                        y = (y * y + c) % n
                        q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 22:
                break
        if g == n:
            # Backtrack through the last batch one step at a time.
            g = 1
            steps = 0
            while g == 1 and steps < 10000:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                steps += 1
        if 1 < g < n:
            return g
        c += 1
        seed += 1


def _factor_into(n, fac, mult):
    """Add the prime factorisation of n (coprime to primes <= 1000) into
    fac, with every exponent scaled by mult."""
    if n == 1:
        return
    if _is_prime(n):
        fac[n] = fac.get(n, 0) + mult
        return
    root = isqrt(n)
    if root * root == n:
        _factor_into(root, fac, mult * 2)
        return
    d = _rho(n)
    _factor_into(d, fac, mult)
    _factor_into(n // d, fac, mult)


def sigma(x):
    """Exact sum of the positive divisors of x."""
    fac = {}
    n = x
    for prod, group in _CHUNKS:
        if n == 1:
            break
        g = gcd(n, prod)
        if g > 1:
            for p in group:
                if g % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    fac[p] = e
                    if n == 1:
                        break
    if n > 1:
        _factor_into(n, fac, 1)
    result = 1
    for p, e in fac.items():
        if e == 1:
            result *= p + 1
        else:
            result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = sorted(listdir(in_dir))[0]
    with open(in_dir + "/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    count = nums[0] if nums else 0
    cache = {}
    lines = []
    for x in nums[1:1 + count]:
        value = cache.get(x)
        if value is None:
            value = sigma(x)
            cache[x] = value
        lines.append(str(value))
    makedirs(out_dir, exist_ok=True)
    stem = name.rsplit(".", 1)[0] if "." in name else name
    with open(out_dir + "/" + stem + ".out", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
