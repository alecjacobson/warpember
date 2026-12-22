"""Signed 256-bit arithmetic in Warp. Inputs and products use little-endian words.

The signed length records both the sign and the number of live words. Zero
is always encoded with length zero. Overflow has length 9 and is sticky.
The bounds in planes.py preclude it for validated geometric inputs.
"""

import warp as wp

Words = wp.types.vector(length=8, dtype=wp.uint32)
OVERFLOW = wp.constant(9)


@wp.struct
class Wide:
    words: Words
    length: int


@wp.func
def from_i64(x: wp.int64) -> Wide:
    value = wp.uint64(x)
    if x < wp.int64(0):
        value = wp.uint64(0) - value
    result = Wide()
    result.words[0] = wp.uint32(value)
    result.words[1] = wp.uint32(value >> wp.uint64(32))
    result.length = int(value != wp.uint64(0)) + int(result.words[1] != wp.uint32(0))
    if x < wp.int64(0):
        result.length = -result.length
    return result


@wp.func
def opposite(x: Wide) -> Wide:
    result = x
    if x.length != OVERFLOW:
        result.length = -x.length
    return result


@wp.func
def sign(x: Wide) -> int:
    if x.length == OVERFLOW:
        return OVERFLOW
    return int(x.length > 0) - int(x.length < 0)


@wp.func
def compare_magnitude(x: Wide, y: Wide) -> int:
    nx = wp.abs(x.length)
    ny = wp.abs(y.length)
    if nx == OVERFLOW or ny == OVERFLOW:
        return OVERFLOW
    if nx != ny:
        return int(nx > ny) - int(nx < ny)
    for j in range(nx):
        i = nx - 1 - j
        if x.words[i] != y.words[i]:
            return int(x.words[i] > y.words[i]) - int(x.words[i] < y.words[i])
    return 0


@wp.func(inline=False)
def add(x: Wide, y: Wide) -> Wide:
    result = Wide()
    if x.length == OVERFLOW or y.length == OVERFLOW:
        result.length = OVERFLOW
        return result
    if x.length == 0:
        return y
    if y.length == 0:
        return x
    if (x.length < 0) == (y.length < 0):
        n = wp.max(wp.abs(x.length), wp.abs(y.length))
        carry = wp.uint64(0)
        for i in range(n):
            total = wp.uint64(x.words[i]) + wp.uint64(y.words[i]) + carry
            result.words[i] = wp.uint32(total)
            carry = total >> wp.uint64(32)
        if carry != wp.uint64(0):
            if n == 8:
                result.length = OVERFLOW
                return result
            result.words[n] = wp.uint32(carry)
            n += 1
        result.length = sign(x) * n
        return result
    order = compare_magnitude(x, y)
    if order == 0:
        return result
    # The larger magnitude determines the result's sign.
    a = x if order > 0 else y
    b = y if order > 0 else x
    borrow = wp.uint64(0)
    top = wp.int32(0)
    for i in range(wp.abs(a.length)):
        diff = wp.uint64(a.words[i]) - wp.uint64(b.words[i]) - borrow
        result.words[i] = wp.uint32(diff)
        borrow = diff >> wp.uint64(63)
        if wp.uint32(diff) != wp.uint32(0):
            top = i + 1
    result.length = sign(a) * top
    return result


@wp.func
def sub(x: Wide, y: Wide) -> Wide:
    return add(x, opposite(y))


@wp.func(inline=False)
def mul(x: Wide, y: Wide) -> Wide:
    """Accumulate one product per uint64 cell and check the ninth word."""
    result = Wide()
    nx = wp.abs(x.length)
    ny = wp.abs(y.length)
    if nx == OVERFLOW or ny == OVERFLOW or nx + ny > 9:
        result.length = OVERFLOW
        return result
    if nx == 0 or ny == 0:
        return result
    n = nx + ny - 1
    for i in range(nx):
        carry = wp.uint64(0)
        for j in range(ny):
            total = wp.uint64(x.words[i]) * wp.uint64(y.words[j]) + wp.uint64(result.words[i + j]) + carry
            result.words[i + j] = wp.uint32(total)
            carry = total >> wp.uint64(32)
        if carry != wp.uint64(0):
            if i + ny == 8:
                result.length = OVERFLOW
                return result
            result.words[i + ny] = wp.uint32(carry)
            if i + 1 == nx:
                n += 1
    result.length = sign(x) * sign(y) * n
    return result


@wp.func
def as_double(x: Wide) -> wp.float64:
    """Convert a valid wide value for display, after any cancellation."""
    total = wp.float64(0)
    if x.length == OVERFLOW:
        return wp.float64(wp.NAN)
    n = wp.abs(x.length)
    for i in range(n):
        total = total * wp.float64(4294967296.0) + wp.float64(x.words[n - 1 - i])
    return -total if x.length < 0 else total
