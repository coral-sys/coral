//! Numbers as the words that a kernel takes.

/// The bits of the f32 nearest to `num / den`, the even one of two equally near. Every fraction
/// over 0 of 64-bit words is a normal f32: the least is 2^-64. A contract computes the epsilon of a
/// norm by it, so that the kernel's word and the operation's fraction are one number.
pub const fn bits_of(num: usize, den: usize) -> u32 {
    assert!(num > 0 && den > 0, "a fraction over 0");
    let (mut n, mut d, mut exponent) = (num as u128, den as u128, 127);
    while n < d {
        n <<= 1;
        exponent -= 1;
    }
    while n >= d << 1 {
        d <<= 1;
        exponent += 1;
    }
    // Now 1 <= n / d < 2. A mantissa that rounds up to 2 carries into the exponent.
    let (whole, rest) = ((n << 23) / d, (n << 23) % d);
    let up = 2 * rest > d || 2 * rest == d && whole % 2 == 1;
    (exponent << 23) + (whole as u32 - (1 << 23)) + up as u32
}

const _: () = assert!(bits_of(1, 100_000) == 0x3727_C5AC && bits_of(1, 1_000_000) == 0x3586_37BD);
const _: () = assert!(bits_of(1, usize::MAX) == 0x1F80_0000);
const _: () =
    assert!(bits_of((1 << 24) + 1, 1) == 0x4B80_0000 && bits_of((1 << 24) + 3, 1) == 0x4B80_0002);
