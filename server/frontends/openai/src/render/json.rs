//! **Response text pieces**: decimal numbers and JSON string escaping, and two UTF-8 byte markers.

/// The marker of a UTF-8 continuation byte (`10xxxxxx`).
pub const UTF8_CONT: u32 = 0x80;

/// The lead-byte marker of a two-byte UTF-8 sequence (`110xxxxx`).
pub const UTF8_LEAD_2: u32 = 0xC0;

/// Appends `n` in decimal. Below 2^64 it allocates nothing of its own: a reply that returns its
/// prompt's token ids writes one number for each.
pub fn push_dec(out: &mut Vec<u8>, n: u128) {
    let Ok(mut rest) = u64::try_from(n) else {
        return out.extend_from_slice(n.to_string().as_bytes());
    };
    // 2^64 has 20 digits. They are filled from the last one on and appended at once, so `out` grows
    // at most once.
    let (mut digits, mut from) = ([0; 20], 20);
    loop {
        from -= 1;
        digits[from] = b'0' + (rest % 10) as u8;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    out.extend_from_slice(&digits[from..]);
}

/// **Appends `s` as the inside of a JSON string**: `"` and `\` behind a backslash, a control byte
/// below 0x20 as `\u00xx` (lowercase hex), every other byte as itself (UTF-8 passes through). A
/// client decoding the string reads exactly `s` back (the request parse's reader does:
/// `parse::json`'s tests), and the escaped text holds no line feed, so each server-sent event stays
/// on one line.
pub fn push_esc(out: &mut Vec<u8>, s: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &c in s {
        match c {
            b'"' | b'\\' => out.extend_from_slice(&[b'\\', c]),
            0..=0x1f => out.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[usize::from(c >> 4)],
                HEX[usize::from(c & 0xf)],
            ]),
            _ => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping_and_decimals_are_exact() {
        let mut out = Vec::new();
        push_esc(&mut out, b"a\"b\\c\n\x01\x1f\x7f\xc3\xa9/");
        assert_eq!(
            out,
            b"a\\\"b\\\\c\\u000a\\u0001\\u001f\x7f\xc3\xa9/".to_vec()
        );
        let mut d = Vec::new();
        push_dec(&mut d, 0);
        d.push(b' ');
        push_dec(&mut d, u128::from(u64::MAX) + 1);
        assert_eq!(d, b"0 18446744073709551616".to_vec());
        // The shortest and longest number of each length, appended to bytes that are already there.
        let ends = (0..20).flat_map(|k| [10u128.pow(k) - 1, 10u128.pow(k), 10u128.pow(k) + 7]);
        for n in ends.chain([
            128_009,
            u128::from(u32::MAX),
            u128::from(u64::MAX),
            u128::MAX,
        ]) {
            let mut d = b"[1,".to_vec();
            push_dec(&mut d, n);
            assert_eq!(d, format!("[1,{n}").into_bytes());
        }
    }
}
