//! Tests a launch's bytes against bytes written by hand, and its digest against one computed in
//! Python.
use super::*;

/// The digests of [`launch`] with the symbols `reduce` and `reduce2`, computed in Python:
/// `hashlib.sha256` over `f(b'coral/launch/1') + f(code) + f(kind) + pack('<Q', n)` and then each
/// of the `n` words as its form byte and its value, where `f(b) = pack('<Q', len(b)) + b`.
const LAUNCH_REDUCE: &str = "944b7baeaa3e1956e708cd112c1573127bda3b4a10d66051a2c0b523d91599ff";
const LAUNCH_REDUCE2: &str = "56644c4c4392ed115c084f154cfaf400571ed4324f0ed723f5e9960bd2642716";

fn launch(symbol: &str) -> LaunchKey {
    let words = vec![
        KeyWord::Text(symbol.into()),
        KeyWord::Nat(4),
        KeyWord::Nat(1),
        KeyWord::Nat(1),
        KeyWord::Int(-3),
        KeyWord::Bytes(vec![1, 2]),
        KeyWord::Absent,
    ];
    LaunchKey {
        kind: "coral.simt/kernel".into(),
        words,
    }
}

#[test]
fn a_launch_has_the_digest_that_another_program_gives() {
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        hex(launch_digest(&[0x80; 32], &launch("reduce"))),
        LAUNCH_REDUCE
    );
    assert_eq!(
        hex(launch_digest(&[0x80; 32], &launch("reduce2"))),
        LAUNCH_REDUCE2,
        "one code object, another symbol"
    );
}

#[test]
fn a_launch_has_these_bytes() {
    let part = |b: &[u8]| [&(b.len() as u64).to_le_bytes(), b].concat();
    for i in [0, 7, -1, i64::MIN, i64::MAX] {
        let words = vec![
            KeyWord::Nat(258),
            KeyWord::Int(i),
            KeyWord::Text("\u{e9}".into()),
            KeyWord::Bytes(vec![9]),
            KeyWord::Absent,
        ];
        let want = [
            part(b"coral/launch/1"),
            part(&[3; 32]),
            part(b"a/b"),
            vec![5, 0, 0, 0, 0, 0, 0, 0],
            vec![0, 2, 1, 0, 0, 0, 0, 0, 0],
            [&[1][..], &i.to_le_bytes()].concat(),
            vec![2, 2, 0, 0, 0, 0, 0, 0, 0, 0xc3, 0xa9],
            vec![3, 1, 0, 0, 0, 0, 0, 0, 0, 9],
            vec![4],
        ];
        assert_eq!(
            launch_bytes(
                &[3; 32],
                &LaunchKey {
                    kind: "a/b".into(),
                    words
                }
            ),
            want.concat(),
            "{i}"
        );
    }
}
