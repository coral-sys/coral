//! The digest index of the SIMT backend's kernel table (`SimtCore::by_digest`).
use super::{digest_key, first_at, note_kernel};

#[test]
fn one_keys_entries_are_found_from_its_first_in_load_order() {
    // Three digests; the second and the fourth entry share a key (first eight bytes) but not their
    // bytes.
    let codes: [&[u8]; 4] = [&[9; 32], &[1; 32], &[5; 32], &[1, 1, 1, 1, 1, 1, 1, 1, 7]];
    let mut index = Vec::new();
    for (at, c) in codes.iter().enumerate() {
        note_kernel(&mut index, (digest_key(c), at, None));
    }
    let key = digest_key(&[1; 32]);
    let from = first_at(&index, key);
    let places: Vec<usize> = index[from..]
        .iter()
        .take_while(|(k, ..)| *k == key)
        .map(|(_, at, _)| *at)
        .collect();
    assert_eq!(places, vec![1, 3]);
    assert_eq!(first_at(&index, digest_key(&[0; 32])), 0);
    assert_eq!(first_at(&index, digest_key(&[0xff; 32])), index.len());
    assert!(index.windows(2).all(|w| w[0] <= w[1]));
}
