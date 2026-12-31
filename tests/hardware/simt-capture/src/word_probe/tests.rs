use super::*;

fn table() -> Vec<u8> {
    (0..TABLE as u32).flat_map(table_row).collect()
}

/// No two rows of the table are the same, and each says itself in its first number.
#[test]
fn a_row_says_its_token() {
    let t = table();
    let rows: std::collections::BTreeSet<&[u8]> = t.chunks_exact(ROW).collect();
    assert_eq!((rows.len(), non_finite(&t)), (TABLE, 0));
    assert!(
        (0..TABLE).all(|i| u16::from_le_bytes([t[i * ROW], t[i * ROW + 1]]) & 0xfff == i as u16)
    );
}

/// Two records one after another share no token at any place, and a block's tokens are those that
/// `token` says.
#[test]
fn each_record_has_new_tokens_everywhere() {
    for r in [1, 77, 4095, 4096, 1 << 40] {
        let b = block(r, 4096);
        assert!(b
            .chunks_exact(4)
            .enumerate()
            .all(|(j, w)| w == token(r, j).to_le_bytes()));
        assert!((1..TABLE as u64).all(|d| token(r, 5) != token(r + d, 5)));
    }
}

/// The tokens that a record has in its rows and those of the records near it at one place are all
/// others, so an old token is never named another row's.
#[test]
fn an_old_token_is_no_other_rows_token() {
    let rows: Vec<u32> = (0..2 * ROWS).map(|k| token(500, k)).collect();
    let near = (1..=NEAR)
        .map(|d| token(500 - d, ROWS))
        .chain([token(501, ROWS)]);
    assert!(near.into_iter().all(|w| !rows.contains(&w)));
}

/// Each kind of wrong token gets its name: an old one, another row's, the next record's, one of no
/// record near, and bytes of two rows.
#[test]
fn a_wrong_token_is_named() {
    let t = table();
    let row = |id: u32| &t[id as usize * ROW..(id as usize + 1) * ROW];
    let (r, first, i) = (5_000, 1008, 15);
    let said = |id: u32| named(&t, row(id), r, first, i);
    assert_eq!(said(token(r, first + i)), None);
    assert_eq!(said(token(r - 1, first + i)), Some(Wrong::Old(1)));
    assert_eq!(said(token(r - 3, first + i)), Some(Wrong::Old(3)));
    assert_eq!(said(token(r, first + 2)), Some(Wrong::Row(2)));
    assert_eq!(said(token(r + 1, first + i)), Some(Wrong::Next));
    assert_eq!(
        said(token(r - 1000, first + i)),
        Some(Wrong::Other(token(r - 1000, first + i)))
    );
    let mut torn = row(token(r, first + i)).to_vec();
    torn[ROW / 2..].copy_from_slice(&row(token(r - 1, first + i))[ROW / 2..]);
    assert_eq!(named(&t, &torn, r, first, i), Some(Wrong::Torn));
}

/// The lookup resolves for both vendors.
#[test]
fn the_lookup_resolves_on_either_vendor() {
    let at = [1 << 32, 2 << 32, 3 << 32, 4 << 32];
    let h100 =
        coral_kernel_h100::contracts::rows::embed::embed::variant(0, ParamIxWire(0), ROWS).unwrap();
    let mi210 = coral_kernel_mi210::contracts::rows::embed::embed::variant(0, ParamIxWire(0), ROWS)
        .unwrap();
    for (cuda, c) in [
        (true, h100.contract().unwrap()),
        (false, mi210.contract().unwrap()),
    ] {
        let (slots, grid) =
            launch_words(c, launch_digest(cuda, ENTRY).unwrap(), ROWS as u64, &at).unwrap();
        assert_eq!((slots.len(), grid[0] as usize), (7, ROWS), "cuda {cuda}");
    }
}

#[test]
fn options_parse_and_refuse() {
    let of = |s: &str| parse(s.split(' ').map(str::to_string));
    let all = format!(
        "--vendor cuda --repo r --objects o --root c --commit {}",
        "0".repeat(40)
    );
    let o = of(&format!("{all} --seconds 7 --gpus 2")).unwrap();
    assert_eq!((o.cuda, o.seconds, o.gpus, o.dry), (true, 7, 2, false));
    for bad in [
        "--vendor x",
        "--seconds 0",
        "--gpus",
        "--commit abc",
        "--what 1",
    ] {
        assert!(of(&format!("{all} {bad}")).is_err(), "{bad}");
    }
    assert!(of("--vendor hip --repo r").is_err());
}
