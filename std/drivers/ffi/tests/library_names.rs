//! Shared objects' names and load orders: what must be read, and what must be refused.
use coral_driver_ffi::checks::elf::{
    dynamic_names, load_order, loadable_here, DynamicNames, ElfRefusal,
};
use coral_driver_ffi::checks::text::RawText;

fn text(s: &str) -> RawText {
    RawText(s.as_bytes().to_vec())
}

/// The first 64 bytes of an ELF file of 64 bits, the lowest byte first.
fn header(kind: u16, machine: u16) -> Vec<u8> {
    let mut b = vec![0u8; 64];
    b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    b[16..18].copy_from_slice(&kind.to_le_bytes());
    b[18..20].copy_from_slice(&machine.to_le_bytes());
    b
}

/// Where the text `s` of [`file`] stands in its table of names.
const S: u64 = 13;

/// A small shared object with the name `libsyn.so.1`. `extra` are entries (tag, value) of its
/// dynamic section behind its own; `s` is one text more in its table, at [`S`].
fn file(extra: &[(u64, u64)], s: &str) -> Vec<u8> {
    let names = format!("\0libsyn.so.1\0{s}\0");
    let from = 64 + 2 * 56u64;
    let long = 16 * (4 + extra.len() as u64);
    let table = from + long;
    let mut b = header(3, 62);
    b[32..40].copy_from_slice(&64u64.to_le_bytes());
    b[54..56].copy_from_slice(&56u16.to_le_bytes());
    b[56..58].copy_from_slice(&2u16.to_le_bytes());
    // In memory the file's bytes lie 0x1000 further, so that a place in memory is no place in the
    // file.
    for (kind, at, size) in [(1u32, 0, table + names.len() as u64), (2, from, long)] {
        let mut h = vec![0u8; 56];
        h[..4].copy_from_slice(&kind.to_le_bytes());
        h[8..16].copy_from_slice(&u64::to_le_bytes(at));
        h[16..24].copy_from_slice(&u64::to_le_bytes(at + 0x1000));
        h[32..40].copy_from_slice(&u64::to_le_bytes(size));
        b.extend(h);
    }
    let own = [(5, table + 0x1000), (10, names.len() as u64), (14, 1)];
    for (tag, value) in own.iter().chain(extra).chain(&[(0, 0)]) {
        b.extend(tag.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    b.extend(names.as_bytes());
    b
}

#[test]
fn a_files_own_name_and_its_needs_are_read() {
    let b = file(&[(1, S), (0x6fff_fef5, 0), (30, 8), (1, 4)], "libleaf.so.2");
    let d = dynamic_names(&b).expect("a whole file");
    assert_eq!(d.soname, Some(text("libsyn.so.1")));
    assert_eq!(d.needed, [text("libleaf.so.2"), text("syn.so.1")]);
}

#[test]
fn a_search_path_stays_in_the_files_own_folder() {
    for tag in [15, 29] {
        for good in ["$ORIGIN", "$ORIGIN:$ORIGIN/sys/lib", "${ORIGIN}/lib"] {
            assert!(dynamic_names(&file(&[(tag, S)], good)).is_ok(), "{good}");
        }
        for bad in ["/opt/lib", "$ORIGIN:/opt/lib", "$ORIGIN:", "", "lib"] {
            let r = dynamic_names(&file(&[(tag, S)], bad));
            assert_eq!(r.err(), Some(ElfRefusal::RunPath), "{bad:?}");
        }
    }
}

/// `DT_FILTER`, `DT_AUXILIARY`, `DT_AUDIT` and `DT_DEPAUDIT` make the loader load something else;
/// the last is unknown.
#[test]
fn a_tag_that_may_change_what_is_loaded_is_refused() {
    let tags = [
        0x7fff_ffff,
        0x7fff_fffd,
        0x6fff_fefc,
        0x6fff_fefb,
        0x6123_4567,
    ];
    for tag in tags {
        let r = dynamic_names(&file(&[(tag, S)], "libother.so.1"));
        assert_eq!(r.err(), Some(ElfRefusal::Tag(tag)), "{tag:#x}");
    }
}

#[test]
fn a_broken_file_is_refused() {
    let whole = file(&[(1, S)], "libleaf.so.2");
    assert!(dynamic_names(&whole).is_ok());
    for n in 0..whole.len() {
        assert!(dynamic_names(&whole[..n]).is_err(), "cut to {n} bytes");
    }
    let r = dynamic_names(&file(&[(1, 1 << 40)], "x"));
    assert_eq!(r.err(), Some(ElfRefusal::Name), "a name behind the table");
    let r = dynamic_names(&file(&[(5, 1 << 40)], "x"));
    assert_eq!(r.err(), Some(ElfRefusal::NoNameTable), "a table nowhere");
}

#[test]
fn only_a_shared_object_for_this_processor_can_be_loaded() {
    let good = header(3, 62);
    assert!(loadable_here(&good));
    assert!(!loadable_here(&header(3, 224)), "a GPU's code object");
    assert!(!loadable_here(&header(2, 62)), "a program");
    assert!(!loadable_here(&good[..19]), "a cut header");
    assert!(!loadable_here(b"x\x9c a packed table"));
    for (at, other) in [(4, 1), (5, 2), (0, 0)] {
        let mut b = good.clone();
        b[at] = other;
        assert!(!loadable_here(&b), "byte {at} is {other}");
    }
}

fn names(own: &str, needed: &[&str]) -> DynamicNames {
    DynamicNames {
        soname: Some(text(own)),
        needed: needed.iter().map(|n| text(n)).collect(),
    }
}

#[test]
fn each_file_goes_behind_what_it_needs() {
    let libc = [text("libc.so.6")];
    let libs = [
        names("top", &["mid", "leaf", "libc.so.6"]),
        names("mid", &["leaf"]),
        names("leaf", &["libc.so.6"]),
        names("alone", &[]),
    ];
    assert_eq!(load_order(&libs, &libc), Ok(vec![2, 1, 0, 3]));
    assert_eq!(load_order(&libs, &[]), Err(ElfRefusal::Unmet(0, 2)));
    assert_eq!(load_order(&[], &[]), Ok(vec![]));
}

#[test]
fn files_without_an_order_are_refused() {
    let circle = [names("a", &["b"]), names("b", &["a"])];
    assert_eq!(load_order(&circle, &[]), Err(ElfRefusal::Circle));
    let twice = [names("a", &[]), names("b", &[]), names("a", &[])];
    assert_eq!(load_order(&twice, &[]), Err(ElfRefusal::SameName(0, 2)));
    let mut unnamed = names("a", &[]);
    unnamed.soname = None;
    let r = load_order(&[names("b", &[]), unnamed], &[]);
    assert_eq!(r, Err(ElfRefusal::Unnamed(1)));
}
