//! A name is found where a look at every tensor finds it, for names of which one begins another;
//! and a file whose names do not rise, or that has one twice, is refused by its number.
use super::NameIndex;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// A toy format: an 8-byte length word, then each tensor's name after a byte for its length. No
/// tensor has an element.
struct Names;

impl CheckpointFormat for Names {
    fn prefix_len() -> usize {
        8
    }

    fn header_len(prefix: &[u8]) -> Option<u64> {
        Some(u64::from_le_bytes(prefix.try_into().ok()?).saturating_add(8))
    }

    fn open(header: &[u8], _file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let (mut rest, mut entries) = (&header[8..], Vec::new());
        while let [n, tail @ ..] = rest {
            let (name, after) = tail.split_at(usize::from(*n));
            entries.push(TensorEntry {
                name: name.to_vec(),
                dtype: vec![],
                elem_bytes: 1,
                shape: vec![0],
                lo: 0,
                hi: 0,
            });
            rest = after;
        }
        Ok(entries)
    }
}

/// A checked file that lists these names in this order.
fn file(names: &[&[u8]]) -> CheckpointFile<Names> {
    let listing: Vec<u8> = names
        .iter()
        .flat_map(|n| [&[n.len() as u8][..], n].concat())
        .collect();
    let header = [&(listing.len() as u64).to_le_bytes(), listing.as_slice()].concat();
    let digest = file_digest(&header);
    CheckpointFile::check(header, vec![], &digest).unwrap()
}

/// In rising byte order: the empty name, names that begin others, and a byte over 127.
const RISING: [&[u8]; 8] = [b"", b"a", b"a.1", b"a.10", b"a.2", b"ab", b"b", b"\xff"];

#[test]
fn a_name_is_found_where_a_look_at_every_tensor_finds_it() {
    let mut found = 0;
    for taken in 0..1u32 << RISING.len() {
        let names: Vec<&[u8]> = (0..RISING.len())
            .filter(|i| (taken >> i) & 1 == 1)
            .map(|i| RISING[i])
            .collect();
        let files = [file(&names)];
        let ix = NameIndex::build(&files).expect("the names rise");
        for name in RISING.iter().chain(&[b"a.".as_slice(), b"zz", b"\xff\xff"]) {
            let at = names.iter().position(|n| n == name);
            assert_eq!(ix.in_file(0, name), at, "{name:?} in {names:?}");
            found += usize::from(at.is_some());
        }
    }
    // Each of the 8 names is in half of the 256 files.
    assert_eq!(found, 8 * 128);
}

#[test]
fn a_file_whose_names_do_not_rise_is_refused_by_its_number() {
    let refused =
        |names: &[&[u8]]| NameIndex::build(&[file(&RISING), file(names), file(&[])]).err();
    assert_eq!(refused(&RISING), None);
    for i in 1..RISING.len() {
        let mut names = RISING;
        names.swap(i - 1, i);
        assert_eq!(refused(&names), Some(1), "{names:?}");
        names[i - 1] = RISING[i];
        names[i] = RISING[i];
        assert_eq!(refused(&names), Some(1), "a name twice: {names:?}");
    }
}
