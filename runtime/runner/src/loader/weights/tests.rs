//! A weight's tensor is found in whichever file holds it; a missing name, a name held twice,
//! another number format and another shape of the same element count are each refused for their own
//! reason.
use super::{find_tensor, NameIndex, WeightTensorRefusal};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// A toy format: an 8-byte length word, then four bytes per tensor (name, number format, rows,
/// columns), one byte per element, tensors stored in order.
struct Grid;

impl CheckpointFormat for Grid {
    fn prefix_len() -> usize {
        8
    }

    fn header_len(prefix: &[u8]) -> Option<u64> {
        Some(u64::from_le_bytes(prefix.try_into().ok()?).saturating_add(8))
    }

    fn open(header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let mut lo = 0u64;
        let mut entries = Vec::new();
        for t in header[8..].chunks(4) {
            let &[name, format, rows, cols] = t else {
                return Err(FormatError::Header);
            };
            let hi = lo + u64::from(rows) * u64::from(cols);
            let shape = vec![u64::from(rows), u64::from(cols)];
            entries.push(TensorEntry {
                name: vec![name],
                dtype: vec![format],
                elem_bytes: 1,
                shape,
                lo,
                hi,
            });
            lo = hi;
        }
        if lo == file_len - header.len() as u64 {
            Ok(entries)
        } else {
            Err(FormatError::Layout)
        }
    }
}

/// A checked file of tensors `(name, format, rows, columns)`, each filled with its name.
fn file(tensors: &[[u8; 4]]) -> CheckpointFile<Grid> {
    let listing = tensors.concat();
    let header = [&(listing.len() as u64).to_le_bytes(), listing.as_slice()].concat();
    let data: Vec<u8> = tensors
        .iter()
        .flat_map(|&[name, _, r, c]| vec![name; usize::from(r) * usize::from(c)])
        .collect();
    let digest = file_digest(&[header.as_slice(), data.as_slice()].concat());
    CheckpointFile::check(header, data, &digest).unwrap()
}

/// The tensor of `name` in files whose names rise.
fn find(
    files: &[CheckpointFile<Grid>],
    name: &[u8],
    format: &[u8],
    shape: &[u64],
) -> Result<(usize, usize), WeightTensorRefusal> {
    find_tensor(
        &NameIndex::build(files).expect("the names rise"),
        name,
        format,
        shape,
    )
}

const BF16: u8 = b'b';
const F32: u8 = b'f';

#[test]
fn a_weight_is_found_in_the_file_that_holds_it() {
    let files = [
        file(&[[1, BF16, 2, 3], [2, F32, 4, 1]]),
        file(&[[3, BF16, 1, 5]]),
    ];
    assert_eq!(find(&files, &[1], &[BF16], &[2, 3]), Ok((0, 0)));
    assert_eq!(find(&files, &[2], &[F32], &[4, 1]), Ok((0, 1)));
    let (f, t) = find(&files, &[3], &[BF16], &[1, 5]).unwrap();
    assert_eq!((f, t), (1, 0));
    assert_eq!(files[f].tensor(t), [3; 5]);
}

#[test]
fn each_refusal_for_its_reason() {
    let files = [
        file(&[[1, BF16, 2, 3], [2, F32, 4, 1]]),
        file(&[[2, F32, 4, 1]]),
    ];
    assert_eq!(
        find(&files, &[9], &[BF16], &[2, 3]),
        Err(WeightTensorRefusal::Missing)
    );
    assert_eq!(
        find(&files, &[], &[BF16], &[1, 1]),
        Err(WeightTensorRefusal::Missing)
    );
    assert_eq!(
        find(&files, &[2], &[F32], &[4, 1]),
        Err(WeightTensorRefusal::Twice {
            first: 0,
            second: 1
        })
    );
    assert_eq!(
        find(&files, &[1], &[F32], &[2, 3]),
        Err(WeightTensorRefusal::Format)
    );
    assert_eq!(
        find(&files, &[1], &[BF16, BF16], &[2, 3]),
        Err(WeightTensorRefusal::Format)
    );
    // The same element count in another shape: transposed, flattened, one dimension more.
    assert_eq!(
        find(&files, &[1], &[BF16], &[3, 2]),
        Err(WeightTensorRefusal::Shape)
    );
    assert_eq!(
        find(&files, &[1], &[BF16], &[6]),
        Err(WeightTensorRefusal::Shape)
    );
    assert_eq!(
        find(&files, &[1], &[BF16], &[2, 3, 1]),
        Err(WeightTensorRefusal::Shape)
    );
    assert_eq!(
        find(&files, &[1], &[BF16], &[2, 2]),
        Err(WeightTensorRefusal::Shape)
    );
}

#[test]
fn a_file_listing_a_name_twice_is_refused_before_any_name_is_looked_up() {
    let files = [
        file(&[[1, BF16, 1, 1]]),
        file(&[[2, BF16, 1, 1], [2, BF16, 1, 1]]),
    ];
    assert_eq!(NameIndex::build(&files).err(), Some(1));
}

#[test]
fn no_files_hold_no_weight() {
    let files: [CheckpointFile<Grid>; 0] = [];
    assert_eq!(
        find(&files, &[1], &[BF16], &[1, 1]),
        Err(WeightTensorRefusal::Missing)
    );
}
