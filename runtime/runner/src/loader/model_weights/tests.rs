//! Each weight source finds its tensor in the pinned files; another file, a missing tensor, a codec
//! nobody links, another width and an element that is no number are each refused at their source,
//! for their own reason.
use coral_plan_ir::each_part::{Sequential, Threaded};
use super::{check_weights, WeightSourceFault, CheckpointWeightsRefusal};
use crate::loader::toy_files::{file, file_as, model, stored, Codecs, Letters};
use crate::loader::WeightTensorRefusal;
use crate::loader::places::SourceTensorPlaces;
use coral_plan_ir::model::{CheckpointTensorData, ModelData};
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// What the model's sources find in two files. One behind the other or on threads, two at once or
/// more than there are sources: the same places, and of several sources that are refused the
/// refusal of the first.
fn check(
    given: &[(&str, u64, &str)],
) -> Result<Vec<Vec<(usize, usize)>>, CheckpointWeightsRefusal> {
    let ((a, pin_a), (b, pin_b)) = (
        file(&[(b'q', &[1, 2]), (b'k', &[3, 4])]),
        file(&[(b'v', &[5, 0xff, 6])]),
    );
    let (files, pins) = ([a, b], [pin_a, pin_b]);
    // The threads live as long as they like, so what they read does too.
    let m: &'static ModelData = Box::leak(Box::new(model(given)));
    let said =
        check_weights::<Letters, Codecs, _>(m, &files, &pins, &Sequential).map(|at| listed(&at));
    for most in [2, 64] {
        let hands = Threaded { most };
        let on_threads =
            check_weights::<Letters, Codecs, _>(m, &files, &pins, &hands).map(|at| listed(&at));
        assert_eq!(on_threads, said, "{most} threads at once");
    }
    said
}

/// The places, a list a source.
fn listed(at: &SourceTensorPlaces) -> Vec<Vec<(usize, usize)>> {
    (0..at.count()).map(|i| at.list(i).to_vec()).collect()
}

#[test]
fn every_source_finds_its_own_tensor() {
    assert_eq!(
        check(&[("q", 2, "toy/byte"), ("k", 2, "toy/byte")]),
        Ok(vec![vec![(0, 1)], vec![(0, 0)]])
    );
    assert_eq!(check(&[]), Ok(vec![]));
}

/// The third and the first source name nothing that is there: the first is told, whichever thread
/// was quicker.
#[test]
fn of_two_refused_sources_the_first_is_told() {
    let refused = |given: &[(&str, u64, &str)]| match check(given) {
        Err(CheckpointWeightsRefusal::Source(i, ..)) => i,
        other => panic!("{other:?}"),
    };
    let (good, none) = (("q", 2, "toy/byte"), ("z", 2, "toy/byte"));
    assert_eq!(refused(&[none, good, none]), 0);
    assert_eq!(refused(&[good, good, none, none]), 2);
}

#[test]
fn another_file_or_another_number_of_files_is_refused() {
    let ((a, pin_a), (b, pin_b)) = (file(&[(b'q', &[1])]), file(&[(b'q', &[2])]));
    let m = model(&[]);
    let files = [a, b];
    let run = |pins: &[[u8; 32]]| {
        check_weights::<Letters, Codecs, _>(&m, &files, pins, &Sequential).map(|at| at.count())
    };
    assert_eq!(run(&[pin_a, pin_b]), Ok(0));
    assert_eq!(run(&[pin_b, pin_a]), Err(CheckpointWeightsRefusal::File(0)));
    assert_eq!(run(&[pin_a, pin_a]), Err(CheckpointWeightsRefusal::File(1)));
    assert_eq!(run(&[pin_a]), Err(CheckpointWeightsRefusal::FileCount));
}

/// The format of `Letters` that lists the tensors as they are stored.
struct Unsorted;

impl CheckpointFormat for Unsorted {
    fn prefix_len() -> usize {
        Letters::prefix_len()
    }

    fn header_len(prefix: &[u8]) -> Option<u64> {
        Letters::header_len(prefix)
    }

    fn open(header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        stored(header, file_len)
    }
}

/// `q` is stored before `k` in the second file. The file is refused, though each name stands once
/// and is no source's; a file that is not the pinned one is refused first.
#[test]
fn a_file_that_does_not_list_its_names_in_order_is_refused() {
    let (a, pin_a) = file_as::<Unsorted>(&[(b'v', &[5])]);
    let of = |tensors: &[(u8, &[u8])]| file_as::<Unsorted>(tensors);
    let ((right, pin_right), (wrong, pin_wrong)) = (
        of(&[(b'k', &[3]), (b'q', &[1])]),
        of(&[(b'q', &[1]), (b'k', &[3])]),
    );
    let m = model(&[("v", 1, "toy/byte")]);
    let mut files = [a, right];
    assert_eq!(
        check_weights::<Unsorted, Codecs, _>(&m, &files, &[pin_a, pin_right], &Sequential)
            .map(|at| listed(&at)),
        Ok(vec![vec![(0, 0)]])
    );
    files[1] = wrong;
    assert_eq!(
        check_weights::<Unsorted, Codecs, _>(&m, &files, &[pin_a, pin_wrong], &Sequential).err(),
        Some(CheckpointWeightsRefusal::Order(1))
    );
    assert_eq!(
        check_weights::<Unsorted, Codecs, _>(&m, &files, &[pin_a, pin_right], &Sequential).err(),
        Some(CheckpointWeightsRefusal::File(1))
    );
}

#[test]
fn a_bad_source_is_refused_for_its_own_reason() {
    let good = ("q", 2, "toy/byte");
    for (source, fault) in [
        (
            ("x", 2, "toy/byte"),
            WeightSourceFault::Tensor(WeightTensorRefusal::Missing),
        ),
        (
            ("k", 3, "toy/byte"),
            WeightSourceFault::Tensor(WeightTensorRefusal::Shape),
        ),
        (("k", 2, "toy/none"), WeightSourceFault::Codec),
        (("k", 2, "toy/wide"), WeightSourceFault::Width),
        (("v", 3, "toy/byte"), WeightSourceFault::NotFinite),
        (("k", 2, "toy/scaled"), WeightSourceFault::FinitenessUnknown),
    ] {
        assert_eq!(
            check(&[good, source]),
            Err(CheckpointWeightsRefusal::Source(1, 0, fault)),
            "{source:?}"
        );
    }
}

/// A source of several names finds each in its own file, in the source's order and not in the
/// files'.
#[test]
fn a_source_of_several_tensors_finds_them_in_its_own_order() {
    let ((a, pin_a), (b, pin_b)) = (
        file(&[(b'b', &[1, 2]), (b'd', &[3, 4])]),
        file(&[(b'a', &[5, 6]), (b'c', &[7, 8])]),
    );
    let (files, pins) = ([a, b], [pin_a, pin_b]);
    let places = |names| {
        check_weights::<Letters, Codecs, _>(
            &model(&[(names, 2, "toy/byte")]),
            &files,
            &pins,
            &Sequential,
        )
        .map(|at| listed(&at))
    };
    assert_eq!(
        places("a b c d"),
        Ok(vec![vec![(1, 0), (0, 0), (1, 1), (0, 1)]])
    );
    assert_eq!(places("b a"), Ok(vec![vec![(0, 0), (1, 0)]]));
    let bytes = |names| {
        let at = check_weights::<Letters, Codecs, _>(
            &model(&[(names, 2, "toy/byte")]),
            &files,
            &pins,
            &Sequential,
        )
        .unwrap();
        StoredWeight::of(&files, &pins, at.list(0))
            .expect("the places are in the files")
            .pinned()
            .bytes()
            .to_vec()
    };
    assert_eq!(bytes("a b c d"), [5, 6, 1, 2, 7, 8, 3, 4]);
    assert_eq!(
        bytes("b a"),
        [1, 2, 5, 6],
        "the other order is another weight"
    );
    // The second file has not the digest that is asked of it, and it holds the second tensor.
    assert!(StoredWeight::of(&files, &[pins[0], pins[0]], &[(0, 0), (1, 0)]).is_none());
    assert!(
        StoredWeight::of(&files, &pins, &[]).is_none()
            && StoredWeight::of(&files, &pins, &[(0, 0), (0, 2)]).is_none()
    );
}

/// **Each tensor of a source has its own number of elements.** Refused, at the first tensor that is
/// another: two tensors with each other's sizes and so the same total, the last one short, and one
/// too long. A tensor without elements may stand anywhere; the bytes after it stay in place.
#[test]
fn each_tensor_of_a_source_has_its_own_shape() {
    let (a, pin) = file(&[
        (b'a', &[1, 2, 3]),
        (b'b', &[4]),
        (b'e', &[]),
        (b'f', &[]),
        (b'g', &[5, 6]),
    ]);
    let (files, pins) = ([a], [pin]);
    let bytes = |tensors: &[(&str, u64)]| {
        let mut m = model(&[("a", 0, "toy/byte")]);
        m.weights[0].tensors = tensors
            .iter()
            .map(|(name, n)| CheckpointTensorData {
                name: name.to_string(),
                shape: vec![*n],
            })
            .collect();
        let at = check_weights::<Letters, Codecs, _>(&m, &files, &pins, &Sequential)?;
        Ok(StoredWeight::of(&files, &pins, at.list(0))
            .expect("the places are in the file")
            .pinned()
            .bytes()
            .to_vec())
    };
    assert_eq!(
        bytes(&[("a", 3), ("b", 1), ("g", 2)]),
        Ok(vec![1, 2, 3, 4, 5, 6])
    );
    assert_eq!(
        bytes(&[("b", 1), ("e", 0), ("a", 3), ("f", 0)]),
        Ok(vec![4, 1, 2, 3])
    );
    let shape = |p| {
        Err(CheckpointWeightsRefusal::Source(
            0,
            p,
            WeightSourceFault::Tensor(WeightTensorRefusal::Shape),
        ))
    };
    assert_eq!(bytes(&[("a", 1), ("b", 3), ("g", 2)]), shape(0));
    assert_eq!(bytes(&[("a", 3), ("b", 1), ("g", 1)]), shape(2));
    assert_eq!(bytes(&[("a", 3), ("b", 2), ("g", 2)]), shape(1));
}

/// Each tensor is read where its file has it, also when a weight has several.
#[test]
fn every_tensor_is_borrowed() {
    let (a, pin) = file(&[(b'a', &[1, 2]), (b'b', &[3, 4])]);
    let files = [a];
    let two = StoredWeight::of(&files, &[pin], &[(0, 1), (0, 0)]).expect("both are in the file");
    for (at, tensor) in [(0, 1), (2, 0)] {
        let part = two.pinned().bytes().part(at, 2).expect("two bytes");
        let lies = part.stretch().expect("one tensor lies in one place");
        assert_eq!(lies.as_ptr(), files[0].tensor(tensor).as_ptr());
    }
    assert!(two.pinned().bytes().stretch().is_none(), "two places");
}

/// Each fault of a tensor after the first is found, and named by the source and the tensor's place
/// in the list.
#[test]
fn a_bad_tensor_behind_the_first_is_refused_at_its_place() {
    let ((a, pin_a), (b, pin_b)) = (
        file(&[
            (b'a', &[1, 2]),
            (b'b', &[3, 4]),
            (b'l', &[1, 2, 3]),
            (b't', &[1, 2]),
        ]),
        file(&[(b'n', &[5, 0xff]), (b't', &[1, 2])]),
    );
    let (files, pins) = ([a, b], [pin_a, pin_b]);
    let refused = |names| {
        check_weights::<Letters, Codecs, _>(
            &model(&[("a", 2, "toy/byte"), (names, 2, "toy/byte")]),
            &files,
            &pins,
            &Sequential,
        )
        .err()
    };
    let at = |p, why| Some(CheckpointWeightsRefusal::Source(1, p, why));
    assert_eq!(refused("a b"), None);
    assert_eq!(
        refused("a x"),
        at(1, WeightSourceFault::Tensor(WeightTensorRefusal::Missing)),
        "a name that stands nowhere"
    );
    assert_eq!(
        refused("a b t"),
        at(
            2,
            WeightSourceFault::Tensor(WeightTensorRefusal::Twice {
                first: 0,
                second: 1
            })
        ),
        "a name in two files"
    );
    assert_eq!(
        refused("a l"),
        at(1, WeightSourceFault::Tensor(WeightTensorRefusal::Shape))
    );
    assert_eq!(refused("a b n"), at(2, WeightSourceFault::NotFinite));
    assert_eq!(
        refused("b a b"),
        at(2, WeightSourceFault::Repeated(0)),
        "both places of the tensor named twice"
    );
}

/// The slices read the very bytes the digest was taken over: a tensor is a part of the buffer the
/// file was checked in.
#[test]
fn a_tensor_is_a_part_of_the_hashed_buffer() {
    let header = [2u64.to_le_bytes().as_slice(), b"q\x04"].concat();
    let data = vec![1u8, 2, 3, 4];
    let (at, digest) = (
        data.as_ptr(),
        file_digest(&[header.as_slice(), data.as_slice()].concat()),
    );
    let file = CheckpointFile::<Letters>::check(header, data, &digest).unwrap();
    assert_eq!(file.tensor(0).as_ptr(), at);
}
