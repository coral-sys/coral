//! What a list says of the kernels that no choice takes. Which one runs at a size, and what is
//! refused, is tested beside the choice itself, in `plan/schema`.
use super::*;
use crate::catalog::served::Numbers;
use crate::contracts::paged::attention::split_kv;
use crate::places::{bucket, HALF_OUT};

const ANY: BatchBucketRange = BatchBucketRange::ANY;
const SIZES: &[BatchBucketWire] = &[bucket(1, 1), bucket(8, 8), bucket(8, 64)];

fn pair(n: &Numbers<'_, '_>, row: usize) -> Result<split_kv::Variant, &'static str> {
    super::super::split_row(n, row)
}

/// Three kernels of one operation, the last of which is right for a row a request alone. No row of
/// a contract stands behind the names but one.
const LIST: &KernelList = &KernelList {
    file: "a list",
    devices: 2,
    requests: 8,
    alone: &[],
    operations: &[Operation {
        part: HALF_OUT,
        kernels: &[
            alternative("narrow", ANY, served!(&[], None, |n| pair(n, 3))),
            alternative("wide", ANY, served!(&[], None, |n| pair(n, 3))),
            alternative(
                "few",
                BatchBucketRange::A_TOKEN_A_REQUEST,
                served!(&[], None, |n| pair(n, usize::MAX)),
            ),
        ],
    }],
    layouts: Vec::new,
    passes: &[],
};

const fn choice(preferences: &'static [(&'static str, BatchBucketRange)]) -> KernelChoice<'static> {
    KernelChoice {
        classes: SIZES,
        preferences,
    }
}

/// A kernel beside others is asked wherever its rule allows it, though no line takes it: an entry
/// that cannot be made there is named.
#[test]
fn an_entry_that_cannot_be_made_is_named_at_each_step_allowed() {
    const WIDE: Chosen = LIST.chosen(choice(&[("wide", ANY)]));
    let named = |k: &str| {
        WIDE.faults()
            .into_iter()
            .filter(|f| f.starts_with(&format!("a list, {k} at")))
            .count()
    };
    assert_eq!([named("few"), named("narrow")], [2, named("wide")]);
}
