//! **The rows of units over all ranks**: a rank has a chip of its own, and one launch does an
//! operator for all of them. Whose a buffer is says its name: the number that it ends in is its
//! rank. One without a number is there once, with the first rank's: a table that the host alone
//! writes.
use super::*;

/// The rank whose buffer `role` is, if its name says one: a digit right behind a letter, as in
/// `out7`, or behind the [`SECOND`] of a unit's second store, as in `values_2_7`. Any other number
/// at the end is of what a table that is there once means: `slots_2`, `closed_4`, `closed_128`.
#[must_use]
pub fn rank_of(role: &str) -> Option<u64> {
    let mut name = role.chars();
    let digit = name.next_back()?.to_digit(10)?;
    let name = name.as_str();
    let second = name.strip_suffix('_').is_some_and(|n| n.ends_with(SECOND));
    let own = second || name.ends_with(|c: char| c.is_ascii_alphabetic());
    own.then_some(u64::from(digit))
}

/// What part of its operators a row covers: those of all ranks that its buffers name, or the whole
/// where they name none.
pub(super) fn part_of(said: &EntryVariant) -> PartPatternWire {
    let last = said.buffers.iter().filter_map(|b| b.rank).max();
    last.map_or(PartPatternWire::Whole, |last| PartPatternWire::AllRanks {
        count: last + 1,
    })
}

/// **The kernels of the rows in the lists `of`, each over all ranks, for steps of `sizes`**, one
/// plan a size, for as many devices as the rows have ranks. A row that gives no entry is left out
/// here, and [`faults`] names it.
#[must_use]
pub fn catalog(of: &[&[OfferedRow]], sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    let entries: Vec<_> = entries(of, sizes).into_iter().flatten().collect();
    let ranks = |p: &PartPatternWire| match p {
        PartPatternWire::AllRanks { count } => Some(*count),
        _ => None,
    };
    let parts = entries.iter().flat_map(|e| &e.covers.parts);
    let devices = parts.filter_map(ranks).max().unwrap_or(1);
    KernelCatalogWire {
        entries,
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices,
            buckets: sizes.to_vec(),
        }],
    }
}

/// Why a row of `of` gives no entry at `sizes`.
#[must_use]
pub fn faults(of: &[&[OfferedRow]], sizes: &[BatchBucketWire]) -> Vec<String> {
    super::faults(of, sizes)
}

#[cfg(test)]
mod tests {
    use super::rank_of;

    #[test]
    fn a_table_that_is_there_once_is_of_no_rank() {
        let of = [
            "coded0",
            "out7",
            "values_2_0",
            "values_2_2",
            "k2",
            "first_kv2",
        ]
        .map(rank_of);
        assert_eq!(of, [Some(0), Some(7), Some(0), Some(2), Some(2), Some(2)]);
        for name in [
            "slots_2",
            "table_2",
            "closed_4",
            "before_128",
            "slots",
            "lens",
        ] {
            assert_eq!(rank_of(name), None, "{name}");
        }
    }
}
