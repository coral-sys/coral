//! Each way to serve a variant at a wrong place, class or flag is refused, by its own words: a plan
//! would else match the entry of one kernel for another.
use super::*;
use crate::contracts::products::{matmul::matmul1, skinny::skinny1};
use crate::contracts::rows::norm::norm;
use crate::places::{bucket, HALF_OUT, WHOLE};
use coral_plan_schema::data::LaunchWire;

/// The step sizes of both places below, from the smallest to a large one.
const SIZES: &[BatchBucketWire] = &[bucket(1, 1), bucket(32, 64), bucket(32, 2048)];
const ONE_GPU: EntryPlace = EntryPlace {
    buckets: SIZES,
    part: WHOLE,
};
const TWO_GPU_HALF: EntryPlace = EntryPlace {
    buckets: SIZES,
    part: HALF_OUT,
};

/// Why `variant` gives no entry.
fn why(variant: &Served) -> Option<&'static str> {
    variant.entries().err()
}

/// The variant that the refused ones change in one thing.
const GOOD: Served = served!(&[ONE_GPU], None, |n| {
    let (live, rows) = n.live("ROWS")?;
    norm::variant(0, live, rows)
});

/// The answer of `GOOD`, changed for the classes from `from` steps on.
fn from_steps(
    n: &Numbers<'_, '_>,
    from: usize,
    change: fn(&mut Given),
) -> Result<Row<'static>, &'static str> {
    let mut given = (GOOD.variant)(n)?.read()?;
    if n.live("ROWS")?.1 >= from {
        change(&mut given);
    }
    Ok(Row::to_read(given.origin.clone(), || Ok(given)))
}

#[test]
fn a_flag_that_is_not_the_tables_is_refused() {
    const FLAG: &str = "a row served on the picks has a table that names them, and one served on every row has none";
    assert_eq!(why(&GOOD), None);
    assert_eq!(
        why(&Served {
            picked: Some(false),
            ..GOOD
        }),
        None
    );
    assert_eq!(
        why(&Served {
            picked: Some(true),
            ..GOOD
        }),
        Some(FLAG)
    );
    // The same row with its items named by a table: the other flag is the wrong one.
    let keyed = Served {
        variant: |n| from_steps(n, 0, |g| g.keyed.push(BufferIxWire(0))),
        ..GOOD
    };
    assert_eq!(
        why(&Served {
            picked: Some(true),
            ..keyed
        }),
        None
    );
    assert_eq!(
        why(&Served {
            picked: Some(false),
            ..keyed
        }),
        Some(FLAG)
    );
}

#[test]
fn a_class_after_the_first_is_asked_too() {
    assert!(ONE_GPU.buckets[0].tokens < 2048 && ONE_GPU.buckets.iter().any(|c| c.tokens == 2048));
    let none = Served {
        variant: |n| {
            if n.live("ROWS")?.1 >= 2048 {
                Err("no build of the list takes so many rows")
            } else {
                (GOOD.variant)(n)
            }
        },
        ..GOOD
    };
    assert_eq!(why(&none), Some("no build of the list takes so many rows"));
    const OTHER: &str = "the classes of one place give different entries";
    let list = Served {
        variant: |n| from_steps(n, 2048, |g| g.builds = vec!["ind_5727e995"]),
        ..GOOD
    };
    assert_eq!(why(&list), Some(OTHER));
    let covers = Served {
        variant: |n| from_steps(n, 2048, |g| g.ops[0].3 = Some(1)),
        ..GOOD
    };
    assert_eq!(why(&covers), Some(OTHER));
    assert_eq!(
        why(&Served {
            places: &[EntryPlace {
                buckets: &[],
                part: PartPatternWire::Whole
            }],
            ..GOOD
        }),
        Some("a place without a class")
    );
    assert_eq!(
        why(&Served {
            places: &[],
            ..GOOD
        }),
        Some("a row that is served at no place")
    );
}

#[test]
fn a_contract_over_two_ranks_is_served_whole_alone() {
    let joint = |n: &Numbers<'_, '_>| {
        from_steps(n, 0, |g| {
            let second = LaunchWire {
                rank: 1,
                ..g.contract.events[0].launches[0].clone()
            };
            g.contract.events[0].launches.push(second);
        })
    };
    assert_eq!(
        why(&Served {
            variant: joint,
            ..GOOD
        }),
        None
    );
    let half = Served {
        variant: joint,
        places: &[TWO_GPU_HALF],
        ..GOOD
    };
    assert_eq!(
        why(&half),
        Some("a contract over several ranks gives the whole value, not one rank's part")
    );
}

#[test]
fn a_count_that_no_class_has_is_refused() {
    let typo = served!(&[ONE_GPU], None, |n| {
        let (live, rows) = n.live("ROW")?;
        norm::variant(0, live, rows)
    });
    assert_eq!(
        why(&typo),
        Some("a class of rows gives the sizes ROWS, REQS and PICKS, and no other")
    );
}

#[test]
fn a_parameter_that_no_plan_has_is_refused() {
    let typo = |n: &Numbers<'_, '_>| {
        n.param("prev")
            .and_then(|_| n.param("previous"))
            .and_then(|_| (GOOD.variant)(n))
    };
    assert_eq!(
        why(&Served {
            variant: typo,
            ..GOOD
        }),
        Some("a contract names a parameter that is no role of a plan")
    );
    let known = |n: &Numbers<'_, '_>| n.param("prev").and_then(|_| (GOOD.variant)(n));
    assert_eq!(
        why(&Served {
            variant: known,
            ..GOOD
        }),
        None
    );
}

#[test]
fn a_row_that_gives_no_entry_is_named() {
    let bad = Served {
        picked: Some(true),
        ..GOOD
    };
    let all = [GOOD, bad];
    assert_eq!(entries(&all).len(), 1);
    assert_eq!(
        faults("a list", &all),
        ["a list, row 1: a row served on the picks has a table that names them, and one served on every row has none"]
    );
}

/// Two contracts at the same numbers and sizes, as the two of a family that share an entry may be,
/// are two texts for the plans: their names tell them apart.
#[test]
fn two_contracts_at_the_same_numbers_are_two_texts() {
    const PAIR: [Served; 2] = [
        served!(&[ONE_GPU], Some(false), |n| {
            let (live, rows) = n.live("ROWS")?;
            skinny1::variant(0, live, rows, n.param("rows")?)
        }),
        served!(&[ONE_GPU], Some(false), |n| {
            let (live, rows) = n.live("ROWS")?;
            matmul1::variant(0, live, rows, n.param("rows")?)
        }),
    ];
    let of = |s: &Served| (s.variant)(&Numbers::Unasked(bucket(2, 2))).expect("a row");
    let [small, library] = PAIR.each_ref().map(of);
    let numbers = |o: &EntryOrigin| (o.variant, o.params.clone(), o.args.clone());
    assert_eq!(numbers(&small.origin), numbers(&library.origin));
    assert_ne!(small.origin, library.origin);
    let builds = |r: Row<'_>| r.read().expect("a text").builds;
    assert_ne!(builds(small), builds(library));
}
