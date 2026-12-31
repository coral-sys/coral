//! Which kernel of a [`crate::family::KernelFamily`] runs at a step size, and what is refused. What
//! the module's documentation shows as it compiles is not asked again here.
use crate::binary::{Binary, BinaryCall};
use crate::borders::moved;
use crate::family::{
    BuildTokens, KernelChoice, KernelFamily, KernelApplicability, BatchBucketRange, BatchBucketSet,
    Runs,
};
use crate::kernel::{PartPatternWire, BatchBucketWire};

const fn size(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

const SIZES: [BatchBucketWire; 5] = [
    size(1, 1),
    size(8, 8),
    size(32, 32),
    size(32, 512),
    size(1, 512),
];
/// One for a long prompt alone, one for a token of each of a few requests, and one for all else.
const THREE: &KernelFamily<3> = &KernelFamily::of(
    &SIZES,
    PartPatternWire::Copy { count: 2 },
    [
        KernelApplicability {
            preferred: BatchBucketRange::ANY
                .with_requests(1, 1)
                .with_tokens(384, 512),
            ..KernelApplicability::always("alone", BatchBucketRange::ANY)
        },
        KernelApplicability {
            preferred: BatchBucketRange::ANY.with_tokens(1, 12),
            ..KernelApplicability::always("words", BatchBucketRange::A_TOKEN_A_REQUEST)
        },
        KernelApplicability::always("any", BatchBucketRange::ANY),
    ],
);

/// What a family that should have been refused says.
fn not_refused<const K: usize>(f: KernelFamily<K>) {
    panic!("it was made, of {:?}", f.kernels.map(|k| k.name));
}

/// Each step size goes to the first kernel that is right and taken there, and the places keep the
/// order of the sizes and the part.
#[test]
fn the_first_kernel_that_is_right_and_taken_runs() {
    let rows = |name| THREE.coverage_of(name).buckets.to_vec();
    assert_eq!(rows("alone"), [size(1, 512)]);
    assert_eq!(rows("words"), [size(1, 1), size(8, 8)]);
    assert_eq!(rows("any"), [size(32, 32), size(32, 512)]);
    assert_eq!(
        THREE.coverage_of("any").part,
        PartPatternWire::Copy { count: 2 }
    );
    assert_eq!(
        (THREE.coverage().buckets, THREE.coverage().part),
        (&SIZES[..], THREE.coverage_of("any").part)
    );
}

/// A step size at which a kernel is taken and not right goes to the next one: speed never makes a
/// kernel right.
#[test]
fn a_kernel_that_is_not_right_is_not_taken() {
    const TWO: &KernelFamily<2> = &KernelFamily::of(
        &[size(8, 8), size(1, 9)],
        PartPatternWire::Whole,
        [THREE.kernels[1], THREE.kernels[2]],
    );
    assert!(
        TWO.kernels[0].preferred.holds(size(1, 9)) && !TWO.kernels[0].supported.holds(size(1, 9))
    );
    assert_eq!(
        [
            TWO.coverage_of("words").buckets,
            TWO.coverage_of("any").buckets
        ],
        [&[size(8, 8)], &[size(1, 9)]]
    );
}

/// Both ends of a range are in it, and what lies one beside them is not.
#[test]
fn a_rule_has_both_of_its_ends() {
    let rule = BatchBucketRange::ANY.with_requests(2, 4).with_tokens(3, 9);
    let holds = |requests, rows| rule.holds(size(requests, rows));
    assert_eq!([holds(2, 3), holds(4, 9)], [true; 2]);
    assert_eq!(
        [holds(1, 3), holds(5, 9), holds(2, 2), holds(4, 10)],
        [false; 4]
    );
}

#[test]
#[should_panic(expected = "the family has no kernel of this name")]
fn a_name_that_is_not_there_is_refused() {
    panic!("it is at {:?}", THREE.coverage_of("word").buckets);
}

#[test]
#[should_panic(expected = "no kernel of the family runs at a step size of its plans")]
fn a_size_without_a_kernel_is_refused() {
    not_refused(KernelFamily::of(
        &SIZES,
        PartPatternWire::Whole,
        [KernelApplicability::always(
            "words",
            BatchBucketRange::A_TOKEN_A_REQUEST,
        )],
    ));
}

#[test]
#[should_panic(expected = "a kernel of the family runs at no step size of its plans")]
fn a_kernel_without_a_size_is_refused() {
    let late = KernelApplicability::always("late", BatchBucketRange::ANY);
    not_refused(KernelFamily::of(
        &SIZES,
        PartPatternWire::Whole,
        [
            KernelApplicability::always("any", BatchBucketRange::ANY),
            late,
        ],
    ));
}

/// Two kernels of one name: the second would never be found by it.
#[test]
#[should_panic(expected = "two kernels of the family have one name")]
fn two_kernels_of_one_name_are_refused() {
    let words = KernelApplicability::always("any", BatchBucketRange::A_TOKEN_A_REQUEST);
    not_refused(KernelFamily::of(
        &SIZES,
        PartPatternWire::Whole,
        [
            words,
            KernelApplicability::always("any", BatchBucketRange::ANY),
        ],
    ));
}

#[test]
#[should_panic(expected = "a family has at most 40 step sizes")]
fn a_33rd_size_is_refused() {
    let any = KernelApplicability::always("any", BatchBucketRange::ANY);
    assert_eq!(
        KernelFamily::of(&[size(1, 1); 40], PartPatternWire::Whole, [any]).at(size(1, 1)),
        Some("any")
    );
    not_refused(KernelFamily::of(
        &[size(1, 1); 41],
        PartPatternWire::Whole,
        [any],
    ));
}

/// Builds for 1 row and for 3 to 4: not for 2, for 5 or for none, over the rows or over the picks
/// as the rule says.
#[test]
fn a_kernel_is_right_where_a_build_of_its_list_is() {
    const fn build(
        consts: &'static [(&'static str, usize)],
        picks: &'static [&'static str],
    ) -> Binary {
        let call = BinaryCall::Code;
        Binary {
            entry: "made",
            call,
            block: [1, 1, 1],
            consts,
            tune: &[],
            texts: &[],
            picks,
            masks: &[],
            params: &[],
            structs: &[],
        }
    }
    const ONE: Binary = build(&[("N", 1)], &["N"]);
    const MORE: Binary = build(&[("LO", 2), ("HI", 4)], &["LO", "HI"]);
    let (rows, picks) = (
        BuildTokens::OfTokens(&[&ONE, &MORE]),
        BuildTokens::OfPicks(&[&ONE, &MORE]),
    );
    let right = |builds, (requests, rows)| {
        KernelApplicability::built("made", builds).is_supported(size(requests, rows))
    };
    assert_eq!(
        [0, 1, 2, 3, 4, 5].map(|n| right(rows, (1, n))),
        [false, true, false, true, true, false]
    );
    assert_eq!(
        [0, 1, 2, 3, 4, 5].map(|n| right(picks, (n, 1))),
        [false, true, false, true, true, false]
    );
    assert!(right(BuildTokens::Any, (7, 9)));
}

/// The sizes that a rule holds of and the others, each in their order: together they are all.
#[test]
fn the_sizes_are_parted_by_a_rule() {
    let [words, others] = BatchBucketSet::parted(&SIZES, BatchBucketRange::A_TOKEN_A_REQUEST);
    assert_eq!(words.sizes(), &SIZES[..3]);
    assert_eq!(others.sizes(), &SIZES[3..]);
}

/// **What a kernel crate's test of its borders refuses**, by name: a border moved by one on either
/// side, of the rows and of the requests; one of `preferred`; a family without numbers, one that
/// the file lacks, and a kernel of another name.
#[test]
fn a_moved_border_and_a_family_without_numbers_are_named() {
    const RULE: BatchBucketRange = BatchBucketRange::ANY.with_requests(2, 5).with_tokens(7, 9);
    const KERNELS: [KernelApplicability; 1] = [KernelApplicability {
        preferred: BatchBucketRange::ANY.with_tokens(8, 9),
        ..KernelApplicability::always("k", RULE)
    }];
    const TAKEN: BatchBucketRange = KERNELS[0].preferred;
    let of = |source: &str, name: &str, right: BatchBucketRange, taken: BatchBucketRange| {
        moved(source, &[("F", &KERNELS, &[(name, &[right], taken)])])
    };
    let source =
        "/// const OTHER: &KernelFamily<1> = no code\npub(super) const F: &KernelFamily<1> =\n";
    assert_eq!(of(source, "k", RULE, TAKEN), [""; 0]);
    for (requests, rows) in [
        ((1, 5), (7, 9)),
        ((3, 5), (7, 9)),
        ((2, 4), (7, 9)),
        ((2, 6), (7, 9)),
    ]
    .into_iter()
    .chain([
        ((2, 5), (6, 9)),
        ((2, 5), (8, 9)),
        ((2, 5), (7, 8)),
        ((2, 5), (7, 10)),
    ]) {
        let found = of(
            source,
            "k",
            BatchBucketRange {
                requests,
                tokens: rows,
                a_token_a_request: false,
            },
            TAKEN,
        );
        assert!(
            found.len() == 1 && found[0].starts_with("F, k: another answer at "),
            "{found:?}"
        );
    }
    for rows in [(7, 9), (9, 9), (8, 8)] {
        assert_eq!(
            of(
                source,
                "k",
                RULE,
                BatchBucketRange {
                    tokens: rows,
                    ..TAKEN
                }
            )
            .len(),
            1,
            "taken at {rows:?}"
        );
    }
    assert_eq!(
        of(source, "other", RULE, TAKEN),
        ["F: its kernels have other names"]
    );
    assert_eq!(of("", "k", RULE, TAKEN), ["F: not in the file"]);
    for more in [
        "const G: &KernelFamily<2> = x",
        "pub const G: KernelFamily<2> =",
    ] {
        assert_eq!(
            of(&format!("{source}{more}\n"), "k", RULE, TAKEN),
            ["G: no numbers"],
            "{more}"
        );
    }
}

/// At the sizes of a server that has no use for a kernel, its place is empty and the others' are as
/// the rules say.
#[test]
fn a_kernel_without_a_step_has_an_empty_place() {
    const WORDS: BatchBucketRange = BatchBucketRange::A_TOKEN_A_REQUEST;
    const KERNELS: [KernelApplicability; 2] = [
        KernelApplicability::always("words", WORDS),
        KernelApplicability::always("any", BatchBucketRange::ANY),
    ];
    const FEW: &KernelFamily<2> =
        &KernelFamily::among(&[size(1, 1), size(8, 8)], PartPatternWire::Whole, KERNELS);
    assert_eq!(FEW.coverage_of("words").buckets, [size(1, 1), size(8, 8)]);
    assert!(FEW.coverage_of("any").buckets.is_empty());
}

/// Planted: a size for which no kernel is right has none in [`KernelFamily::among`] either.
#[test]
#[should_panic(expected = "no kernel of the family runs at a step size of its plans")]
fn a_size_without_a_kernel_is_refused_there_too() {
    let words = KernelApplicability::always("words", BatchBucketRange::A_TOKEN_A_REQUEST);
    let _family = KernelFamily::among(&[size(1, 2)], PartPatternWire::Whole, [words]);
}

// A choice, `KernelChoice`.

const EVERY: BatchBucketRange = BatchBucketRange::ANY;
const OPEN: &[BatchBucketWire] = &[size(1, 1), size(8, 8), size(8, 64)];

/// Three kernels of one operation, the last of which is right for a row a request alone.
const ALTERNATIVES: &[KernelApplicability] = &[
    KernelApplicability::always("narrow", EVERY),
    KernelApplicability::always("wide", EVERY),
    KernelApplicability::always("few", BatchBucketRange::A_TOKEN_A_REQUEST),
];

const fn checked(
    classes: &'static [BatchBucketWire],
    preferences: &'static [(&'static str, BatchBucketRange)],
) -> KernelChoice<'static> {
    KernelChoice {
        classes,
        preferences,
    }
    .check(8)
    .operation(ALTERNATIVES, classes)
    .end()
}

/// **The first line whose kernel is right at the size and has it among its own decides**, and one
/// kernel may have two lines. One that no line names runs where no line speaks.
#[test]
fn the_first_line_that_is_right_decides() {
    let at = |of: KernelChoice<'_>| {
        OPEN.iter()
            .map(|c| match of.runs(ALTERNATIVES, *c) {
                Runs::One(k, line) => (ALTERNATIVES[k].name, line),
                Runs::None | Runs::Several => ("none", None),
            })
            .collect::<Vec<_>>()
    };
    const ORDERED: KernelChoice<'static> =
        checked(OPEN, &[("few", EVERY.with_tokens(2, 64)), ("wide", EVERY)]);
    assert_eq!(
        at(ORDERED),
        [("wide", Some(1)), ("few", Some(0)), ("wide", Some(1))]
    );
    const REST: KernelChoice<'static> = checked(
        OPEN,
        &[
            ("wide", EVERY.with_tokens(1, 1)),
            ("few", EVERY.with_tokens(8, 8)),
        ],
    );
    assert_eq!(
        at(REST),
        [("wide", Some(0)), ("few", Some(1)), ("narrow", None)]
    );
    // Without a line nothing is chosen: neither by the place in the list nor by the name.
    assert_eq!(
        KernelChoice::of_sizes(OPEN).runs(ALTERNATIVES, OPEN[0]),
        Runs::Several
    );
    assert_eq!(
        KernelChoice::of_sizes(OPEN).runs(&ALTERNATIVES[2..], OPEN[2]),
        Runs::None
    );
}

/// An operation that stands at some sizes alone is asked at those: what is open at the others is no
/// fault.
#[test]
fn an_operation_is_asked_at_its_own_sizes() {
    let choice = KernelChoice {
        classes: OPEN,
        preferences: &[("wide", EVERY.with_tokens(1, 1))],
    };
    let checked = choice
        .check(8)
        .operation(&ALTERNATIVES[..2], &OPEN[..1])
        .end();
    assert_eq!(checked.classes, OPEN);
}

/// Planted.
#[test]
#[should_panic(expected = "a line names no kernel of the list")]
fn a_name_that_no_kernel_has() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[("wide", EVERY), ("wider", EVERY)];
    const AT: &[BatchBucketWire] = OPEN;
    assert!(!checked(AT, TAKEN).classes.is_empty());
}

/// Planted.
#[test]
#[should_panic(expected = "a line decides at no step size")]
fn a_line_that_decides_nowhere() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[("wide", EVERY), ("few", EVERY)];
    const AT: &[BatchBucketWire] = OPEN;
    assert!(!checked(AT, TAKEN).classes.is_empty());
}

/// Planted.
#[test]
#[should_panic(expected = "several kernels are right at a step size, and no line says which runs")]
fn two_kernels_at_one_size() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[("few", EVERY)];
    const AT: &[BatchBucketWire] = OPEN;
    assert!(!checked(AT, TAKEN).classes.is_empty());
}

/// Planted.
#[test]
#[should_panic(expected = "no kernel is taken at a step size where one is right")]
fn no_kernel_at_a_size() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[
        ("narrow", EVERY.with_tokens(1, 8)),
        ("wide", EVERY.with_tokens(1, 1)),
        ("few", EVERY.with_tokens(1, 1)),
    ];
    const AT: &[BatchBucketWire] = OPEN;
    assert!(!checked(AT, TAKEN).classes.is_empty());
}

/// Planted.
#[test]
#[should_panic(expected = "a step size has more requests than the list has room for")]
fn too_many_requests() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[("wide", EVERY)];
    const AT: &[BatchBucketWire] = &[size(9, 64)];
    assert!(!checked(AT, TAKEN).classes.is_empty());
}

/// Planted.
#[test]
#[should_panic(expected = "a choice has at most 32 lines")]
fn too_many_lines() {
    const TAKEN: &[(&str, BatchBucketRange)] = &[("wide", EVERY); 33];
    const AT: &[BatchBucketWire] = OPEN;
    assert!(!checked(AT, TAKEN).classes.is_empty());
}
