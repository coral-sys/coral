use super::*;
use crate::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES as WITH;
use crate::binaries::ranks::width_5376::BUILT_FOR;
use crate::binaries::ALL;
use coral_plan_schema::contract_entry::EntryBytes;
use coral_plan_schema::kernel::NO_BUILD;
use crate::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::binary::BinaryUse;
use std::collections::BTreeSet;

const fn size(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

const SIZES: [BatchBucketWire; 2] = [size(32, 32), size(32, 512)];
/// The steps of DeepSeek-V4-Flash: a row for each request, or prompts beside them.
const STEPS_V4: [BatchBucketWire; 2] = [size(32, 32), size(32, 1_024)];
/// The steps of Gemma 3 27B, and its kernels.
const STEPS_5376: [BatchBucketWire; 6] = [
    size(32, 32),
    size(64, 64),
    size(64, 128),
    size(64, 256),
    size(64, 512),
    size(64, 1_024),
];
type OfGemma = ranks_5376::Rows<{ BUILT_FOR[0] }, { BUILT_FOR[1] }>;
/// The same with pictures.
type OfPictures = ranks_5376::Rows<{ WITH[0] }, { WITH[1] }>;

/// How many rows these lists have.
fn many(lists: &[&[OfferedRow]]) -> usize {
    lists.iter().map(|list| list.len()).sum()
}

/// Each row of each list gives an entry, no two by one name.
#[test]
fn every_row_gives_an_entry_and_every_entry_a_contract() {
    let of_latent: usize = ranks::RANKS_LATENT.iter().map(|list| list.len()).sum();
    for (faults, all, rows) in [
        (
            faults_ranks(&SIZES),
            catalog_ranks(&SIZES),
            ranks::RANKS_4096.len(),
        ),
        (
            faults_ranks_latent(&SIZES),
            catalog_ranks_latent(&SIZES),
            of_latent,
        ),
        (faults_ranks_v6e(), catalog_ranks_v6e(), v6e::ROWS.len()),
        (
            faults_ranks_5376::<{ BUILT_FOR[0] }, { BUILT_FOR[1] }>(&STEPS_5376),
            catalog_ranks_5376::<{ BUILT_FOR[0] }, { BUILT_FOR[1] }>(&STEPS_5376),
            many(&OfGemma::ALL),
        ),
        (
            faults_ranks_5376_fed::<{ BUILT_FOR[0] }, { BUILT_FOR[1] }>(&STEPS_5376),
            catalog_ranks_5376_fed::<{ BUILT_FOR[0] }, { BUILT_FOR[1] }>(&STEPS_5376),
            many(&OfGemma::FED),
        ),
        (
            faults_ranks_5376_words::<{ WITH[0] }, { WITH[1] }>(&STEPS_5376),
            catalog_ranks_5376_words::<{ WITH[0] }, { WITH[1] }>(&STEPS_5376),
            many(&OfPictures::OF_WORDS),
        ),
        (
            faults_ranks_5376_pictures::<{ WITH[0] }, { WITH[1] }>(&STEPS_5376[4..]),
            catalog_ranks_5376_pictures::<{ WITH[0] }, { WITH[1] }>(&STEPS_5376[4..]),
            many(&OfPictures::OF_PICTURES),
        ),
        (
            faults_ranks_v4(&STEPS_V4),
            catalog_ranks_v4(&STEPS_V4),
            v4::ROWS.len(),
        ),
    ] {
        assert_eq!(faults, Vec::<String>::new());
        let ids: BTreeSet<_> = all.entries.iter().map(|e| format!("{:?}", e.id)).collect();
        assert_eq!((all.entries.len(), ids.len()), (rows, rows));
        assert_eq!(all.unmade(), vec![]);
    }
}

/// The kernels of the forms for v6e chips are those chips' alone, and all others v5e chips'.
#[test]
fn an_entry_names_its_chips() {
    for (all, chips) in [
        (catalog_ranks(&SIZES), TARGET),
        (catalog_ranks_v6e(), TARGET_V6E),
    ] {
        assert!(!all.entries.is_empty());
        assert!(all.entries.iter().all(|e| e.covers.target == chips));
    }
}

/// Each form for v6e has each head twice, with and without a draw, and a planner is given one kind:
/// the entries that are left then compute no operators twice, and those of all others stay.
#[test]
fn a_catalog_with_one_choice_of_the_token_has_each_head_once() {
    // One of a step whose requests have a row each, and one for each longer step.
    let all = catalog_ranks_v6e().entries;
    for other in [HeadChoice::Sampled, HeadChoice::Greedy] {
        let left: Vec<_> = all
            .iter()
            .filter(|e| head_choice_v6e(e) != Some(other))
            .collect();
        assert_eq!(all.len() - left.len(), 4, "{other:?}");
        for (at, e) in left.iter().enumerate() {
            let same = left[..at].iter().find(|b| b.covers == e.covers);
            assert!(same.is_none(), "{other:?}: {} twice", e.id);
        }
    }
    let twice = |a: HeadChoice| all.iter().filter(move |e| head_choice_v6e(e) == Some(a));
    for (sampled, greedy) in twice(HeadChoice::Sampled).zip(twice(HeadChoice::Greedy)) {
        assert_eq!(sampled.covers, greedy.covers, "both compute the same");
    }
}

/// A step size without programs is told by name, not served by those of another.
#[test]
fn a_size_without_programs_is_refused() {
    let other = [BatchBucketWire {
        requests: 32,
        tokens: 64,
    }];
    let said = faults_ranks(&other);
    assert!(said.iter().any(|f| f.contains(NO_BUILD)), "{said:?}");
}

/// The list of the contracts is that of the kernels which a start asks, each once: one that stood
/// in one alone would be served unseen, or be judged and not served.
#[test]
fn the_contracts_are_the_kernels() {
    let listed: Vec<_> = crate::contracts::ALL
        .iter()
        .flat_map(|l| *l)
        .map(|c| c.0)
        .collect();
    let once: BTreeSet<_> = listed.iter().copied().collect();
    assert_eq!(once.len(), listed.len());
    let served: Vec<_> = crate::declared::KERNELS
        .iter()
        .map(|k| k.text.name)
        .collect();
    assert!(served.is_sorted(), "by name: {served:?}");
    assert_eq!(once, served.into_iter().collect());
}

/// Every program has its digest, and every digest its program.
#[test]
fn the_digests_are_those_of_the_programs() {
    let programs: BTreeSet<_> = ALL.iter().flat_map(|l| *l).map(|b| b.entry).collect();
    let lists = [
        LAUNCH_DIGESTS,
        crate::v6e::deepseek4_digests::LAUNCH_DIGESTS,
        crate::v6e::llama31_digests::LAUNCH_DIGESTS,
        crate::v6e::deepseek2_digests::LAUNCH_DIGESTS,
        crate::v6e::gemma3_digests::LAUNCH_DIGESTS,
        crate::v6e::pictures_digests::LAUNCH_DIGESTS,
    ];
    let digests: BTreeSet<_> = lists.into_iter().flatten().map(|d| d.0).collect();
    assert_eq!(programs, digests);
    assert_eq!(digests.len(), lists.iter().map(|l| l.len()).sum::<usize>());
    assert!(lists.iter().all(|l| l.is_sorted()));
}

/// **A result is written whole**, its rows past the live ones too: else a program, which gives back
/// whole arrays, breaks its contract at every step. A result's write view names as many bytes as
/// its buffer has, by constant bounds and one cell a point; the pool alone comes back in place.
#[test]
fn a_program_writes_every_byte_of_a_result() {
    let mut seen = 0;
    let of_v5e = ranks::RANKS_4096
        .iter()
        .chain(ranks::RANKS_LATENT.iter().copied().flatten())
        .map(|of| (of, &SIZES[..]));
    let of_v6e = v6e::ROWS.iter().map(|of| (of, crate::pools::v6e::STEPS));
    let of_v4 = v4::ROWS.iter().map(|of| (of, &STEPS_V4[..]));
    let of_gemma = [OfGemma::ALL, OfGemma::FED].into_iter().flatten().flatten();
    let of_gemma = of_gemma.chain(OfPictures::OF_WORDS.into_iter().flatten());
    let of_gemma = of_gemma.map(|of| (of, &STEPS_5376[..]));
    let of_pictures = OfPictures::OF_PICTURES.into_iter().flatten();
    let of_gemma = of_gemma.chain(of_pictures.map(|of| (of, &STEPS_5376[4..])));
    for (of, sizes) in of_v5e.chain(of_v6e).chain(of_gemma).chain(of_v4) {
        for size in sizes.iter().copied().filter(|s| of.at.holds(*s)) {
            let said = (of.read)(RowNumbers::Unasked(size)).expect("a row");
            for b in &said.variant.buffers {
                if !matches!(b.usage, BinaryUse::Write) {
                    continue;
                }
                let EntryBytes::Known(bytes) = b.bytes else {
                    panic!("{:?}: a result of no known size", said.builds)
                };
                let written: u64 = said
                    .contract
                    .events
                    .iter()
                    .flat_map(|e| &e.writes)
                    .filter(|v| v.write_units.iter().any(|c| c.buffer == b.buffer))
                    .map(|v| {
                        assert!(
                            v.guards.is_empty() && v.write_units.len() == 1,
                            "{:?} writes {} under a condition",
                            said.builds,
                            b.role
                        );
                        let points: i64 = v
                            .bounds
                            .iter()
                            .map(|n| {
                                assert!(
                                    n.terms.is_empty(),
                                    "{:?} writes live rows of {}",
                                    said.builds,
                                    b.role
                                );
                                n.constant
                            })
                            .product();
                        points as u64 * v.write_units[0].width
                    })
                    .sum();
                assert_eq!(written, bytes, "{:?}: {}", said.builds, b.role);
                seen += 1;
            }
        }
    }
    assert!(seen > 20, "{seen} results");
}
