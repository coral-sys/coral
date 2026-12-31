//! What a pass is refused for by its words and its stages alone, before a word is looked up
//! ([`check_tokens`]). Pages have 4 positions.
use super::super::names::StepName;
use super::{
    begins_at, check_order, check_tokens, ends_of, widest, AskedRun, AskedStage, AskedWord,
    BEHIND_A_PAGE,
};
use coral_runtime_execution::session::control::CallRefusal;
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::PassPositions;
use coral_spec::model::value::WordKindData;

const PAGE: u32 = 4;
const ROOT: StepName = StepName {
    session: 1,
    slot: 2,
    generation: 3,
};

fn input(token_index: u32) -> AskedWord {
    AskedWord::Input {
        root: ROOT,
        row: token_index,
    }
}

fn run(words: Vec<AskedWord>) -> AskedRun {
    AskedRun {
        buffer: 0,
        kind: WordKindData::I32,
        words,
    }
}

fn stage(requests: &[(u32, u32)]) -> AskedStage {
    AskedStage {
        requests: requests
            .iter()
            .map(|(old, count)| PassPositions {
                old: *old,
                count: *count,
            })
            .collect(),
        reach: 0,
    }
}

/// The table of first positions of a plan that has one.
fn first() -> AskedRun {
    run(vec![AskedWord::OwnFirst { row: 0 }])
}

/// `check_tokens` of a block whose tokens stand in run `at`.
fn check(at: usize, runs: &[AskedRun], stages: &[AskedStage]) -> Result<(), CallRefusal> {
    let byte = runs[..at].iter().map(|r| 4 * r.words.len()).sum();
    check_tokens(PAGE, byte, runs, stages)
}

/// The words for the tokens after the positions of a prompt from place `old` on, as the scheduler
/// writes them.
fn prompt(old: u32, n: u32) -> Vec<AskedWord> {
    let behind = |at: u32| {
        if at.is_multiple_of(4) {
            AskedWord::Number(BEHIND_A_PAGE)
        } else {
            input(at)
        }
    };
    (old + 1..=old + n).map(behind).collect()
}

/// **A request whose positions end at a page's end is accepted, and so is one that goes past two
/// page ends, and a pass with several requests.** Words that are plain numbers, as those of an
/// answer are, are accepted too.
#[test]
fn a_pass_with_the_fixed_word_at_each_pages_last_place_goes() {
    for (old, n) in [(0, 4), (2, 7), (4, 1), (3, 1)] {
        assert_eq!(
            check(0, &[run(prompt(old, n)), first()], &[stage(&[(old, n)])]),
            Ok(()),
            "{old}, {n}"
        );
    }
    let two = [prompt(5, 2), prompt(3, 2), vec![AskedWord::Number(0); 3]].concat();
    assert_eq!(
        check(1, &[first(), run(two)], &[stage(&[(5, 2), (3, 2)])]),
        Ok(())
    );
    // Positions 5 to 7: the last token and a proposed token that was accepted come as numbers, and
    // position 7 is the last of a page.
    let answer = vec![
        AskedWord::Number(76),
        AskedWord::Number(77),
        AskedWord::Number(BEHIND_A_PAGE),
    ];
    assert_eq!(
        check(
            0,
            &[run(vec![input(6), AskedWord::Number(77)]), first()],
            &[stage(&[(5, 2)])]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            0,
            &[run([vec![input(1)], answer].concat()), first()],
            &[stage(&[(0, 1), (5, 3)])]
        ),
        Ok(())
    );
}

/// **The next token at a page's last position is refused, even for a chat that shares nothing**: by
/// its name, as a number, and at the end of any page.
#[test]
fn the_next_token_behind_a_pages_last_row_is_refused() {
    for at in [3, 7] {
        for word in [
            input(at + 1),
            AskedWord::Number(5),
            AskedWord::Delivered(ROOT),
        ] {
            let mut words = prompt(0, 8);
            words[at as usize] = word;
            assert_eq!(
                check(0, &[run(words), first()], &[stage(&[(0, 8)])]),
                Err(CallRefusal::BadBinding),
                "row {at}"
            );
        }
    }
    // A round of one position, whose last token comes as a number: no name says which run holds the
    // tokens, but the table's start does.
    let one = |w: i64| {
        check(
            1,
            &[first(), run(vec![AskedWord::Number(w)])],
            &[stage(&[(3, 1)])],
        )
    };
    assert_eq!(
        (one(BEHIND_A_PAGE), one(7)),
        (Ok(()), Err(CallRefusal::BadBinding))
    );
    // The same where all of them are numbers, so that no name says which run it is.
    let answer = vec![AskedWord::Number(5); 4];
    assert_eq!(
        check(1, &[first(), run(answer)], &[stage(&[(0, 4)])]),
        Err(CallRefusal::BadBinding)
    );
}

/// **A token given by a name stands for the one after its own position, in one run alone**, and
/// each position has a word.
#[test]
fn a_token_of_another_place_or_in_another_run_is_refused() {
    let requests = [stage(&[(0, 3)])];
    assert_eq!(check(0, &[run(prompt(0, 3)), first()], &requests), Ok(()));
    assert_eq!(
        check(
            0,
            &[run(vec![input(1), input(3), input(3)]), first()],
            &requests
        ),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(
        check(
            0,
            &[run(prompt(0, 3)), first(), run(vec![input(1)])],
            &requests
        ),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(
        check(0, &[run(prompt(0, 2)), first()], &requests),
        Err(CallRefusal::OutOfRange)
    );
    // No run begins where the plan looks its tokens up.
    assert_eq!(
        check_tokens(PAGE, 4, &[run(prompt(0, 3)), first()], &requests),
        Err(CallRefusal::BadBinding)
    );
}

/// **The words are as wide as those of the table**: narrower or wider ones would put another word
/// in a position's place. Here the fixed word stands fourth in its run each time, and the kernel
/// would read 999 for the page's last position.
#[test]
fn tokens_of_another_width_are_refused() {
    let of = |kind, words: &[i64]| AskedRun {
        buffer: 0,
        kind,
        words: words.iter().map(|w| AskedWord::Number(*w)).collect(),
    };
    let requests = [stage(&[(0, 4)])];
    assert_eq!(
        check(
            0,
            &[of(WordKindData::I32, &[7, 8, 9, 0]), first()],
            &requests
        ),
        Ok(())
    );
    let behind = of(WordKindData::I32, &[101, 102, 999]);
    assert_eq!(
        check(
            0,
            &[of(WordKindData::U8, &[0; 4]), behind, first()],
            &requests
        ),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(
        check(
            0,
            &[of(WordKindData::I64, &[7, (999 << 32) | 42, 9, 0]), first()],
            &requests
        ),
        Err(CallRefusal::BadBinding)
    );
}

/// **A later stage begins after the last accepted token**, which may lie inside the first stage's
/// positions. One that begins before these, or that leaves a gap, is refused.
#[test]
fn the_later_stages_stand_in_order() {
    let asked = |later: &[(u32, u32)]| {
        let stages: Vec<_> = [(100, 4)]
            .iter()
            .chain(later)
            .map(|r| stage(&[*r]))
            .collect();
        check_order(&stages)
    };
    // All four accepted, then two of them, then one; a request without a proposed token has no
    // position there.
    for right in [
        &[(104, 1), (105, 1)][..],
        &[(102, 1), (103, 1)],
        &[(101, 1), (102, 1)],
        &[(104, 0), (104, 0)],
        &[(0, 0), (0, 0)],
        &[],
    ] {
        assert_eq!(asked(right), Ok(()), "{right:?}");
    }
    // The last one has no position there, and gives a length one past the positions that there are.
    for wrong in [
        &[(99, 1)][..],
        &[(105, 1)],
        &[(104, 1), (106, 1)],
        &[(105, 0)],
    ] {
        assert_eq!(asked(wrong), Err(CallRefusal::OutOfRange), "{wrong:?}");
    }
}

/// **A request that looks back over a window begins to read at the start of a page**, no further
/// back than the window from its longest length, not before the first position that it may read,
/// and not behind its row in the pass that drafts for it.
#[test]
fn a_window_begins_at_a_page_and_never_before_what_passes_made() {
    let begins =
        |first, stages: &[AskedStage], reach| begins_at(first, ends_of(stages, 0), reach, PAGE);
    // Two steps of the record, then three passes of one row each. The request goes on behind place
    // 21, though the first pass wrote 22 too.
    let stages = [
        stage(&[(21, 2)]),
        stage(&[(22, 1)]),
        stage(&[(23, 1)]),
        stage(&[(24, 1)]),
    ];
    assert_eq!(ends_of(&stages, 0), (22, 25));
    // 25 - 8 is 17, and the next page begins at 20.
    assert_eq!((begins(0, &stages, 8), begins(0, &stages, 9)), (20, 16));
    // A text shorter than the window is read from its beginning.
    assert_eq!((begins(0, &stages, 25), begins(0, &stages, 2_048)), (0, 0));
    // No pass made the positions before 13, and the page that begins at 12 has one of them.
    assert_eq!(
        (
            begins(12, &stages, 16),
            begins(13, &stages, 16),
            begins(16, &stages, 16)
        ),
        (12, 16, 16)
    );
    // No page begins between 21 and its row at 22: it is told the exact number.
    assert_eq!((begins(20, &stages, 16), begins(21, &stages, 16)), (20, 21));
    // The passes begin at one position, so the widest window counts, and none as soon as one pass
    // has none.
    let of = |reaches: &[u32]| {
        widest(
            &reaches
                .iter()
                .map(|r| AskedStage {
                    reach: *r,
                    ..stage(&[(21, 1)])
                })
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        [
            of(&[8, 32, 16]),
            of(&[2_048; 4]),
            of(&[8, 0, 16]),
            of(&[0]),
            of(&[])
        ],
        [32, 2_048, 0, 0, 0]
    );
    // Without a window it reads as far back as it may.
    for first in [0, 13, 21] {
        assert_eq!(begins(first, &stages, 0), first);
    }
    // A piece of a prompt that is longer than the window: all that the passes read lies in the
    // piece.
    let piece = [stage(&[(4, 40)]), stage(&[(44, 1)]), stage(&[(45, 1)])];
    assert_eq!((ends_of(&piece, 0), begins(0, &piece, 8)), ((44, 46), 40));
    // A request without a row in the later passes, and one that no stage has.
    let out = [stage(&[(21, 2)]), stage(&[(23, 0)]), stage(&[(23, 0)])];
    assert_eq!((ends_of(&out, 0), begins(0, &out, 8)), ((23, 23), 16));
    // The same of a whole prompt in one record, for which nobody drafts: it began with no position,
    // and its window lies at its end, not over all of it.
    let whole = [stage(&[(0, 48)]), stage(&[(48, 0)]), stage(&[(48, 0)])];
    assert_eq!((ends_of(&whole, 0), begins(0, &whole, 8)), ((48, 48), 40));
    assert_eq!((ends_of(&out, 1), ends_of(&[], 0)), ((0, 0), (0, 0)));
    // Every window over every length: at a page's start and inside the window, or the exact number.
    for (len, reach) in (1..60).flat_map(|n| (8..20).map(move |r| (n, r))) {
        let stages = [
            stage(&[(len - 1, 1)]),
            stage(&[(len, 1)]),
            stage(&[(len + 1, 1)]),
        ];
        for first in 0..len {
            let f = begins(first, &stages, reach);
            let none = (first..=len).all(|p| !p.is_multiple_of(PAGE));
            assert!(
                first <= f && f <= len && len + 2 - f <= reach,
                "{first} of {len}, window {reach}: {f}"
            );
            assert!(
                f.is_multiple_of(PAGE) || none && f == first,
                "{first} of {len}, window {reach}: {f}"
            );
        }
    }
}
