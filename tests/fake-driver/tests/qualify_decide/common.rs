//! What several of the files use.
use super::*;

pub(super) fn sizes(x: &[(u64, i64)]) -> Sizes {
    x.iter().copied().collect()
}

/// Run by a plan of 1 row and one of 32 rows.
pub(super) fn contract() -> Contract {
    let digest = "ab12".repeat(16);
    Contract {
        digest,
        program: "add+norm".into(),
        operators: BTreeSet::from(["coral/add".into()]),
        states_value: true,
        plans: BTreeSet::from([3, 5]),
    }
}

pub(super) fn good() -> Answer {
    let caught = vec!["a byte planted: Unwritten".into()];
    Answer::Asked(Found {
        compared: 64,
        caught,
        ..Found::default()
    })
}

/// What the memory check says of a changed word that leads to the last page of a GPU's pool.
pub(super) fn last_page_word(gpu: usize) -> String {
    format!("{WORD_OF_LAST_PAGE}, GPU {gpu}, Pool(0): changed, and seen")
}

pub(super) fn run(plan: usize, rows: i64) -> Try {
    let answer = |c: Check| match (c, good()) {
        (Check::Neighbours, _) if rows == 1 => Answer::OneItem,
        (Check::Memory, Answer::Asked(mut f)) => {
            f.caught.push(last_page_word(0));
            Answer::Asked(f)
        }
        (_, good) => good,
    };
    Try {
        plan,
        sizes: sizes(&[(7, rows), (9, 4096)]),
        items: rows,
        part: false,
        ran: vec![Ran {
            event: 0,
            place: 0,
            rank: 0,
            digest: "ef".repeat(32),
            entry: "add".into(),
        }],
        gaps: vec![],
        reached: vec![],
        window: Some((2048, 2048)),
        longest_text: true,
        lengths: false,
        keeps_pages: true,
        around: vec![],
        answers: CHECKS.into_iter().map(|c| (c, answer(c))).collect(),
    }
}

/// A full step of each plan, and one that leaves a part of the larger one unused.
pub(super) fn tries() -> Vec<Try> {
    vec![
        run(3, 1),
        run(5, 32),
        Try {
            part: true,
            ..run(5, 24)
        },
    ]
}

/// A run of 32 rows whose unit goes by a schedule that another unit made and that may be another
/// one; with `way` it was laid by hand so.
pub(super) fn scheduled(way: Option<&str>) -> Try {
    let mut t = run(5, 32);
    t.reached.push(format!(
        "{MADE_FOR_LAUNCHES}splits: 1 to 7, by the entry facts 1 to 32: {MAY_BE_OTHERS}"
    ));
    t.reached.extend(way.map(|w| format!("{LAID}{w}")));
    t
}

/// The verdict after `change`.
pub(super) fn after(change: impl FnOnce(&mut Contract, &mut Vec<Try>)) -> Verdict {
    let (mut c, mut t) = (contract(), tries());
    change(&mut c, &mut t);
    verdict(&c, &t)
}

pub(super) fn found(t: &mut Try, check: Check) -> &mut Found {
    match t.answers.iter_mut().find(|a| a.0 == check) {
        Some((_, Answer::Asked(f))) => f,
        other => panic!("{other:?}"),
    }
}
