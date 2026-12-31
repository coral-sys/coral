//! Halves that leave what somebody left pass; each planted fact of a half's own making is refused.
use super::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;

const X: u64 = 0;
const Y: u64 = 1;
const TABLE: u64 = 2;
const SIZES: u64 = 3;

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The first words of the buffers `of` are `least` or more in sum.
fn says(of: &[u64], least: i64) -> AssertData {
    let word = |b: &u64| {
        let word = WordData {
            buffer: BufferIx(*b),
            index: number(0),
            kind: WordKindData::I32,
        };
        (1, word)
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: number(-least),
            words: of.iter().map(word).collect(),
        },
    }
}

fn view(b: &u64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(*b),
        offset: AffineData {
            linear: number(0),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    }
}

fn event(preds: &[u64], reads: &[u64], writes: &[u64]) -> EventData {
    EventData {
        launches: vec![],
        preds: preds.to_vec(),
        reads: reads.iter().map(view).collect(),
        writes: writes.iter().map(view).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

struct Halves {
    text: Vec<EventFacts>,
    first: Vec<EventData>,
    rest: Vec<EventData>,
}

impl Halves {
    fn pass(&self) -> bool {
        left_ok(&self.text, &self.first, &self.rest)
    }
}

/// The first launch makes a table from x and says what stands in it. Of the rest, the first launch
/// reads the table and writes y, and the second, which waits for it, sets the table back.
fn honest() -> Halves {
    let facts = |left: Vec<AssertData>| EventFacts {
        int_pre: vec![],
        int_post: left,
    };
    let mut first = event(&[], &[X], &[TABLE]);
    first.int_post = vec![says(&[TABLE], 1)];
    let mut last = event(&[0], &[TABLE], &[TABLE]);
    last.int_post = vec![says(&[TABLE], 1)];
    Halves {
        text: vec![facts(vec![says(&[TABLE], 1)]), facts(vec![]), facts(vec![])],
        first: vec![first],
        rest: vec![event(&[], &[TABLE], &[Y]), last],
    }
}

#[test]
fn a_fact_left_by_the_text_or_said_again_passes() {
    assert!(honest().pass());
    let mut by_text = honest();
    by_text.text[1].int_post.push(says(&[Y], 7));
    by_text.rest[0].int_post.push(says(&[Y], 7));
    assert!(by_text.pass());
}

#[test]
fn a_fact_of_a_halfs_own_making_is_refused() {
    let plant = |change: fn(&mut Halves)| {
        let mut halves = honest();
        change(&mut halves);
        halves.pass()
    };
    assert!(
        !plant(|h| h.rest[0].int_post.push(says(&[TABLE], 1))),
        "left by one that neither asks for it nor writes the table"
    );
    assert!(
        !plant(|h| h.rest[1].int_post.push(says(&[TABLE], 2))),
        "with another number"
    );
    assert!(
        !plant(|h| h.first[0].int_post.push(says(&[TABLE], 2))),
        "by the first launch"
    );
    assert!(
        !plant(|h| {
            h.rest[1].int_pre.push(says(&[TABLE], 2));
            h.rest[1].int_post.push(says(&[TABLE], 2));
        }),
        "asked, and its table written over"
    );
    assert!(
        !plant(|h| {
            h.rest[0].int_pre.push(says(&[TABLE], 1));
            h.rest[0].int_post.push(says(&[TABLE], 1));
        }),
        "asked, and a launch behind it writes the table over"
    );
    assert!(
        !plant(|h| {
            h.first[0].int_post.clear();
        }),
        "said again, and the first launch left nothing"
    );
}

#[test]
fn a_fact_is_said_again_behind_all_that_write_over_it_alone() {
    // The other launch of the rest writes the table too.
    for (waits, passes) in [(true, true), (false, false)] {
        let mut halves = honest();
        halves.rest[0].writes.push(view(&TABLE));
        if !waits {
            halves.rest[1].preds.clear();
        }
        assert_eq!(halves.pass(), passes, "it waits: {waits}");
    }
    let mut early = honest();
    early.rest.swap(0, 1);
    early.rest[1].writes.push(view(&TABLE));
    assert!(!early.pass(), "a launch behind it writes the table");
}

#[test]
fn a_first_launch_leaves_no_fact_about_a_buffer_that_it_does_not_know() {
    for (tied, passes) in [(false, false), (true, true)] {
        let mut halves = honest();
        let of_both = says(&[TABLE, SIZES], 5);
        halves.text[0].int_post.push(of_both.clone());
        halves.first[0].int_post.push(of_both);
        if tied {
            halves.first[0].int_pre.push(says(&[X, SIZES], 0));
        }
        assert_eq!(halves.pass(), passes, "asked beside x: {tied}");
    }
    // A question about that buffer alone ties it to nothing that the launch is given.
    let mut alone = honest();
    let of_both = says(&[TABLE, SIZES], 5);
    alone.text[0].int_post.push(of_both.clone());
    alone.first[0].int_post.push(of_both);
    alone.first[0].int_pre.push(says(&[SIZES], 0));
    assert!(!alone.pass());
}

#[test]
fn the_last_first_launch_hands_on_what_it_asked_about_buffers_of_others() {
    // A second first launch, which counts: it is not given the table, asks what the first left of
    // it, and leaves that again.
    let mut halves = honest();
    let mut counts = event(&[0], &[X], &[SIZES]);
    counts.int_pre = vec![says(&[TABLE], 1)];
    counts.int_post = vec![says(&[SIZES], 3), says(&[TABLE], 1)];
    halves.text.insert(
        1,
        EventFacts {
            int_pre: vec![],
            int_post: vec![says(&[SIZES], 3)],
        },
    );
    halves.first.push(counts);
    assert!(halves.pass());
    halves.first[1].preds.clear();
    assert!(
        !halves.pass(),
        "it does not wait for the one that writes the table"
    );
    halves.first[1].preds.push(0);
    halves.first[1].int_pre.clear();
    assert!(!halves.pass(), "it did not ask");
}

#[test]
fn halves_with_another_number_of_events_are_refused() {
    let mut halves = honest();
    halves.text.pop();
    assert!(!halves.pass());
    let mut none = honest();
    let first = none.first.remove(0);
    none.rest.insert(0, first);
    assert!(!none.pass(), "no first launch");
}
