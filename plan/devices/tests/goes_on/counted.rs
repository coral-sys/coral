//! **The same where a step may have more rows than the window**: the rows of an item that were
//! there before the step are counted by a word of the host, `had[t]`, and three facts say that the
//! word is that number, 0 where the window begins behind the step's first row.
use super::*;

/// The positions that an item sees: fewer than the rows of a step.
const SHORT: i64 = 5;
/// Where the words of the count lie.
const HAD: i64 = LOW + ROWS;

fn had(t: u64) -> WordData {
    word(WORDS, WordKindData::I32, HAD, vec![(1, d(t))])
}

/// The three facts of the word: no fewer than none, no fewer than there were, and no more.
fn counts() -> [AssertData; 3] {
    let own_row = |more: Vec<AffineData>, words| {
        let guards = [own(0, 1), more].concat();
        all(
            vec![live(LIVE), live(LIVE_REQS)],
            guards,
            sum(0, vec![], words),
        )
    };
    [
        all(
            vec![lin(ROWS, vec![])],
            vec![],
            sum(0, vec![], vec![(1, had(0))]),
        ),
        own_row(
            vec![],
            vec![
                (1, had(0)),
                (-1, len(1)),
                (1, end(1)),
                (-1, first(1)),
                (1, low(0)),
            ],
        ),
        own_row(
            vec![sum(-1, vec![], vec![(1, had(0))])],
            vec![
                (1, len(1)),
                (-1, end(1)),
                (1, first(1)),
                (-1, low(0)),
                (-1, had(0)),
            ],
        ),
    ]
}

/// The facts of a window of `SHORT` positions, `more` behind them.
fn short_windows(more: &[AssertData]) -> Vec<AssertData> {
    let mut f = windows();
    conclusion_of(&mut f[IN_WINDOW]).linear.constant = SHORT - 1;
    conclusion_of(&mut f[WINDOW_FULL]).linear.constant = 1 - SHORT;
    f.extend_from_slice(more);
    f
}

fn short_ports(k: &mut ContractData) {
    for q in k.inputs.iter_mut().filter(|q| q.view.rank == 6) {
        q.view.bounds[1] = lin(SHORT, vec![]);
    }
}

/// The attention, which asks for these facts of the count.
fn reads_short(more: &[AssertData]) -> ContractData {
    let mut k = attention_of(1);
    short_ports(&mut k);
    k.events[0].int_pre = short_windows(more);
    k
}

/// The unit, whose ports have this count.
fn one_short(count: impl Fn() -> AffineData, more: &[AssertData]) -> ContractData {
    let mut one = unit_of(1);
    short_ports(&mut one);
    for q in one.inputs.iter_mut().filter(|q| q.view.rank == 6) {
        q.members = count();
    }
    one.events[0].int_pre = [places(), short_windows(more)].concat();
    one
}

fn by_the_word() -> AffineData {
    sum(0, vec![], vec![(1, had(0))])
}

#[test]
fn a_step_of_more_rows_than_the_window_goes_on() {
    const { assert!(SHORT < ROWS) };
    let (k, one) = (reads_short(&counts()), one_short(by_the_word, &counts()));
    assert_eq!(says(&store_of(1), &k, &one), Ok(()));
}

/// Without the word the count is a sum, and in such a step the sum may be below none.
#[test]
fn such_a_step_without_the_word_is_refused() {
    let k = reads_short(&[]);
    let one = one_short(|| seen_before(of(0, 0), 0).members, &[]);
    assert_eq!(
        says(&store_of(1), &k, &one),
        Err((1, reads_written())),
        "the sum"
    );
}

#[test]
fn a_count_that_is_not_bounded_from_both_sides_is_refused() {
    for at in 0..3 {
        let mut f = counts().to_vec();
        f.remove(at);
        let (k, one) = (reads_short(&f), one_short(by_the_word, &f));
        let said = says(&store_of(1), &k, &one);
        assert_eq!(said, Err((1, reads_written())), "fact {at}");
    }
}

/// The facts of a count through another window say nothing of this one.
#[test]
fn a_count_of_another_window_is_refused() {
    let mut f = counts();
    for f in &mut f {
        moved(
            f,
            |w| w.index.constant == LOW,
            |w| w.index.constant += FURTHER,
        );
    }
    let (k, one) = (reads_short(&f), one_short(by_the_word, &f));
    assert_eq!(says(&store_of(1), &k, &one), Err((1, reads_written())));
}

/// A unit that counts by the sum, though the facts have a word, is another than the joined one.
#[test]
fn the_sum_in_place_of_the_word_is_another_unit() {
    let sum_of = || seen_before(of(0, 0), 0).members;
    let one = one_short(sum_of, &counts());
    let said = says(&store_of(1), &reads_short(&counts()), &one);
    assert_eq!(said, Err((2, other_ports())));
}
