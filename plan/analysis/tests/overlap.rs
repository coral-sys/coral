//! **Where two accesses may meet** (`coral_plan_analysis::overlap`), on small cases written by
//! hand: each honest one passes, and each lie about it is refused. The served plans' own questions
//! are asked by `coral-test-plans`.
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::overlap::{check_meet_only, AccessRef, MeetingRef};
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;

/// Coordinate `d`.
fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

/// Parameter `p`.
fn param(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

fn lin(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

/// A term without a word.
fn plain(constant: i64, terms: &[(i64, VarData)]) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}

/// Entry `index` of the table in buffer `b`.
fn word(b: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

/// A term with words.
fn loads(linear: LinearData, words: &[(i64, WordData)]) -> AffineData {
    AffineData {
        linear,
        words: words.to_vec(),
    }
}

/// `value >= 0` over `bounds`.
fn all_hold(bounds: &[LinearData], value: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: vec![],
        conclusion: value,
    }
}

/// One access: box, guards, offset, width.
#[derive(Clone)]
struct Place {
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    at: AffineData,
    by: i64,
    width: u64,
}

impl Place {
    fn new(bounds: &[LinearData], at: AffineData, width: u64) -> Place {
        Place {
            bounds: bounds.to_vec(),
            guards: vec![],
            at,
            by: 0,
            width,
        }
    }

    fn within(mut self, guards: &[AffineData]) -> Place {
        self.guards = guards.to_vec();
        self
    }

    fn told(&self) -> AccessRef<'_> {
        AccessRef {
            bounds: &self.bounds,
            guards: &self.guards,
            at: &self.at,
            factor: 1,
            by: self.by,
            width: self.width,
        }
    }
}

/// Whether the two may meet only as `w` says, with parameter 0 from 1 to 8 and parameter 1 from 0
/// to 100.
fn asks(pre: &[AssertData], a: &Place, b: &Place, w: MeetingRef<'_>) -> bool {
    check_meet_only(
        &vec![(1, 8), (0, 100)],
        &pre.iter().collect(),
        a.told(),
        b.told(),
        w,
        &mut 0,
    )
}

/// Rows of 16 numbers of 4 bytes, `stride` bytes from one to the next, as many as parameter 0 says.
fn rows(stride: i64) -> Place {
    Place::new(
        &[lin(0, &[(1, param(0))]), lin(16, &[])],
        plain(0, &[(stride, dim(0)), (4, dim(1))]),
        4,
    )
}

#[test]
fn rows_that_fill_their_stride_are_apart_and_a_byte_less_is_refused() {
    assert!(asks(&[], &rows(64), &rows(64), MeetingRef::SamePoint));
    assert!(asks(&[], &rows(100), &rows(100), MeetingRef::SamePoint));
    assert!(!asks(&[], &rows(63), &rows(63), MeetingRef::SamePoint));
    // They do meet, each with itself.
    assert!(!asks(&[], &rows(64), &rows(64), MeetingRef::Never));
}

#[test]
fn columns_of_the_same_rows_are_apart_and_one_that_is_too_wide_is_refused() {
    let column = |from: i64, n: i64| {
        Place::new(
            &[lin(0, &[(1, param(0))]), lin(n, &[])],
            plain(from, &[(96, dim(0)), (4, dim(1))]),
            4,
        )
    };
    assert!(asks(&[], &column(0, 16), &column(64, 8), MeetingRef::Never));
    assert!(!asks(
        &[],
        &column(0, 17),
        &column(64, 8),
        MeetingRef::Never
    ));
    // The second runs into the next row's first.
    assert!(!asks(
        &[],
        &column(0, 16),
        &column(64, 9),
        MeetingRef::Never
    ));
}

#[test]
fn blocks_behind_each_other_are_judged_at_every_length() {
    // The first ends after as many rows as the parameter says; the second begins behind all that it
    // can say, or behind that many.
    let behind = |at: AffineData| Place::new(&[lin(4, &[])], at, 1);
    assert!(asks(
        &[],
        &rows(64),
        &behind(plain(512, &[(1, dim(0))])),
        MeetingRef::Never
    ));
    assert!(asks(
        &[],
        &rows(64),
        &behind(plain(0, &[(64, param(0)), (1, dim(0))])),
        MeetingRef::Never
    ));
    assert!(!asks(
        &[],
        &rows(64),
        &behind(plain(511, &[(1, dim(0))])),
        MeetingRef::Never
    ));
}

#[test]
fn the_distance_of_two_buffers_counts() {
    let mut other = rows(64);
    other.by = 512;
    assert!(asks(&[], &rows(64), &other, MeetingRef::Never));
    other.by = 448;
    assert!(!asks(&[], &rows(64), &other, MeetingRef::Never));
}

/// Item `i` stores 64 bytes at place `T[i]`, where that is 0 or more.
fn scatter() -> Place {
    let at = |c: i64| loads(lin(0, &[]), &[(c, word(7, lin(0, &[(1, dim(0))])))]);
    let mut offset = at(64);
    offset.linear = lin(0, &[(1, dim(1))]);
    Place::new(&[lin(0, &[(1, param(0))]), lin(64, &[])], offset, 1).within(&[at(1)])
}

/// The first `items` words of the list name different places, those that are not marked with -1.
fn no_place_twice(items: LinearData) -> AssertData {
    let entry = loads(lin(0, &[]), &[(1, word(7, lin(0, &[(1, dim(0))])))]);
    AssertData::Distinct {
        rank: 1,
        bounds: vec![items],
        guards: vec![entry.clone()],
        value: entry,
    }
}

#[test]
fn a_scatter_needs_a_list_that_names_no_place_twice() {
    let all = no_place_twice(lin(0, &[(1, param(0))]));
    let same = MeetingRef::SamePoint;
    assert!(asks(
        std::slice::from_ref(&all),
        &scatter(),
        &scatter(),
        same
    ));
    assert!(!asks(&[], &scatter(), &scatter(), same), "nobody says so");
    let but_the_last = no_place_twice(lin(-1, &[(1, param(0))]));
    assert!(
        !asks(&[but_the_last], &scatter(), &scatter(), same),
        "of all but the last"
    );
    // A place shorter than what an item stores.
    let mut short = scatter();
    short.at.words[0].0 = 63;
    assert!(!asks(&[all], &short, &short, same));
}

/// `T` has two halves of `items` words, and names no place twice, whichever half says it. Item `i`
/// of the one access stores at `T[items + i]`, of the other at `T[i]`.
#[test]
fn two_halves_of_a_list_are_told_apart_for_one_item_too() {
    for items in [4, 2, 1] {
        let half = |h: i64| {
            let at = |c: i64| loads(lin(0, &[]), &[(c, word(7, lin(h * items, &[(1, dim(0))])))]);
            let mut offset = at(64);
            offset.linear = lin(0, &[(1, dim(1))]);
            Place::new(&[lin(items, &[]), lin(64, &[])], offset, 1).within(&[at(1)])
        };
        let once = |halves: i64| {
            let index = lin(0, &[(1, dim(0)), (items, dim(1))]);
            let entry = loads(lin(0, &[]), &[(1, word(7, index))]);
            AssertData::Distinct {
                rank: 2,
                bounds: vec![lin(items, &[]), lin(halves, &[])],
                guards: vec![entry.clone()],
                value: entry,
            }
        };
        let apart = |facts: &[AssertData]| asks(facts, &half(1), &half(0), MeetingRef::Never);
        assert!(apart(&[once(2)]), "{items} items");
        assert!(!apart(&[]), "{items} items, and nobody says so");
        assert!(!apart(&[once(1)]), "{items} items, said of the first half");
    }
}

/// Token `t` stores 8 numbers at the slot `T[t]`, row `T[t] % 16` of page `T[t] / 16`: coordinates
/// token, element, page, row. A page has 1,024 bytes.
fn tokens_into_pages() -> Place {
    let slot = |c: i64, rest: LinearData| loads(rest, &[(c, word(7, lin(0, &[(1, dim(0))])))]);
    Place::new(
        &[
            lin(0, &[(1, param(0))]),
            lin(8, &[]),
            lin(1000, &[]),
            lin(16, &[]),
        ],
        plain(0, &[(1024, dim(2)), (64, dim(3)), (4, dim(1))]),
        4,
    )
    .within(&[
        slot(1, lin(0, &[])),
        slot(1, lin(0, &[(-16, dim(2)), (-1, dim(3))])),
        slot(-1, lin(0, &[(16, dim(2)), (1, dim(3))])),
    ])
}

/// What 8 requests hold: number `e` of row `r` of page `P[s, p]`, 4 pages a request: coordinates
/// request, page number, row, element.
fn rows_held() -> Place {
    let page = word(9, lin(0, &[(4, dim(0)), (1, dim(1))]));
    Place::new(
        &[lin(8, &[]), lin(4, &[]), lin(16, &[]), lin(8, &[])],
        loads(lin(0, &[(64, dim(2)), (4, dim(3))]), &[(1024, page)]),
        4,
    )
}

/// No slot of the tokens is a row that one of the first `requests` requests holds.
fn slots_are_new(requests: i64) -> AssertData {
    let slot = loads(lin(0, &[]), &[(1, word(7, lin(0, &[(1, dim(0))])))]);
    let page = word(9, lin(0, &[(4, dim(0)), (1, dim(1))]));
    AssertData::Apart {
        left: FamilyData {
            rank: 1,
            bounds: vec![lin(0, &[(1, param(0))])],
            guards: vec![slot.clone()],
            value: slot,
        },
        right: FamilyData {
            rank: 3,
            bounds: vec![lin(requests, &[]), lin(4, &[]), lin(16, &[])],
            guards: vec![],
            value: loads(lin(0, &[(1, dim(2))]), &[(16, page)]),
        },
    }
}

#[test]
fn a_write_into_pages_spares_what_requests_hold_only_by_the_facts() {
    let (new, held) = (tokens_into_pages(), rows_held());
    assert!(asks(&[slots_are_new(8)], &new, &held, MeetingRef::Never));
    assert!(!asks(&[], &new, &held, MeetingRef::Never), "no fact");
    assert!(
        !asks(&[slots_are_new(7)], &new, &held, MeetingRef::Never),
        "the last request's page may be written"
    );
    // Two tokens in one place, and none twice.
    let once = no_place_twice(lin(0, &[(1, param(0))]));
    assert!(asks(&[once], &new, &new, MeetingRef::SamePoint));
    assert!(!asks(&[], &new, &new, MeetingRef::SamePoint));
}

#[test]
fn a_write_into_a_page_says_its_slot() {
    // Any byte of row `r` of page `q` is stored at a token whose slot is `16 q + r`.
    let row = Place::new(
        &[lin(1000, &[]), lin(16, &[]), lin(64, &[])],
        plain(0, &[(1024, dim(0)), (64, dim(1)), (1, dim(2))]),
        1,
    );
    let slot = loads(lin(0, &[]), &[(1, word(7, lin(0, &[(1, dim(0))])))]);
    let says = |per: i64| plain(0, &[(per, dim(0)), (1, dim(1))]);
    let new = tokens_into_pages();
    assert!(asks(&[], &new, &row, MeetingRef::Says(&slot, &says(16))));
    assert!(!asks(&[], &new, &row, MeetingRef::Says(&slot, &says(8))));
}

#[test]
fn a_word_is_known_by_an_entry_that_is_seen_to_be_the_same() {
    // Row `i` of the one is coordinate 0, of the other coordinate 1; only the other reads the table
    // there.
    let row = |c: i64, d: u64| loads(lin(0, &[]), &[(1, word(7, lin(c, &[(1, dim(d))])))]);
    let rows = lin(0, &[(1, param(0))]);
    let one = Place::new(std::slice::from_ref(&rows), plain(0, &[(1, dim(0))]), 1);
    let other = Place::new(&[lin(1, &[]), rows], plain(0, &[(1, dim(1))]), 1);
    let reads = other.clone().within(&[row(0, 1)]);
    assert!(asks(
        &[],
        &one,
        &reads,
        MeetingRef::Says(&row(0, 0), &row(0, 1))
    ));
    assert!(
        !asks(&[], &one, &reads, MeetingRef::Says(&row(1, 0), &row(0, 1))),
        "the entry behind it"
    );
    assert!(
        !asks(&[], &one, &other, MeetingRef::Says(&row(0, 0), &row(0, 1))),
        "a word that nobody reads may have no value"
    );
}

#[test]
fn elements_that_share_a_scale_are_told_apart_by_their_block() {
    // Element `e` is number `o` of block `b`, 128 a block: coordinates row, element, block, number.
    // The code lies at the row and the element.
    let guard = |s: i64, c: i64| plain(c, &[(s, dim(1)), (-128 * s, dim(2)), (-s, dim(3))]);
    let codes = |blocks: i64| {
        Place::new(
            &[
                lin(0, &[(1, param(0))]),
                lin(4096, &[]),
                lin(blocks, &[]),
                lin(128, &[]),
            ],
            plain(0, &[(4096, dim(0)), (1, dim(1))]),
            1,
        )
        .within(&[guard(1, 0), guard(-1, 0)])
    };
    assert!(asks(&[], &codes(32), &codes(32), MeetingRef::SamePoint));
    // Without the second guard an element may have several blocks.
    let mut loose = codes(32);
    loose.guards.pop();
    assert!(!asks(&[], &loose, &loose, MeetingRef::SamePoint));
}

#[test]
fn a_family_of_one_value_needs_no_word() {
    // Page `P1` is written whole; the reader's page is `T[0]`, which a fact says is another.
    let page = |v: AffineData| {
        let mut at = v;
        at.linear.terms.push((1, dim(0)));
        Place::new(&[lin(4096, &[])], at, 1)
    };
    let read = |c: i64| loads(lin(0, &[]), &[(c, word(9, lin(0, &[])))]);
    let one = |value: AffineData| FamilyData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        value,
    };
    let apart = AssertData::Apart {
        left: one(read(1)),
        right: one(plain(0, &[(1, param(1))])),
    };
    let (a, b) = (page(plain(0, &[(4096, param(1))])), page(read(4096)));
    assert!(asks(&[apart], &a, &b, MeetingRef::Never));
    assert!(!asks(&[], &a, &b, MeetingRef::Never));
}

#[test]
fn a_table_that_was_copied_counts_as_its_copy() {
    // The scatter reads the list in buffer 7; the fact speaks of buffer 8, and 8 words of the one
    // are those of the other.
    let entry = |b: u64| word(b, lin(0, &[(1, dim(0))]));
    let pair = |x: u64, y: u64| {
        all_hold(
            &[lin(8, &[])],
            loads(lin(0, &[]), &[(1, entry(x)), (-1, entry(y))]),
        )
    };
    let of_copy = AssertData::Distinct {
        rank: 1,
        bounds: vec![lin(8, &[])],
        guards: vec![],
        value: loads(lin(0, &[]), &[(1, entry(8))]),
    };
    let same = MeetingRef::SamePoint;
    assert!(asks(
        &[pair(7, 8), pair(8, 7), of_copy.clone()],
        &scatter(),
        &scatter(),
        same
    ));
    assert!(
        !asks(&[pair(7, 8), of_copy], &scatter(), &scatter(), same),
        "one half alone"
    );
}

#[test]
fn what_the_check_has_no_word_for_is_refused() {
    let same = MeetingRef::SamePoint;
    let mut runtime = rows(64);
    runtime.at.linear.stride_terms.push((0, 1));
    assert!(
        !asks(&[], &runtime, &runtime, same),
        "a stride that is a parameter"
    );
    let mut digit = rows(64);
    digit.at.linear.terms.push((4096, VarData::ItemDiv(2)));
    assert!(!asks(&[], &digit, &digit, same), "a digit of the item");
    // Without a byte nothing is shared.
    let mut nothing = rows(0);
    nothing.width = 0;
    assert!(asks(&[], &nothing, &nothing, MeetingRef::Never));
}

/// **A question that is given up says so, and one that is answered no does not.** The same fact
/// stands in the list again and again, as each layer of a model asks it. A few of them leave the
/// question with nothing more to learn. Some thousands are more rows than are asked: no answer, and
/// the answers so far say that there was one without.
#[test]
fn a_question_past_its_limit_is_given_up_and_not_answered() {
    let in_the_pool = || {
        all_hold(
            &[lin(0, &[(1, param(0))])],
            loads(lin(0, &[]), &[(1, word(7, lin(0, &[(1, dim(0))])))]),
        )
    };
    let asked = |copies: usize| {
        let facts: Vec<AssertData> = (0..copies).map(|_| in_the_pool()).collect();
        let (mut answers, a) = (Answers::new(), scatter());
        let yes = answers.meet_only(
            &vec![(1, 8), (0, 100)],
            &facts.iter().collect(),
            (a.told(), a.told()),
            MeetingRef::SamePoint,
            &mut 0,
        );
        (yes, answers.given_up())
    };
    assert_eq!(asked(3), (false, false));
    assert_eq!(asked(7_000), (false, true));
}
