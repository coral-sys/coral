//! **An attention over what the pages had before the step and the rows that this very program
//! makes** (`OperandWire::Extended`). Row `t` of request `r` sees the positions `0 .. old` as the
//! pool has them when the program begins, where `old = lens[r] - starts[r + 1] + starts[r]`, and at
//! the positions from `old` up to its own the keys and values that the body computes for the
//! request's rows `starts[r] ..= t`.
//!
//! The program puts the step's keys and values into the pool first and attends over the pool as it
//! is then, by the operator of every attention. That is the same by facts that the store's contract
//! brings along and the launch asks for. A unit without one of them is refused:
//! 1. a row's slot is the place that the table of pages gives to its position, from below and from
//!    above;
//! 2. no two rows have one slot;
//! 3. no slot is the place of a position that a live request had before the step.
//!
//! They are asked for every attention, also for a second one over a pool that is stored already,
//! and of tables that all chips have: a chip with a table of its own would have facts that nobody
//! read.
//!
//! **Where one call stores and attends**, three more are asked before it is taken:
//! 4. every live row is one of a live request, and no other request has rows
//!    ([`rows_are_requests`]);
//! 5. every entry of every request's list, also one behind its length, is a page of the pool
//!    ([`lists_are_of_the_pool`]);
//! 6. a request's length fits its list and is no less than its rows of the step ([`lengths_fit`]).
//!
//! That call is given no slots. It finds a row by its request, so a row with a slot and no request
//! would be stored by the facts above and not by it. And it makes an address of each entry of a
//! list that it loads, with its bounds checks off: by the facts on the slots alone a page below 0
//! would be a row that is stored nowhere, and the call would write by it.
//!
//! By 3 the positions below `old` are as they were. By 1 and 2 position `old + n` holds what row
//! `starts[r] + n` stored, which is that row's value of the body.
//!
//! **Through a window** (`Tables::window`) row `t` begins at position `low[t]` and not at 0, and
//! entry `p` of its request's row of the table is page `first[r] + p`. The program does the same:
//! it stores, then attends through the window. The first and the third fact speak of the pages that
//! are still listed, by the very `first` of the attention, and what else an attention through a
//! window rests on (`slid_facts`) is asked for the port. Two things more are asked:
//! - The row of the table has an entry for each page from `first[r]` on, so also for those that
//!   the step's own rows go to.
//! - A step has no more rows than the window. Else a row could begin behind the first of its
//!   request's rows in the step, and the port would have fewer than no members. **Or a word of the
//!   row counts the port's members** (`Window::had`), and the launch says that it is their number,
//!   0 for such a row ([`had_facts`]).
//!
//! **Rows of other parts than keys and values** ([`Program::stores_kept_rows`]), as DeepSeek-V4's
//! codes, scales and turned numbers, are the same: each part goes on with the value that the
//! program stores at that part's place, by slots of which the facts above hold.
use super::super::facts::{fact_form, unsaid};
use super::super::kept::{BlocksBefore, Holds, KeptRun};
use super::super::kept_rows::Kept;
use super::super::pool::{had_facts, own_rows, Sizes, Slots, Tables};
use super::super::ranges::most_said;
use super::super::unit::Stores;
use super::super::view::{linear, linear_form, number, sum, sum_form, word, Not};
use super::Program;
use crate::ir::Element;
use crate::why::EmitError;
use coral_plan_schema::data::{
    AffineWire, AssertWire, FamilyWire, LinearWire, OperandWire, OwnItemsWire, VarWire,
    WordKindWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire;

#[cfg(test)]
mod tests;

/// The values of a body node for the rows of a request up to the item's own: the node, and how many
/// members the operand has with them.
pub(super) type OwnRows<'a> = (u64, &'a AffineWire);

/// What a part of kept rows goes on with behind its port: the body node, how many members there are
/// with it, and which rows of the step have them.
#[derive(Clone, Copy)]
pub(super) struct GoesOn<'a> {
    pub body: u64,
    pub count: &'a AffineWire,
    pub own: &'a OwnItemsWire,
}

const OTHERS: &str = "an attention that goes on with other rows than its request's up to its own";

const OTHER_ENTRIES: Not =
    "an attention that goes on with other entries than those of its request's blocks up to its own";

/// The facts that `b.before` and `closed` are how many whole blocks of `block` positions a request
/// had before the step, and has at a row: from below and from above, each.
fn counts_blocks(
    items: &LinearWire,
    b: &BlocksBefore,
    closed: BufferIxWire,
    block: i64,
) -> Vec<(AssertWire, Not)> {
    let i32s = |of, more, at: u64| word(of, WordKindWire::I32, more, &[(1, VarWire::Dim(at))]);
    let hold = |bounds: Vec<LinearWire>, guards, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    // `sign` times how many positions the request of coordinate `r` had before the step.
    let old = |sign: i64, r: u64| {
        [
            (sign, i32s(b.lens, 0, r)),
            (-sign, i32s(b.starts, 1, r)),
            (sign, i32s(b.starts, 0, r)),
        ]
    };
    let before = |sign: i64, more: i64| {
        let mut words = old(-sign, 0).to_vec();
        words.push((sign * block, i32s(b.before, 0, 0)));
        hold(vec![b.requests.clone()], vec![], sum(more, &[], &words))
    };
    // The row's position and one more, `lens[r] - starts[r + 1] + t + 1`.
    let at_row = |sign: i64, more: i64| {
        let words = [
            (sign * block, i32s(closed, 0, 0)),
            (-sign, i32s(b.lens, 0, 1)),
            (sign, i32s(b.starts, 1, 1)),
        ];
        let conclusion = sum(more - sign, &[(-sign, VarWire::Dim(0))], &words);
        let guards = own_rows(b.starts, &VarWire::Dim(1)).to_vec();
        hold(vec![items.clone(), b.requests.clone()], guards, conclusion)
    };
    let least = sum(0, &[], &[(1, i32s(b.before, 0, 0))]);
    let (old, own) = (
        "nothing says how many blocks of a request were closed before the step",
        "nothing says how many blocks are closed at a row",
    );
    vec![
        (hold(vec![b.requests.clone()], vec![], least), old),
        (before(1, block - 1), old),
        (before(-1, 0), old),
        (at_row(1, block - 1), own),
        (at_row(-1, 0), own),
    ]
}

/// `count` is how many positions a row sees, `lens[r] - starts[r + 1] + t + 1`: less by `low[t]`
/// where it begins there.
fn up_to_own(count: &AffineWire, t: &Tables) -> bool {
    let (row, request) = (VarWire::Dim(0), VarWire::Dim(3));
    let i32s = |of, more, at: &VarWire| word(of, WordKindWire::I32, more, &[(1, at.clone())]);
    let mut words = vec![
        (1, i32s(t.all(), 0, &request)),
        (-1, i32s(t.starts, 1, &request)),
    ];
    words.extend(t.window.map(|w| (-1, i32s(w.low, 0, &row))));
    let own = sum(1, &[(1, row)], &words);
    let (count, own) = (sum_form(count, &[]), sum_form(&own, &[]));
    count.is_ok() && count == own
}

/// Row `t`'s slot, and as a guard that the row has one.
fn slot_of_row(slots: &Slots) -> (WordWire, AffineWire) {
    let slot = word(slots.table, slots.kind, 0, &[(1, VarWire::Dim(0))]);
    let there = sum(0, &[], &[(1, slot.clone())]);
    (slot, there)
}

/// The fact that no two live rows have one slot.
fn no_slot_twice(items: &LinearWire, slots: &Slots) -> AssertWire {
    let (_, there) = slot_of_row(slots);
    AssertWire::Distinct {
        rank: 1,
        bounds: vec![items.clone()],
        guards: vec![there.clone()],
        value: there,
    }
}

/// The fact that a live row's slot is a place of the live pages. `None`: their number is no plain
/// sum of 64 bits.
fn slot_in_the_pool(items: &LinearWire, slots: &Slots) -> Option<AssertWire> {
    let (slot, there) = slot_of_row(slots);
    let pages = &slots.pages;
    let places = |n: i64| n.checked_mul(slots.positions);
    let one = |(n, of): &(i64, VarWire)| Some((places(*n)?, of.clone()));
    let terms: Vec<_> = pages.terms.iter().map(one).collect::<Option<_>>()?;
    let last = places(pages.constant)?.checked_sub(1)?;
    pages.stride_terms.is_empty().then(|| AssertWire::AllHold {
        rank: 1,
        bounds: vec![items.clone()],
        guards: vec![there],
        conclusion: sum(last, &terms, &[(-1, slot)]),
    })
}

/// Whether `facts` say what makes the places of the live rows differ, which the program then
/// promises to the compiler ([`crate::ir::Operation::PutRowsAllDiffer`]): no two of them have one
/// slot, and each slot is a place of the pool. Without the second, two slots of 64 bits that differ
/// could be one place of 32. That a row past the live ones has none is asked of every store.
pub(in crate::compose) fn says_places_differ(
    facts: &[AssertWire],
    items: &LinearWire,
    slots: &Slots,
) -> bool {
    let says = |wanted: &AssertWire| {
        let wanted = fact_form(wanted).ok();
        wanted.is_some() && facts.iter().any(|f| fact_form(f).ok() == wanted)
    };
    says(&no_slot_twice(items, slots)) && slot_in_the_pool(items, slots).is_some_and(|f| says(&f))
}

const PLACE: Not =
    "nothing says that a row's slot is the place of its position in its request's pages";

/// The facts that a row's slot is the place of its position, from below and from above. A
/// request's row of the table has `listed` pages.
fn is_its_place(
    items: &LinearWire,
    (positions, listed): (i64, i64),
    t: &Tables,
    slots: &Slots,
) -> [(AssertWire, Not); 2] {
    let dim = VarWire::Dim;
    let words = |of, constant, terms: &[(i64, VarWire)]| -> WordWire {
        word(of, WordKindWire::I32, constant, terms)
    };
    // How many positions stand before the first page that request `r` lists, `times` over.
    let left = |times: i64, r: u64| {
        let first = t.window.map(|w| words(w.first, 0, &[(1, dim(r))]));
        first.map(|first| (times * positions, first))
    };
    let (slot, _) = slot_of_row(slots);
    // Row `t` of request `r`, whose last row has position `lens[r] - 1`: position
    // `positions * p + i` of its listed ones is its own. The coordinates are `t`, `r`, `p`, `i`.
    let (first, next, lens) = (
        words(t.starts, 0, &[(1, dim(1))]),
        words(t.starts, 1, &[(1, dim(1))]),
        words(t.all(), 0, &[(1, dim(1))]),
    );
    let place = |sign: i64| {
        let at = [(sign * positions, dim(2)), (sign, dim(3)), (-sign, dim(0))];
        let mut last = vec![(-sign, lens.clone()), (sign, next.clone())];
        last.extend(left(sign, 1));
        sum(0, &at, &last)
    };
    let guards = vec![
        sum(0, &[(1, dim(0))], &[(-1, first)]),
        sum(-1, &[(-1, dim(0))], &[(1, next.clone())]),
        place(1),
        place(-1),
    ];
    let page = words(t.pages, 0, &[(listed, dim(1)), (1, dim(2))]);
    [1, -1].map(|sign: i64| {
        let is = AssertWire::AllHold {
            rank: 4,
            bounds: vec![
                items.clone(),
                t.requests.clone(),
                linear(listed, &[]),
                linear(positions, &[]),
            ],
            guards: guards.clone(),
            conclusion: sum(
                0,
                &[(-sign, dim(3))],
                &[(sign, slot.clone()), (-sign * positions, page.clone())],
            ),
        };
        (is, PLACE)
    })
}

/// The facts that the store has to rest on, each with the refusal of a unit that does not ask for
/// it. A request's row of the table has `listed` pages.
fn wanted(
    items: &LinearWire,
    (positions, listed): (i64, i64),
    t: &Tables,
    slots: &Slots,
) -> Vec<(AssertWire, Not)> {
    let dim = VarWire::Dim;
    let words = |of, constant, terms: &[(i64, VarWire)]| -> WordWire {
        word(of, WordKindWire::I32, constant, terms)
    };
    // How many positions stand before the first page that request `r` lists, `times` over.
    let left = |times: i64, r: u64| {
        let first = t.window.map(|w| words(w.first, 0, &[(1, dim(r))]));
        first.map(|first| (times * positions, first))
    };
    let (_, there) = slot_of_row(slots);
    let distinct = no_slot_twice(items, slots);
    // Position `positions * p + i` of those that request `r` lists was there before the step. The
    // coordinates are `r`, `p`, `i`.
    let mut old = vec![
        (1, words(t.all(), 0, &[(1, dim(0))])),
        (-1, words(t.starts, 1, &[(1, dim(0))])),
        (1, words(t.starts, 0, &[(1, dim(0))])),
    ];
    old.extend(left(-1, 0));
    let page = words(t.pages, 0, &[(listed, dim(0)), (1, dim(1))]);
    let apart = AssertWire::Apart {
        left: FamilyWire {
            rank: 1,
            bounds: vec![items.clone()],
            guards: vec![there.clone()],
            value: there,
        },
        right: FamilyWire {
            rank: 3,
            bounds: vec![
                t.requests.clone(),
                linear(listed, &[]),
                linear(positions, &[]),
            ],
            guards: vec![sum(-1, &[(-positions, dim(1)), (-1, dim(2))], &old)],
            value: sum(0, &[(1, dim(2))], &[(positions, page)]),
        },
    };
    let mut all = is_its_place(items, (positions, listed), t, slots).to_vec();
    all.extend([
        (distinct, "nothing says that no two rows have one slot"),
        (
            apart,
            "nothing says that no slot is the place of a position that a request had before the step",
        ),
    ]);
    // Of each request, coordinate 0. Without a window it is asked of the plan alone, by the most
    // that a request's length may be.
    if let Some(left) = left(1, 0) {
        let lens = words(t.all(), 0, &[(1, dim(0))]);
        let fits = AssertWire::AllHold {
            rank: 1,
            bounds: vec![t.requests.clone()],
            guards: vec![],
            conclusion: sum(positions * listed, &[], &[(-1, lens), left]),
        };
        let why = "nothing says that a request's row of the table has an entry for each of its pages from the first on";
        all.push((fits, why));
    }
    all
}

/// The facts that the one call for the store and the attention rests on beside those of [`wanted`],
/// each with the refusal of a unit that does not ask for it: the first rows begin at 0, rise, and
/// are the number of live rows for the first request that is not live and behind the last of all
/// `requests`. So every live row is one of a live request, and no other request has a row.
fn rows_are_requests(items: &LinearWire, requests: i64, t: &Tables) -> [(AssertWire, Not); 5] {
    let dim = VarWire::Dim;
    let first = |constant: i64, terms: &[(i64, VarWire)]| -> WordWire {
        word(t.starts, WordKindWire::I32, constant, terms)
    };
    // Of no coordinate, or of a request `r`.
    let holds = |bounds: Vec<LinearWire>, conclusion: AffineWire| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    };
    // `sign * (starts[at] - live rows)`.
    let from_live = |sign: i64, at: WordWire| -> AffineWire {
        let mut of = sum(-sign * items.constant, &[], &[(sign, at)]);
        of.linear.terms = items
            .terms
            .iter()
            .map(|(n, v)| (-sign * n, v.clone()))
            .collect();
        of
    };
    let live = WordWire {
        index: t.requests.clone(),
        ..first(0, &[])
    };
    let rises = sum(
        0,
        &[],
        &[
            (1, first(1, &[(1, dim(0))])),
            (-1, first(0, &[(1, dim(0))])),
        ],
    );
    let why = "nothing says that every live row is one of a live request";
    [
        (holds(vec![], sum(0, &[], &[(1, first(0, &[]))])), why),
        (holds(vec![], sum(0, &[], &[(-1, first(0, &[]))])), why),
        (holds(vec![], from_live(1, live)), why),
        (holds(vec![], from_live(-1, first(requests, &[]))), why),
        (holds(vec![linear(requests, &[])], rises), why),
    ]
}

/// The bounds and the conclusion of a fact that holds without a condition.
type Plain = (Vec<LinearWire>, AffineWire);

/// The fact in its one form, where it has no condition.
fn plain_fact(fact: &AssertWire) -> Option<Plain> {
    match fact_form(fact).ok()? {
        AssertWire::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } if guards.is_empty() && rank == bounds.len() as u64 => Some((bounds, conclusion)),
        _ => None,
    }
}

/// Whether the facts say that a sum of the launch's numbers is at least `n`: that the most of the
/// sum with the other sign is no more than `-n`.
fn at_least(facts: &Vec<AssertWire>, l: &LinearWire, n: i64) -> bool {
    let less = |n: i64| n.checked_neg();
    let terms = l.terms.iter().map(|(n, v)| Some((less(*n)?, v.clone())));
    let (Some(constant), Some(terms), Some(n)) = (less(l.constant), terms.collect(), less(n))
    else {
        return false;
    };
    let turned = LinearWire {
        constant,
        terms,
        stride_terms: l.stride_terms.clone(),
    };
    most_said(facts, &turned).is_some_and(|most| most <= n)
}

/// Whether the facts say that a sum of the launch's numbers is at most `n`.
fn no_more(facts: &Vec<AssertWire>, l: &LinearWire, n: i64) -> bool {
    most_said(facts, l).is_some_and(|most| most <= n)
}

/// The word that a sum over one coordinate reads, `sign` times and no other, with what is added.
fn one_word(c: &AffineWire, sign: i64, of: &WordWire) -> Option<LinearWire> {
    (c.words == [(sign, of.clone())]).then(|| c.linear.clone())
}

/// Whether the launch says that every entry of the lists of all `requests`, `listed` each, is a
/// page of a pool of `pages` pages. It may say it of more lists, and of fewer pages.
fn lists_are_of_the_pool(
    facts: &Vec<AssertWire>,
    t: &Tables,
    [requests, listed]: [i64; 2],
    pages: i64,
) -> bool {
    let plain: Vec<Plain> = facts.iter().filter_map(plain_fact).collect();
    let entry = word(t.pages, WordKindWire::I32, 0, &[(1, VarWire::Dim(0))]);
    let of_all = |bounds: &[LinearWire]| match bounds {
        [b] => (requests.checked_mul(listed)).is_some_and(|n| at_least(facts, b, n)),
        _ => false,
    };
    let least = |(bounds, c): &Plain| {
        of_all(bounds) && one_word(c, 1, &entry).is_some_and(|l| number(&l) == Some(0))
    };
    // `most - 1 - entry >= 0`, and `most` is no more than the pages.
    let most = |(bounds, c): &Plain| {
        of_all(bounds)
            && one_word(c, -1, &entry).is_some_and(|mut l| {
                l.constant = l.constant.saturating_add(1);
                no_more(facts, &l, pages)
            })
    };
    plain.iter().any(least) && plain.iter().any(most)
}

/// Whether the launch says of all `requests` that their lengths are from 0 to `most`, or to fewer,
/// and of the live ones that a length is no less than the request's rows of the step. With a window
/// these are the lengths of what a request lists, and the last is said of all that it has and of
/// its first page, of `page` positions: so no page has left on which this step stores.
fn lengths_fit(
    facts: &Vec<AssertWire>,
    t: &Tables,
    requests: i64,
    (most, page): (i64, i64),
) -> bool {
    let plain: Vec<Plain> = facts.iter().filter_map(plain_fact).collect();
    let of = |table, more| word(table, WordKindWire::I32, more, &[(1, VarWire::Dim(0))]);
    let len = of(t.lens, 0);
    let of_all = |bounds: &[LinearWire]| match bounds {
        [b] => at_least(facts, b, requests),
        _ => false,
    };
    let least = |(bounds, c): &Plain| {
        of_all(bounds) && one_word(c, 1, &len).is_some_and(|l| number(&l) == Some(0))
    };
    let fits = |(bounds, c): &Plain| {
        of_all(bounds) && one_word(c, -1, &len).is_some_and(|l| no_more(facts, &l, most))
    };
    // `lens[r] - starts[r + 1] + starts[r] >= 0`, and with a window less `page * first[r]`.
    let mut words = vec![
        (1, of(t.all(), 0)),
        (-1, of(t.starts, 1)),
        (1, of(t.starts, 0)),
    ];
    words.extend(t.window.map(|w| (-page, of(w.first, 0))));
    let rows = sum_form(&sum(0, &[], &words), &[]);
    let live = linear_form(&t.requests, &[]);
    let has_its_rows = |(bounds, c): &Plain| {
        rows.as_ref() == Ok(c) && matches!((&bounds[..], &live), ([b], Ok(live)) if b == live)
    };
    plain.iter().any(least) && plain.iter().any(fits) && plain.iter().any(has_its_rows)
}

impl<'a> Program<'a> {
    /// The step's store in `pool`, for an attention whose keys and values go on with `own` behind
    /// the positions that `tables` give a request before the step. Behind this store the pool has
    /// what the attention reads, by the facts above.
    pub(super) fn stores_own_rows(
        &self,
        pool: BufferIxWire,
        tables: &Tables,
        own: [OwnRows<'_>; 2],
    ) -> Result<&'a Stores, EmitError> {
        let (unit, said) = (self.unit, self.said);
        let stores = said.stores.iter().find(|s| s.0 == pool).map(|s| &s.1);
        let Some(
            stores @ Stores::Pool {
                keys,
                values,
                slots,
                ..
            },
        ) = stores
        else {
            return Err(unit.view(pool)(
                "an attention over rows of its own step that the program does not store there",
            ));
        };
        for (output, (body, count)) in [keys, values].into_iter().zip(own) {
            if unit.contract.outputs[*output].source != OperandWire::Body(body) {
                return Err(unit.view(pool)(
                    "an attention over other rows of its own step than the program stores there",
                ));
            }
            if !up_to_own(count, tables) {
                return Err(unit.view(pool)(OTHERS));
            }
        }
        let array = unit.array(pool)?;
        let view = &unit.contract.outputs[*keys].view;
        let sizes = Sizes::of(&array.shape, array.element.bytes(), view);
        let sizes = sizes.map_err(unit.view(pool))?;
        self.rows_lie(pool, sizes.positions, tables, slots)?;
        Ok(stores)
    }

    /// The step's store in the array of `run`, for an attention of which this part of the rows goes
    /// on with `own` behind the positions that `tables` give a request before the step.
    pub(super) fn stores_kept_rows(
        &self,
        run: &KeptRun,
        tables: &Tables,
        goes: GoesOn<'_>,
    ) -> Result<&'a Stores, EmitError> {
        self.unit.up_to_reader(goes.own)?;
        let (stores, slots) = self.stored_part(run, goes.body, 1)?;
        if !up_to_own(goes.count, tables) {
            return Err(self.unit.view(run.buffer)(OTHERS));
        }
        self.rows_lie(run.buffer, run.run.positions, tables, slots)?;
        Ok(stores)
    }

    /// The step's store of entries in the array of `run`, for an attention of which this part goes
    /// on with `goes` behind the entries that `b` gives a request before the step, and the table of
    /// how many each row reads.
    ///
    /// Entry `j` of a request is that of its positions `block * j` up to `block * (j + 1)`. The
    /// step's own are made by the rows that end their blocks, `block` rows from one to the next,
    /// the last of them the row of position `block * closed[t] - 1`. The program stores them first
    /// and then reads the entries from the first one on. **That is the same** where a slot is the
    /// place of its row's position in the request's pages, no two are one, and none is that of a
    /// position from before the step ([`wanted`], for the places among positions that the slots
    /// are: the store has an entry for `block` of them, and only the last one's slot stores it);
    /// and where `before` and `closed` are the numbers of whole blocks ([`counts_blocks`]).
    pub(super) fn stores_entries(
        &self,
        run: &KeptRun,
        b: &BlocksBefore,
        goes: GoesOn<'_>,
    ) -> Result<(&'a Stores, BufferIxWire), EmitError> {
        let unit = self.unit;
        let no = unit.view(run.buffer);
        let (stores, slots) = self.stored_part(run, goes.body, b.block)?;
        let [(1, closed)] = &goes.count.words[..] else {
            return Err(no(OTHER_ENTRIES));
        };
        let closed = closed.buffer;
        let block = i64::try_from(b.block).map_err(|_| no(OTHER_ENTRIES))?;
        let (row, request) = (VarWire::Dim(0), VarWire::Dim(3));
        let i32s = |of, more, at: &VarWire| word(of, WordKindWire::I32, more, &[(1, at.clone())]);
        let counted = i32s(closed, 0, &row);
        // Position `p` of request `r` is that of row `p - lens[r] + starts[r + 1]`.
        let last = [
            (block, counted.clone()),
            (-1, i32s(b.lens, 0, &request)),
            (1, i32s(b.starts, 1, &request)),
        ];
        let same = |one: &AffineWire, other: AffineWire| {
            let one = sum_form(one, &[]);
            one.is_ok() && one == sum_form(&other, &[])
        };
        if goes.own.every != b.block
            || !same(goes.count, sum(0, &[], &[(1, counted)]))
            || !same(&goes.own.last, sum(-1, &[], &last))
        {
            return Err(no(OTHER_ENTRIES));
        }
        let facts = &unit.contract.relies_on;
        let counts = counts_blocks(unit.items(), b, closed, block);
        if let Some(why) = unsaid(facts, counts).map_err(&no)? {
            return Err(no(why));
        }
        let tables = Tables {
            pages: b.pages,
            lens: b.lens,
            starts: b.starts,
            requests: b.requests.clone(),
            window: None,
        };
        let positions = u64::try_from(slots.positions).map_err(|_| no(OTHER_ENTRIES))?;
        self.rows_lie(run.buffer, positions, &tables, slots)?;
        Ok((stores, closed))
    }

    /// The store of the part `run` of a row, or of the entry that a row ends of a block of `block`
    /// positions, of the value of body node `body`, and its slots.
    fn stored_part(
        &self,
        run: &KeptRun,
        body: u64,
        block: u64,
    ) -> Result<(&'a Stores, &'a Slots), EmitError> {
        let (unit, pool) = (self.unit, run.buffer);
        let no = unit.view(pool);
        let stores = self.said.stores.iter().find(|s| s.0 == pool).map(|s| &s.1);
        let Some(stores @ Stores::Rows { pieces, wide, to }) = stores else {
            return Err(no(
                "an attention over rows of its own step that the program does not store there",
            ));
        };
        let of = run.run;
        let holds = |kind| match kind {
            Kept::Codes => run.holds == Holds::Codes,
            Kept::Scales => run.holds == Holds::Scales,
            Kept::Numbers(Element::Bf16) => run.holds == Holds::Numbers,
            Kept::Numbers(Element::F32) => run.holds == Holds::Wide,
            Kept::Numbers(_) => false,
            Kept::Filling => false,
        };
        let a_part = pieces.iter().find(|p| {
            holds(p.kind) && (p.first.checked_mul(of.number), p.count) == (Some(of.first), of.count)
        });
        let own = OperandWire::Body(body);
        let stored = a_part.is_some_and(|p| unit.contract.outputs[p.output].source == own);
        let positions = u64::try_from(to.slots.positions).ok();
        let same = wide.checked_mul(of.number) == Some(of.position)
            && to.block == block
            && positions.is_some()
            && positions == of.positions.checked_mul(block);
        if !stored || !same {
            return Err(no(
                "an attention over other rows of its own step than the program stores there",
            ));
        }
        Ok((stores, &to.slots))
    }

    /// The launch says that row `t`'s slot is the place of its position in a store that keeps every
    /// page of the requests of `tables`: so a slot is the last of a block of positions, of which a
    /// page has whole ones, where the position is. The store's own table of pages is that of the
    /// facts; no text is given it.
    pub(super) fn slots_are_positions(
        &self,
        tables: &Tables,
        slots: &Slots,
    ) -> Result<(), EmitError> {
        let unit = self.unit;
        let facts = &unit.contract.relies_on;
        let no = unit.view(slots.table);
        let (slot, _) = slot_of_row(slots);
        // `slots[t] - positions * pages[listed * r + p] - i`.
        let table = |f: &AssertWire| match f {
            AssertWire::AllHold { conclusion, .. } => match &conclusion.words[..] {
                [a, b] => {
                    let of_slot = (1, slot.clone());
                    let page = [(a, b), (b, a)].into_iter().find(|w| *w.0 == of_slot)?.1;
                    let listed = page
                        .1
                        .index
                        .terms
                        .iter()
                        .find(|t| t.1 == VarWire::Dim(1))?
                        .0;
                    (page.0 == -slots.positions).then_some((page.1.buffer, listed))
                }
                _ => None,
            },
            _ => None,
        };
        for (pages, listed) in facts.iter().filter_map(table) {
            let own = Tables {
                pages,
                lens: tables.all(),
                window: None,
                ..tables.clone()
            };
            let place = is_its_place(unit.items(), (slots.positions, listed), &own, slots);
            if unsaid(facts, place).map_err(&no)?.is_none() {
                return Ok(());
            }
        }
        Err(no(PLACE))
    }

    /// The launch says that what the step stores by `slots` in `pool`, of `positions` a page, lies
    /// where `tables` have the rows of the step, and that all else is as it was.
    fn rows_lie(
        &self,
        pool: BufferIxWire,
        positions: u64,
        tables: &Tables,
        slots: &Slots,
    ) -> Result<(), EmitError> {
        let (unit, said) = (self.unit, self.said);
        let facts = &unit.contract.relies_on;
        // The facts below are read for the arrays that this chip names. They are every chip's if
        // these are. A table that no program is given has one number for all chips, or they are
        // refused as unlike.
        let mut four = [tables.pages, tables.lens, tables.starts, slots.table].into_iter();
        let given = |t: &BufferIxWire| unit.array(*t).is_ok();
        if self.ranks.by_rank && four.any(|t| given(&t) && !self.is_everyones(t)) {
            return Err(unit.view(pool)(
                "an attention over rows of its own step by tables that each chip has for itself",
            ));
        }
        let no = unit.view(pool);
        if let Some(had) = had_facts(tables, unit.items()) {
            if let Some(why) = unsaid(facts, had).map_err(&no)? {
                return Err(no(why));
            }
        } else if tables.window.is_some_and(|w| said.rows > w.size) {
            return Err(no(
                "an attention through a window over rows of its own step, which has more rows than the window",
            ));
        }
        let listed = unit.array(tables.pages)?.shape.last().copied();
        let signed = |n: Option<u64>| n.and_then(|n| i64::try_from(n).ok());
        let (Some(positions), Some(listed)) = (signed(Some(positions)), signed(listed)) else {
            return Err(no("a pool of more than 64 bits"));
        };
        if positions.checked_mul(listed).is_none() {
            return Err(no("a pool of more than 64 bits"));
        }
        let wanted = wanted(unit.items(), (positions, listed), tables, slots);
        match unsaid(facts, wanted).map_err(&no)? {
            Some(why) => Err(no(why)),
            None => Ok(()),
        }
    }

    /// Whether the launch says of all `requests`, whose lists have `listed` pages each, what the
    /// one call for the store in `pool` and the attention needs of them: [`rows_are_requests`],
    /// [`lists_are_of_the_pool`] and [`lengths_fit`].
    ///
    /// # Errors
    /// It does not.
    pub(super) fn has_requests_for_rows(
        &self,
        pool: BufferIxWire,
        [requests, listed]: [u64; 2],
        tables: &Tables,
    ) -> Result<(), EmitError> {
        let unit = self.unit;
        let no = unit.view(pool);
        let array = unit.array(pool)?;
        let stored = self.said.stores.iter().find_map(|s| match &s.1 {
            Stores::Pool { keys, .. } if s.0 == pool => Some(&unit.contract.outputs[*keys].view),
            _ => None,
        });
        let view = stored.ok_or_else(|| no("a pool that no row of the step goes into"))?;
        let sizes = Sizes::of(&array.shape, array.element.bytes(), view).map_err(&no)?;
        let signed = |n: u64| i64::try_from(n).ok();
        let positions = listed.checked_mul(sizes.positions).and_then(signed);
        let (Some(requests), Some(listed), Some(pages), Some(positions), Some(page)) = (
            signed(requests),
            signed(listed),
            signed(sizes.pages),
            positions,
            signed(sizes.positions),
        ) else {
            return Err(no("tables of more than 64 bits"));
        };
        let facts = &unit.contract.relies_on;
        let wanted = rows_are_requests(unit.items(), requests, tables);
        if let Some(why) = unsaid(facts, wanted).map_err(&no)? {
            return Err(no(why));
        }
        if !lists_are_of_the_pool(facts, tables, [requests, listed], pages) {
            return Err(no(
                "nothing says that every page that a request lists, also behind its length, is one of the pool",
            ));
        }
        if !lengths_fit(facts, tables, requests, (positions, page)) {
            return Err(no(
                "nothing says that a request's length fits its list and is no less than its rows of the step",
            ));
        }
        Ok(())
    }

    /// Whether one array is this buffer on every chip.
    fn is_everyones(&self, buffer: BufferIxWire) -> bool {
        let array = self.unit.array(buffer);
        array.is_ok_and(|a| a.place == ProgramPlaceWire::Whole)
    }
}
