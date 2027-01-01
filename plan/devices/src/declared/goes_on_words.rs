//! **The words of a read, found** ([`read_rows`]): those of the port itself, and those that only
//! the facts of its part name, by the first fact that has the whole form.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use super::goes_on_data::*;
use super::joining_next::check_fact_same;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// [`slid_of`]; `None` where the port has no such words, or numbers past those that are looked at.
pub(super) fn read_slid(q: &PortData) -> (r: Option<Option<SlidData<'_>>>)
    ensures
        r matches Some(s) ==> slid_of(q.den()) == slid_den(s) && (s matches Some(w) ==> w.fine()),
{
    proof {
        reveal(ViewData::den);
        reveal(slid_of);
    }
    if q.members.words.len() != 3 {
        return Some(None);
    }
    let v = &q.view;
    if v.guards.len() != 6 || v.guards[3].words.len() < 2 || v.guards[5].words.is_empty()
        || v.bounds.len() != 6 {
        return None;
    }
    let s = SlidData {
        low: &q.members.words[2].1,
        first: &v.guards[3].words[1].1,
        listed: &v.guards[5].words[0].1,
        window: v.bounds[1].constant,
    };
    if !check_based(s.low) || !check_based(s.first) || !check_based(s.listed) || s.window <= 0
        || s.window > MOST {
        return None;
    }
    proof {
        let d = q.den();
        assert(d.view.guards[3] == v.guards@[3].den() && d.view.guards[5] == v.guards@[5].den());
        assert(d.view.bounds[1] == v.bounds@[1].den());
    }
    Some(Some(s))
}

/// The words and the numbers at the places where [`reads_rows`] wants them, without those that a
/// fact says: the length is the word `len`.
pub(super) fn read_own_rows<'a>(q: &'a PortData, len: &'a WordData) -> (r: Option<RowsData<'a>>)
    ensures
        r matches Some(x) ==> x.den() == named_in(q.den(), len.den(), None) && x.fine()
            && q.view.cells@.len() == 1 && q.view.bounds@.len() == 6 && x.blocks is None
            && x.had is None,
{
    proof {
        reveal(ViewData::den);
    }
    let pin = q.pin.as_ref()?;
    if pin.guards.is_empty() || pin.guards[0].words.is_empty() || q.view.cells.len() != 1
        || q.view.bounds.len() != 6 {
        return None;
    }
    let c = &q.view.cells[0].offset;
    if c.words.is_empty() || c.linear.terms.len() != 2 {
        return None;
    }
    let slid = read_slid(q)?;
    let each = q.view.bounds[5].constant;
    let x = RowsData {
        first: &pin.guards[0].words[0].1,
        len,
        table: &c.words[0].1,
        items: &q.view.bounds[0],
        requests: &q.view.bounds[3],
        wide: &q.view.bounds[2],
        page: each,
        each,
        row: q.view.bounds[4].constant,
        page_bytes: c.words[0].0,
        row_bytes: c.linear.terms[0].0,
        at: c.linear.constant,
        step: c.linear.terms[1].0,
        slid,
        blocks: None,
        had: None,
    };
    if x.page <= 0 || x.page > MOST || x.row <= 0 || x.row > MOST || !check_based(x.first)
        || !check_based(x.len) || !check_based(x.table) {
        return None;
    }
    proof {
        lemma_pinned(pin.den());
        let d = q.den();
        assert(d.pin.get() == Some(pin.den()));
        assert(pin.den().guards[0] == pin.guards@[0].den());
        assert(d.view.cells[0] == q.view.cells@[0].den());
        assert forall|i: int| 0 <= i < 6 implies #[trigger] d.view.bounds[i]
            == q.view.bounds@[i].den() by {}
    }
    Some(x)
}

/// What [`named_by_fact`] says of a port by blocks, if `f` can be its fact; `None` where `f` is no
/// fact of this form, or has numbers past those that are looked at.
pub(super) fn read_by_fact<'a>(q: &'a PortData, f: &'a AssertData) -> (r: Option<RowsData<'a>>)
    requires
        q.members.words@.len() == 1,
    ensures
        r matches Some(x) ==> x.den() == named_by_fact(q.den(), f.den()) && x.fine()
            && x.blocks is Some && x.had is None && q.view.cells@.len() == 1 && q.view.bounds@.len()
            == 6,
{
    let conclusion = match f {
        AssertData::AllHold { conclusion, .. } => conclusion,
        _ => return None,
    };
    if conclusion.words.len() != 3 {
        return None;
    }
    let (minus, closed) = (conclusion.words[2].0, &q.members.words[0].1);
    if minus > -2 || !check_based(closed) {
        return None;
    }
    if minus < -MOST {
        return None;
    }
    let y = read_own_rows(q, &conclusion.words[0].1)?;
    let every = -minus;
    if y.each > MOST / every {
        return None;
    }
    proof {
        reveal(AssertData::den);
        let (e, b) = (y.each as int, every as int);
        lemma_fundamental_div_mod(MOST as int, b);
        lemma_mod_bound(MOST as int, b);
        lemma_mul_inequality(e, MOST as int / b, b);
        lemma_mul_is_commutative(MOST as int / b, b);
        lemma_mul_is_commutative(e, b);
        lemma_mul_inequality(1, b, e);
        lemma_mul_basics(e);
        assert(f.den()->AllHold_conclusion.words[0].1 == conclusion.words@[0].1.den());
        assert(f.den()->AllHold_conclusion.words[2] == (
            minus as int,
            conclusion.words@[2].1.den(),
        ));
    }
    Some(RowsData { page: y.each * every, blocks: Some(BlocksData { every, closed }), ..y })
}

/// [`closed_no_more`].
pub(super) fn closed_at_most(x: &RowsData<'_>, b: &BlocksData<'_>) -> (r: AssertData)
    requires
        x.fine() && b.fine() && x.blocks == Some(*b),
    ensures
        r.den() == closed_no_more(x.den()) && r is AllHold,
{
    of_items(
        x,
        None,
        with_word(with_behind(with_dim(num(1), 1, 0), x, 1), -b.every, entry_data(b.closed, 0, 0)),
    )
}

/// Whether the two words are one, exactly.
pub(super) fn same_word(a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.buffer.0 == b.buffer.0 && linear_eq(&a.index, &b.index) && kind_eq(&a.kind, &b.kind)
}

/// What the port names by the fact `f`, if `f` is the one about its count of closed blocks;
/// `Some(None)` where it is another, and `None` where it is one that is not looked at.
fn read_if_closed<'a>(q: &'a PortData, f: &'a AssertData) -> (r: Option<Option<RowsData<'a>>>)
    requires
        q.members.words@.len() == 1,
    ensures
        r matches Some(None) ==> !says_closed(q.den())(f.den()),
        r matches Some(Some(x)) ==> says_closed(q.den())(f.den()) && x.fine() && x.had is None
            && x.blocks is Some && x.den() == named_by_fact(q.den(), f.den()),
        r matches Some(Some(x)) ==> q.view.cells@.len() == 1 && q.view.bounds@.len() == 6,
{
    let closed = &q.members.words[0].1;
    if !check_based(closed) {
        return None;
    }
    // Another fact of three words, as that no request had fewer positions than none, is not about
    // this count.

    let shaped = match f {
        AssertData::AllHold { conclusion, .. } => conclusion.words.len() == 3 && same_word(
            &conclusion.words[2].1,
            &entry_data(closed, 0, 0),
        ),
        _ => false,
    };
    if !shaped {
        proof {
            reveal(AssertData::den);
            lemma_not_closed(q.den(), f.den());
        }
        return Some(None);
    }
    // One of the form that is past what is looked at ends the search: it could be the first.

    let x = read_by_fact(q, f)?;
    let b = x.blocks?;
    let said = closed_at_most(&x, &b);
    if check_fact_same(&said, f) {
        Some(Some(x))
    } else {
        Some(None)
    }
}

/// The first fact that says how many blocks are closed: what the port names by it. `None` where
/// there is none, or one that is not looked at.
fn read_blocks<'a>(q: &'a PortData, fs: &'a Vec<AssertData>) -> (r: Option<RowsData<'a>>)
    requires
        q.members.words@.len() == 1,
    ensures
        r matches Some(x) ==> x.fine() && x.had is None && x.blocks is Some,
        r matches Some(x) ==> (first_that(asserts_den(fs@), says_closed(q.den())) matches Some(f)
            && x.den() == named_by_fact(q.den(), f)),
        r is Some ==> q.view.cells@.len() == 1 && q.view.bounds@.len() == 6,
{
    let ghost (all, says) = (asserts_den(fs@), says_closed(q.den()));
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            i <= fs@.len() && all == asserts_den(fs@) && says == says_closed(q.den()),
            q.members.words@.len() == 1,
            forall|m: int| 0 <= m < i ==> !#[trigger] says(all[m]),
        decreases fs@.len() - i,
    {
        assert(all[i as int] == fs@[i as int].den());
        if let Some(x) = read_if_closed(q, &fs[i])? {
            proof {
                lemma_first_that(all, says, i as int);
            }
            return Some(x);
        }
        i += 1;
    }
    None
}

/// A fact whose conclusion has not three words, or another one than the count as the third, does
/// not say how many blocks are closed.
pub(super) proof fn lemma_not_closed(q: Port, f: MemAssert)
    requires
        !(f is AllHold) || f->AllHold_conclusion.words.len() != 3 || word_in(f, 2).1 != entry_of(
            q.members.words[0].1,
            0,
            0,
        ),
    ensures
        !says_closed(q)(f),
{
}

/// The first one is the one before which there is none.
pub(super) proof fn lemma_first_that(all: Seq<MemAssert>, says: spec_fn(MemAssert) -> bool, i: int)
    requires
        0 <= i < all.len() && says(all[i]) && forall|m: int|
            0 <= m < i ==> !#[trigger] says(all[m]),
    ensures
        first_that(all, says) == Some(all[i]),
    decreases all.len(),
{
    if i > 0 {
        let rest = all.drop_first();
        assert(!says(all[0]));
        assert forall|m: int| 0 <= m < i - 1 implies !#[trigger] says(rest[m]) by {
            assert(rest[m] == all[m + 1]);
        }
        assert(rest[i - 1] == all[i]);
        lemma_first_that(rest, says, i - 1);
    }
}

/// Where there is none, none is found.
pub(super) proof fn lemma_none_that(all: Seq<MemAssert>, says: spec_fn(MemAssert) -> bool)
    requires
        forall|m: int| 0 <= m < all.len() ==> !#[trigger] says(all[m]),
    ensures
        first_that(all, says) is None,
    decreases all.len(),
{
    if all.len() > 0 {
        let rest = all.drop_first();
        assert(!says(all[0]));
        assert forall|m: int| 0 <= m < rest.len() implies !#[trigger] says(rest[m]) by {
            assert(rest[m] == all[m + 1]);
        }
        lemma_none_that(rest, says);
    }
}

/// [`old_from_low`].
pub(super) fn with_old(a: AffineData, x: &RowsData<'_>, up: bool, r: u64) -> (b: AffineData)
    requires
        x.fine(),
    ensures
        b.den() == old_from_low(
            a.den(),
            x.den(),
            if up {
                1
            } else {
                -1
            },
            r as nat,
        ),
{
    let k: i64 = if up {
        1
    } else {
        -1
    };
    let b = with_word(with_word(a, k, entry_data(x.len, r, 0)), -k, entry_data(x.first, r, 1));
    with_low(with_word(b, k, entry_data(x.first, r, 0)), x, -k)
}

/// [`no_fewer`].
pub(super) fn had_at_least(x: &RowsData<'_>, w: &WordData) -> (r: AssertData)
    requires
        x.fine() && based(*w),
    ensures
        r.den() == no_fewer(x.den(), w.den()) && r is AllHold,
{
    if let Some(b) = &x.blocks {
        let c = with_old(with_word(num(b.every - 1), b.every, entry_data(w, 0, 0)), x, false, 0);
        holds_all(one_bound(x.requests), no_guards(), c)
    } else {
        of_items(x, None, with_old(with_word(num(0), 1, entry_data(w, 0, 0)), x, false, 1))
    }
}

/// [`no_more`].
pub(super) fn had_at_most(x: &RowsData<'_>, w: &WordData) -> (r: AssertData)
    requires
        x.fine() && based(*w),
    ensures
        r.den() == no_more(x.den(), w.den()) && r is AllHold,
{
    if let Some(b) = &x.blocks {
        let c = with_word(with_old(num(0), x, true, 0), -b.every, entry_data(w, 0, 0));
        holds_all(one_bound(x.requests), no_guards(), c)
    } else {
        of_items(
            x,
            Some(with_word(num(-1), 1, entry_data(w, 0, 0))),
            with_word(with_old(num(0), x, true, 1), -1, entry_data(w, 0, 0)),
        )
    }
}

/// The word of the first fact that says that a count from before the step is no fewer than that:
/// `Some(None)` where there is no such fact, `None` where there is one that is not looked at.
pub(super) fn read_had<'a>(x: &RowsData<'a>, fs: &'a Vec<AssertData>) -> (r: Option<
    Option<&'a WordData>,
>)
    requires
        x.fine(),
    ensures
        r matches Some(h) ==> (h matches Some(w) ==> based(*w)) && word_den(h) == match first_that(
            asserts_den(fs@),
            says_no_fewer(x.den()),
        ) {
            Some(f) => Some(word_in(f, 0).1),
            None => None,
        },
{
    let ghost (all, says) = (asserts_den(fs@), says_no_fewer(x.den()));
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            i <= fs@.len() && all == asserts_den(fs@) && says == says_no_fewer(x.den()) && x.fine(),
            forall|m: int| 0 <= m < i ==> !#[trigger] says(all[m]),
        decreases fs@.len() - i,
    {
        let f = &fs[i];
        proof {
            reveal(AssertData::den);
            assert(all[i as int] == f.den());
        }
        if let AssertData::AllHold { conclusion, .. } = f {
            if conclusion.words.len() >= 4 {
                let w = &conclusion.words[0].1;
                if !check_based(w) {
                    return None;
                }
                let want = had_at_least(x, w);
                proof {
                    assert(word_in(f.den(), 0).1 == w.den());
                }
                if check_fact_same(&want, f) {
                    proof {
                        lemma_first_that(all, says, i as int);
                    }
                    return Some(Some(w));
                }
            } else {
                proof {
                    lemma_not_had(x.den(), f.den());
                }
            }
        } else {
            proof {
                lemma_not_had(x.den(), f.den());
            }
        }
        i += 1;
    }
    proof {
        lemma_none_that(all, says);
    }
    Some(None)
}

/// A fact whose conclusion has fewer than four words says nothing of the count from before the
/// step.
pub(super) proof fn lemma_not_had(x: Rows, f: MemAssert)
    requires
        !(f is AllHold) || f->AllHold_conclusion.words.len() < 4,
    ensures
        !says_no_fewer(x)(f),
{
}

/// The bounds that a read names are its own, wherever the other words come from.
pub(super) proof fn lemma_named_bounds(all: Seq<MemAssert>, q: Port)
    ensures
        ({
            let x = rows_in(all, q);
            x.items == q.view.bounds[0] && x.wide == q.view.bounds[2] && x.requests
                == q.view.bounds[3]
        }),
{
    reveal(rows_in);
}

/// What port `q` names but the count from before the step.
fn read_named<'a>(q: &'a PortData, fs: &'a Vec<AssertData>) -> (r: Option<RowsData<'a>>)
    ensures
        r matches Some(x) ==> x.fine() && x.had is None && q.members.words@.len() > 0,
        r is Some ==> q.view.cells@.len() == 1 && q.view.bounds@.len() == 6,
        r matches Some(x) ==> x.den() == if q.members.words@.len() == 1 {
            match first_that(asserts_den(fs@), says_closed(q.den())) {
                Some(f) => named_by_fact(q.den(), f),
                None => named_in(q.den(), q.den().members.words[0].1, None),
            }
        } else {
            named_in(q.den(), q.den().members.words[0].1, None)
        },
{
    if q.members.words.is_empty() {
        None
    } else if q.members.words.len() == 1 {
        read_blocks(q, fs)
    } else {
        read_own_rows(q, &q.members.words[0].1)
    }
}

/// What [`rows_in`] is, from what the port names and the word of the count.
proof fn lemma_rows_in(all: Seq<MemAssert>, q: Port, x: Rows, had: Option<Word>)
    requires
        x == if q.members.words.len() == 1 {
            match first_that(all, says_closed(q)) {
                Some(f) => named_by_fact(q, f),
                None => named_in(q, q.members.words[0].1, None),
            }
        } else {
            named_in(q, q.members.words[0].1, None)
        },
        had == if x.slid is None && x.blocks is None {
            None
        } else {
            match first_that(all, says_no_fewer(x)) {
                Some(f) => Some(word_in(f, 0).1),
                None => None,
            }
        },
    ensures
        rows_in(all, q) == (Rows { had, ..x }),
{
    reveal(rows_in);
}

/// What port `q` names, of a part that asks for the facts `fs` ([`rows_in`]).
pub(super) fn read_rows<'a>(q: &'a PortData, fs: &'a Vec<AssertData>) -> (r: Option<RowsData<'a>>)
    ensures
        r matches Some(x) ==> x.den() == rows_in(asserts_den(fs@), q.den()) && x.fine(),
        r is Some ==> q.view.cells@.len() == 1 && q.view.bounds@.len() == 6,
{
    let x = read_named(q, fs)?;
    let had = if x.slid.is_none() && x.blocks.is_none() {
        None
    } else {
        read_had(&x, fs)?
    };
    proof {
        assert(q.den().members.words.len() == q.members.words@.len());
        lemma_rows_in(asserts_den(fs@), q.den(), x.den(), word_den(had));
    }
    Some(RowsData { had, ..x })
}

} // verus!
