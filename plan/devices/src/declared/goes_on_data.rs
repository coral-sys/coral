//! **What the rule of `goes_on` builds its forms of**: the terms, the words of a read as data
//! ([`RowsData`]), and the facts about them.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_product_up_to;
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

// ---------------------------------------------------------------- Terms, built
pub(super) fn copy_var(x: &VarData) -> (r: VarData)
    ensures
        r.den() == x.den(),
{
    match x {
        VarData::Dim(d) => VarData::Dim(*d),
        VarData::Param(p) => VarData::Param(*p),
        VarData::ItemDiv(m) => VarData::ItemDiv(*m),
        VarData::ItemMod(m) => VarData::ItemMod(*m),
    }
}

/// [`number`].
pub(super) fn num(c: i64) -> (r: AffineData)
    ensures
        r.den() == number(c as int),
{
    let r = AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        let (d, n) = (r.den(), number(c as int));
        assert(d.linear.terms =~= n.linear.terms);
        assert(d.linear.stride_terms =~= n.linear.stride_terms);
        assert(d.words =~= n.words);
    }
    r
}

/// [`and_var`].
pub(super) fn with_var(a: AffineData, k: i64, x: &VarData) -> (r: AffineData)
    ensures
        r.den() == and_var(a.den(), k as int, x.den()),
{
    let mut r = a;
    let ghost was = r.den();
    r.linear.terms.push((k, copy_var(x)));
    assert(r.den().linear.terms =~= was.linear.terms.push((k as int, x.den())));
    r
}

/// [`and_dim`].
pub(super) fn with_dim(a: AffineData, k: i64, d: u64) -> (r: AffineData)
    ensures
        r.den() == and_dim(a.den(), k as int, d as nat),
{
    with_var(a, k, &VarData::Dim(d))
}

/// [`and_word`].
pub(super) fn with_word(a: AffineData, k: i64, w: WordData) -> (r: AffineData)
    ensures
        r.den() == and_word(a.den(), k as int, w.den()),
{
    let mut r = a;
    let ghost was = r.den();
    r.words.push((k, w));
    assert(r.den().words =~= was.words.push((k as int, w.den())));
    r
}

/// The largest page, row of a table and place of a table in its buffer that are looked at.
pub(super) const MOST: i64 = 0x7fff_ffff;

/// The table of which `w` is an entry begins at a place that is looked at.
pub(super) open spec fn based(w: WordData) -> bool {
    0 <= w.index.constant <= MOST
}

pub(super) fn check_based(w: &WordData) -> (r: bool)
    ensures
        r == based(*w),
{
    0 <= w.index.constant && w.index.constant <= MOST
}

/// [`entry_of`].
pub(super) fn entry_data(w: &WordData, d: u64, more: i64) -> (r: WordData)
    requires
        based(*w) && 0 <= more <= 1,
    ensures
        r.den() == entry_of(w.den(), d as nat, more as int),
{
    WordData {
        buffer: w.buffer,
        index: with_dim(num(w.index.constant + more), 1, d).linear,
        kind: w.kind,
    }
}

/// [`page_of`].
pub(super) fn page_entry(w: &WordData, row: i64, r: u64, p: u64) -> (x: WordData)
    ensures
        x.den() == page_of(w.den(), row as int, r as nat, p as nat),
{
    WordData {
        buffer: w.buffer,
        index: with_dim(with_dim(num(w.index.constant), row, r), 1, p).linear,
        kind: w.kind,
    }
}

#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal")]
pub(super) fn one<T>(x: T) -> (r: Vec<T>)
    ensures
        r@ == seq![x],
{
    let mut r = Vec::new();
    r.push(x);
    assert(r@ =~= seq![x]);
    r
}

pub(super) fn then<T>(xs: Vec<T>, x: T) -> (r: Vec<T>)
    ensures
        r@ == xs@.push(x),
{
    let mut r = xs;
    r.push(x);
    r
}

pub(super) fn copy_linear(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && terms@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] terms@[j]).0 == l.terms@[j].0 && terms@[j].1.den()
                    == l.terms@[j].1.den(),
        decreases l.terms@.len() - i,
    {
        terms.push((l.terms[i].0, copy_var(&l.terms[i].1)));
        i += 1;
    }
    let mut stride_terms: Vec<(u64, u64)> = Vec::new();
    i = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms@.len() && stride_terms@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] stride_terms@[j] == l.stride_terms@[j],
        decreases l.stride_terms@.len() - i,
    {
        stride_terms.push(l.stride_terms[i]);
        i += 1;
    }
    let r = LinearData { constant: l.constant, terms, stride_terms };
    assert(r.den().terms =~= l.den().terms);
    assert(r.den().stride_terms =~= l.den().stride_terms);
    r
}

// ---------------------------------------------------------------- What a port names
/// [`Slid`], as data.
#[derive(Clone, Copy)]
pub(super) struct SlidData<'a> {
    pub(super) low: &'a WordData,
    pub(super) first: &'a WordData,
    pub(super) listed: &'a WordData,
    pub(super) window: i64,
}

impl SlidData<'_> {
    /// Its numbers are in the range that is looked at.
    pub(super) open spec fn fine(self) -> bool {
        &&& based(*self.low) && based(*self.first) && based(*self.listed)
        &&& 0 < self.window <= MOST
    }

    pub(super) open spec fn den(self) -> Slid {
        Slid {
            low: self.low.den(),
            first: self.first.den(),
            listed: self.listed.den(),
            window: self.window as int,
        }
    }
}

/// [`Blocks`], as data.
#[derive(Clone, Copy)]
pub(super) struct BlocksData<'a> {
    pub(super) every: i64,
    pub(super) closed: &'a WordData,
}

impl BlocksData<'_> {
    pub(super) open spec fn fine(self) -> bool {
        2 <= self.every <= MOST && based(*self.closed)
    }

    pub(super) open spec fn den(self) -> Blocks {
        Blocks { every: self.every as int, closed: self.closed.den() }
    }
}

pub(super) open spec fn blocks_den(b: Option<BlocksData<'_>>) -> Option<Blocks> {
    match b {
        Some(b) => Some(b.den()),
        None => None,
    }
}

pub(super) open spec fn word_den(w: Option<&WordData>) -> Option<Word> {
    match w {
        Some(w) => Some(w.den()),
        None => None,
    }
}

/// [`Rows`], as data.
#[derive(Clone, Copy)]
pub(super) struct RowsData<'a> {
    pub(super) first: &'a WordData,
    pub(super) len: &'a WordData,
    pub(super) table: &'a WordData,
    pub(super) items: &'a LinearData,
    pub(super) requests: &'a LinearData,
    pub(super) wide: &'a LinearData,
    pub(super) page: i64,
    pub(super) each: i64,
    pub(super) row: i64,
    pub(super) page_bytes: i64,
    pub(super) row_bytes: i64,
    pub(super) at: i64,
    pub(super) step: i64,
    pub(super) slid: Option<SlidData<'a>>,
    pub(super) blocks: Option<BlocksData<'a>>,
    pub(super) had: Option<&'a WordData>,
}

impl RowsData<'_> {
    /// Its numbers are in the range that is looked at.
    pub(super) open spec fn fine(self) -> bool {
        &&& 0 < self.page <= MOST && 0 < self.each <= self.page && 0 < self.row <= MOST
        &&& based(*self.first) && based(*self.len) && based(*self.table)
        &&& self.slid matches Some(s) ==> s.fine()
        &&& self.blocks matches Some(b) ==> b.fine() && self.page == b.every * self.each
        &&& self.blocks is None ==> self.page == self.each
        &&& self.had matches Some(w) ==> based(*w)
    }

    pub(super) open spec fn den(self) -> Rows {
        Rows {
            first: self.first.den(),
            len: self.len.den(),
            table: self.table.den(),
            items: self.items.den(),
            requests: self.requests.den(),
            wide: self.wide.den(),
            page: self.page as int,
            each: self.each as int,
            row: self.row as int,
            page_bytes: self.page_bytes as int,
            row_bytes: self.row_bytes as int,
            at: self.at as int,
            step: self.step as int,
            slid: slid_den(self.slid),
            blocks: blocks_den(self.blocks),
            had: word_den(self.had),
        }
    }
}

/// [`from_first`].
pub(super) fn after_first(x: &RowsData<'_>, t: u64, r: u64) -> (a: AffineData)
    requires
        x.fine(),
    ensures
        a.den() == from_first(x.den(), t as nat, r as nat),
{
    with_word(with_dim(num(0), 1, t), -1, entry_data(x.first, r, 0))
}

/// [`to_last`].
pub(super) fn ahead_of_last(x: &RowsData<'_>, t: u64, r: u64) -> (a: AffineData)
    requires
        x.fine(),
    ensures
        a.den() == to_last(x.den(), t as nat, r as nat),
{
    with_dim(with_word(num(-1), 1, entry_data(x.first, r, 1)), -1, t)
}

/// [`and_behind`].
pub(super) fn with_behind(a: AffineData, x: &RowsData<'_>, r: u64) -> (b: AffineData)
    requires
        x.fine(),
    ensures
        b.den() == and_behind(a.den(), x.den(), r as nat),
{
    with_word(with_word(a, 1, entry_data(x.len, r, 0)), -1, entry_data(x.first, r, 1))
}

/// [`and_before`].
pub(super) fn with_before(a: AffineData, x: &RowsData<'_>, r: u64) -> (b: AffineData)
    requires
        x.fine(),
    ensures
        b.den() == and_before(a.den(), x.den(), r as nat),
{
    with_word(with_behind(a, x, r), 1, entry_data(x.first, r, 0))
}

/// [`and_low`].
pub(super) fn with_low(a: AffineData, x: &RowsData<'_>, k: i64) -> (b: AffineData)
    requires
        x.fine(),
    ensures
        b.den() == and_low(a.den(), x.den(), k as int),
{
    match &x.slid {
        Some(s) => with_word(a, k, entry_data(s.low, 0, 0)),
        None => a,
    }
}

/// [`and_gone`].
pub(super) fn with_gone(a: AffineData, x: &RowsData<'_>, k: i64, r: u64) -> (b: AffineData)
    requires
        x.fine(),
    ensures
        b.den() == and_gone(a.den(), x.den(), k as int, r as nat),
{
    match &x.slid {
        Some(s) => with_word(a, k, entry_data(s.first, r, 0)),
        None => a,
    }
}

/// [`most_read`].
pub(super) fn reach_of(x: &RowsData<'_>) -> (r: i64)
    requires
        x.fine(),
    ensures
        r as int == most_read(x.den()),
{
    match &x.slid {
        Some(s) => s.window,
        None => {
            proof {
                lemma_product_up_to(x.each as int, x.row as int, MOST as int, MOST as int);
            }
            x.each * x.row
        },
    }
}

/// [`on_list`], behind the guards `gs`.
pub(super) fn with_list(gs: Vec<AffineData>, x: &RowsData<'_>) -> (r: Vec<AffineData>)
    requires
        x.fine(),
    ensures
        affines_den(r@) == affines_den(gs@) + on_list(x.den()),
{
    let ghost was = affines_den(gs@);
    match &x.slid {
        Some(s) => {
            let listed = with_word(
                with_dim(with_dim(num(-1), -x.page, 4), -1, 5),
                1,
                entry_data(s.listed, 3, 0),
            );
            let r = then(gs, listed);
            assert(affines_den(r@) =~= was + on_list(x.den()));
            r
        },
        None => {
            assert(was + on_list(x.den()) =~= was);
            gs
        },
    }
}

pub(super) open spec fn slid_den(s: Option<SlidData<'_>>) -> Option<Slid> {
    match s {
        Some(s) => Some(s.den()),
        None => None,
    }
}

/// [`slot_at`].
pub(super) fn slot_of(slots: &WordData) -> (r: AffineData)
    requires
        based(*slots),
    ensures
        r.den() == slot_at(slots.den()),
{
    with_word(num(0), 1, entry_data(slots, 0, 0))
}

// ---------------------------------------------------------------- Facts, built
/// [`all_hold`].
pub(super) fn holds_all(
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    conclusion: AffineData,
) -> (r: AssertData)
    ensures
        r.den() == all_hold(linears_den(bounds@), affines_den(guards@), conclusion.den()),
        r is AllHold,
{
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@).len() == bounds@.len());
    }
    AssertData::AllHold { rank: bounds.len() as u64, bounds, guards, conclusion }
}

pub(super) fn no_guards() -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == Seq::<Affine>::empty(),
{
    let r = Vec::new();
    assert(affines_den(r@) =~= Seq::<Affine>::empty());
    r
}

pub(super) fn one_bound(l: &LinearData) -> (r: Vec<LinearData>)
    ensures
        linears_den(r@) == seq![l.den()],
{
    let r = one(copy_linear(l));
    assert(linears_den(r@) =~= seq![l.den()]);
    r
}

pub(super) open spec fn more_den(more: Option<AffineData>) -> Seq<Affine> {
    match more {
        Some(g) => seq![g.den()],
        None => Seq::empty(),
    }
}

/// [`for_items`], where one more guard holds or none.
pub(super) fn of_items(x: &RowsData<'_>, more: Option<AffineData>, conclusion: AffineData) -> (r:
    AssertData)
    requires
        x.fine(),
    ensures
        r.den() == for_items(x.den(), more_den(more), conclusion.den()),
        r is AllHold,
{
    let ghost want = more_den(more);
    let bounds = then(one(copy_linear(x.items)), copy_linear(x.requests));
    let own = then(one(after_first(x, 0, 1)), ahead_of_last(x, 0, 1));
    let guards = match more {
        Some(g) => then(own, g),
        None => own,
    };
    proof {
        let y = x.den();
        assert(linears_den(bounds@) =~= seq![y.items, y.requests]);
        assert(affines_den(guards@) =~= seq![from_first(y, 0, 1), to_last(y, 0, 1)] + want);
    }
    holds_all(bounds, guards, conclusion)
}

} // verus!
