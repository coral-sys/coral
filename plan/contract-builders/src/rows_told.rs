//! Every row of a store that a contract names is a live request's.
//!
//! A launch reads or writes the rows of a store that a table names, and it looks at the words of
//! all the requests that it was captured for. So an event that has a view of such a row is refused
//! unless a fact asked there, or before it, says that the words past the live requests are 0; no
//! launch between the two writes the table. The launch is given the table, or a list in its place
//! that the text names (`Builder::rows_by`). That list needs the same past the live requests, and
//! each word of a live request in it is a word of the same request in a table.
use crate::across::*;
use crate::buffer::*;
use crate::contract::*;
use crate::listed::*;
use crate::num::*;
#[cfg(verus_keep_ghost)]
use crate::said::Said;
use crate::store::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;
use vstd::prelude::*;

verus! {

/// Launch `event` finds its rows by the words of `list`, in place of those of `tables`.
pub struct RowsBy {
    /// The event of the launch.
    pub event: usize,
    /// The list.
    pub list: Buf,
    /// The tables that its views name.
    pub tables: Vec<Buf>,
}

impl Buf {
    /// `Store![F; rows, len]`: rows that stay from step to step. A launch reads and writes those
    /// that a table names.
    pub fn store(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Both,
                sizes@,
            ),
    {
        let r = Buf::shaped(b, name, format, Usage::Both, sizes);
        b.stores.push(BufferIx(r.ix.0));
        r
    }
}

impl Builder {
    /// The lists that stand in place of tables, which `finish` asks of the contract
    /// (`list_is_told`).
    pub closed spec fn lists(self) -> Seq<RowsBy> {
        self.rows_by@
    }

    /// Launch `l` is given `list` and none of `tables`: it finds there the rows that its views name
    /// by the tables.
    pub fn rows_by(&mut self, l: LaunchRef, list: Buf, tables: Vec<Buf>)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() == old(self).ok(),
            final(self).lists() == old(self).lists().push(RowsBy { event: l.event, list, tables }),
    {
        self.rows_by.push(RowsBy { event: l.event, list, tables });
    }
}

/// The size that the live count `p` is captured at is `n`.
spec fn is_captured(lives: Seq<LiveCount>, p: ParamIx, n: u64) -> bool {
    exists|i: int|
        0 <= i < lives.len() && (#[trigger] lives[i]).param.0 == p.0 && lives[i].size == n
}

/// The facts that event `e` asks say that every word of `t` past the live requests is 0.
#[verifier::opaque]
spec fn asks_zero(e: EventData, t: RowTable) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(asserts_den(e.int_pre@), m, args) ==> zero_past_live(m, args, t)
}

/// Event `e` or one before it asks for these facts, and no event from there to `e` writes the
/// table: they speak of the words that `e` finds in it.
spec fn asked_zero(c: ContractData, e: int, t: RowTable) -> bool {
    exists|i: int|
        0 <= i <= e && #[trigger] asks_zero(c.events@[i], t) && !written_between(
            c.events@,
            i,
            e,
            t.buffer.0,
        )
}

/// The word `w` of view `v` is one of `t`: its request is a coordinate below the live count.
spec fn names_row(v: ViewData, w: WordData, t: RowTable, lives: Seq<LiveCount>) -> bool {
    &&& is_captured(lives, t.live, t.most)
    &&& exists|d: u64|
        #![trigger v.bounds@[d as int]]
        {
            &&& d < v.bounds@.len()
            &&& v.bounds@[d as int].den() == sum_of(
                0,
                seq![(1int, Var::Param(ParamId(t.live.0 as nat)))],
            )
            &&& w.index.den() == sum_of(
                w.index.constant as int,
                seq![(t.each as int, Var::Dim(DimId(d as nat)))],
            )
            &&& t.from <= w.index.constant < t.from + t.each
            &&& w.buffer.0 == t.buffer.0
            &&& w.kind.den() == t.kind.den()
        }
}

/// Who writes the list `b` that event `e` reads: event `maker` alone, before `e`; or no event does,
/// and the host fills it.
spec fn is_made_by(c: ContractData, e: int, b: u64, maker: Option<int>) -> bool {
    match maker {
        Some(m) => 0 <= m < e && forall|i: int|
            0 <= i < c.events@.len() && i != m ==> !shown((#[trigger] c.events@[i]).writes@, b),
        None => forall|i: int|
            0 <= i < c.events@.len() ==> !shown((#[trigger] c.events@[i]).writes@, b),
    }
}

/// The facts of event `f` that hold of the list where event `e` reads it: those that its maker
/// leaves, or those that are asked of the host's.
spec fn facts_on(c: ContractData, e: int, maker: Option<int>, f: int) -> Seq<AssertData> {
    if 0 <= f < c.events@.len() && maker == Some(f) {
        c.events@[f].int_post@
    } else if 0 <= f < c.events@.len() && maker is None && f <= e {
        c.events@[f].int_pre@
    } else {
        Seq::empty()
    }
}

/// `list` is the list of `by`, `each` words for each request that the launch was captured for.
spec fn is_list(by: RowsBy, list: RowTable, lives: Seq<LiveCount>) -> bool {
    &&& list.buffer.0 == by.list.ix.0 && list.from == 0
    &&& list.each * list.most == by.list.rows.most_spec() * by.list.len.unwrap_or(1)
    &&& is_captured(lives, list.live, list.most)
}

/// A fact says that word `j` of a request in `list` is a word of the same request in `t`.
spec fn has_word_of(
    c: ContractData,
    e: int,
    maker: Option<int>,
    list: RowTable,
    t: RowTable,
    j: int,
) -> bool {
    exists|f: int| #[trigger] is_told(asserts_den(facts_on(c, e, maker, f)), list, t, j)
}

/// `t` is one of the tables that the list of `by` stands in place of.
spec fn is_table_of(by: RowsBy, t: RowTable) -> bool {
    exists|i: int| 0 <= i < by.tables@.len() && (#[trigger] by.tables@[i]).ix.0 == t.buffer.0
}

/// A fact says that word `j` of a request in `list` is a word of the same request in one of the
/// tables.
spec fn has_word(c: ContractData, by: RowsBy, maker: Option<int>, list: RowTable, j: int) -> bool {
    exists|t: RowTable|
        is_table_of(by, t) && #[trigger] has_word_of(c, by.event as int, maker, list, t, j)
}

/// Every word of `list` past the live requests is 0 where event `e` reads it, by facts of event
/// `f`; those of the tables `named` stand there.
spec fn is_zero_by(
    c: ContractData,
    e: int,
    maker: Option<int>,
    list: RowTable,
    named: Seq<RowTable>,
    f: int,
) -> bool {
    &&& forall|m: Mem, args: Args|
        #![trigger ints_hold(asserts_den(facts_on(c, e, maker, f)), m, args)]
        ints_hold(asserts_den(facts_on(c, e, maker, f)), m, args) && (forall|i: int|
            0 <= i < named.len() ==> zero_past_live(m, args, #[trigger] named[i]))
            ==> zero_past_live(m, args, list)
    &&& forall|i: int| 0 <= i < named.len() ==> asked_zero(c, f, #[trigger] named[i])
}

/// `list` holds what the launch of `by` finds its rows by.
spec fn holds_rows(
    c: ContractData,
    by: RowsBy,
    list: RowTable,
    named: Seq<RowTable>,
    maker: Option<int>,
    lives: Seq<LiveCount>,
) -> bool {
    let e = by.event as int;
    &&& is_list(by, list, lives)
    &&& is_made_by(c, e, list.buffer.0, maker)
    &&& forall|j: int| 0 <= j < list.each ==> #[trigger] has_word(c, by, maker, list, j)
    &&& exists|f: int| #[trigger] is_zero_by(c, e, maker, list, named, f)
}

/// **What a launch finds in place of tables**: the list is given to it. Each word of a live request
/// in the list is a word of the same request in one of the tables, by a fact on the list as the
/// launch reads it; and past the live requests the list is 0. A list without a word says nothing.
pub(crate) closed spec fn list_is_told(c: ContractData, by: RowsBy, lives: Seq<LiveCount>) -> bool {
    by.list.rows.most_spec() == 0 || by.event < c.events@.len() && given_to(
        c.events@[by.event as int],
        by.list.ix.0,
    ) && exists|list: RowTable, named: Seq<RowTable>, maker: Option<int>| #[trigger]
        holds_rows(c, by, list, named, maker, lives)
}

/// The text names a list for event `e` in place of the table `t`, and a word of the list is one of
/// `t`.
spec fn is_in_list(
    c: ContractData,
    e: int,
    t: RowTable,
    by: RowsBy,
    lives: Seq<LiveCount>,
) -> bool {
    by.event == e && is_table_of(by, t) && exists|list: RowTable, maker: Option<int>, j: int|
        is_list(by, list, lives) && is_made_by(c, e, list.buffer.0, maker) && 0 <= j < list.each
            && #[trigger] has_word_of(c, e, maker, list, t, j)
}

/// The launch of event `e` is given a table `g` that holds every word of `t`, request by request,
/// by facts on tables that the host fills.
spec fn is_held_by(c: ContractData, e: int, t: RowTable, g: RowTable) -> bool {
    &&& given_to(c.events@[e], g.buffer.0)
    &&& is_made_by(c, e, t.buffer.0, None) && is_made_by(c, e, g.buffer.0, None)
    &&& forall|j: int| 0 <= j < t.each ==> #[trigger] has_word_of(c, e, None, t, g, j)
}

/// The launch of event `e` finds the words of `t`: it is given the table, a list in its place, or
/// another table that a fact says to hold the same words. A table without a request has no word.
spec fn is_found(
    c: ContractData,
    e: int,
    t: RowTable,
    all: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    ||| t.most == 0
    ||| given_to(c.events@[e], t.buffer.0)
    ||| exists|i: int| 0 <= i < all.len() && is_in_list(c, e, t, #[trigger] all[i], lives)
    ||| exists|g: RowTable| #[trigger] is_held_by(c, e, t, g)
}

/// The word is one of a table that is 0 past the live requests, and the launch finds it.
spec fn word_is_live(
    c: ContractData,
    e: int,
    v: ViewData,
    w: WordData,
    by: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    exists|t: RowTable| #[trigger]
        names_row(v, w, t, lives) && asked_zero(c, e, t) && is_found(c, e, t, by, lives)
}

/// The words by which cell `x` of the view is found name live requests' rows.
spec fn cell_is_live(
    c: ContractData,
    e: int,
    v: ViewData,
    x: CellData,
    by: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    forall|w: int|
        0 <= w < x.offset.words@.len() ==> word_is_live(
            c,
            e,
            v,
            (#[trigger] x.offset.words@[w]).1,
            by,
            lives,
        )
}

/// `x` is one of `all`.
spec fn is_one_of(x: BufferIx, all: Seq<BufferIx>) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).0 == x.0
}

/// The rows that view `v` of event `e` names in the stores are live requests' rows.
spec fn view_is_live(
    c: ContractData,
    e: int,
    v: ViewData,
    stores: Seq<BufferIx>,
    by: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    forall|k: int|
        0 <= k < v.cells@.len() && is_one_of((#[trigger] v.cells@[k]).buffer, stores)
            ==> cell_is_live(c, e, v, v.cells@[k], by, lives)
}

/// So are those of all of its views.
spec fn event_is_live(
    c: ContractData,
    e: int,
    stores: Seq<BufferIx>,
    by: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    &&& forall|v: int|
        0 <= v < c.events@[e].reads@.len() ==> view_is_live(
            c,
            e,
            #[trigger] c.events@[e].reads@[v],
            stores,
            by,
            lives,
        )
    &&& forall|v: int|
        0 <= v < c.events@[e].writes@.len() ==> view_is_live(
            c,
            e,
            #[trigger] c.events@[e].writes@[v],
            stores,
            by,
            lives,
        )
}

/// **Every row of a store that the contract names is a live request's**: a word of a table names
/// it, that table is 0 past the live requests where the launch reads it, and the launch is given
/// the table or a list that holds its words.
pub(crate) closed spec fn rows_are_live(
    c: ContractData,
    stores: Seq<BufferIx>,
    by: Seq<RowsBy>,
    lives: Seq<LiveCount>,
) -> bool {
    forall|e: int|
        #![trigger c.events@[e]]
        0 <= e < c.events@.len() ==> event_is_live(c, e, stores, by, lives)
}

/// Whether `x` is one of `all`.
fn one_of(x: &BufferIx, all: &Vec<BufferIx>) -> (r: bool)
    ensures
        r == is_one_of(*x, all@),
{
    for i in 0..all.len()
        invariant
            forall|k: int| 0 <= k < i ==> (#[trigger] all@[k]).0 != x.0,
    {
        if all[i].0 == x.0 {
            return true;
        }
    }
    false
}

/// The size that the live count `p` is captured at.
fn captured(lives: &Vec<LiveCount>, p: &ParamIx) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> is_captured(lives@, *p, n),
{
    for i in 0..lives.len() {
        if lives[i].param.0 == p.0 {
            return Some(lives[i].size as u64);
        }
    }
    None
}

/// The table that the word `w` of view `v` is one of.
fn table_of(v: &ViewData, w: &WordData, lives: &Vec<LiveCount>) -> (r: Option<RowTable>)
    ensures
        r matches Some(t) ==> names_row(*v, *w, t, lives@),
{
    if w.index.terms.len() != 1 || w.index.constant < 0 {
        return None;
    }
    let (each, d) = match &w.index.terms[0] {
        (each, VarData::Dim(d)) => (*each, *d),
        _ => return None,
    };
    if each <= 0 || d as usize as u64 != d || d as usize >= v.bounds.len() {
        return None;
    }
    let to = &v.bounds[d as usize];
    if to.terms.len() != 1 {
        return None;
    }
    let live = match &to.terms[0].1 {
        VarData::Param(p) => ParamIx(p.0),
        _ => return None,
    };
    let (bound, index) = ([(1i64, VarData::Param(ParamIx(live.0)))], [(each, VarData::Dim(d))]);
    if !is_linear(to, 0, &bound) || !is_linear(&w.index, w.index.constant, &index) {
        return None;
    }
    // Of several words a request the first ones stand below `each`; one that stands further on
    // begins a part of the table.

    let from = if w.index.constant < each {
        0
    } else {
        w.index.constant as u64
    };
    let most = match captured(lives, &live) {
        Some(n) => n,
        None => return None,
    };
    let t = RowTable {
        buffer: BufferIx(w.buffer.0),
        kind: w.kind,
        from,
        live,
        each: each as u64,
        most,
    };
    proof {
        assert(terms_den(bound@) =~= seq![(1int, Var::Param(ParamId(t.live.0 as nat)))]);
        assert(terms_den(index@) =~= seq![(t.each as int, Var::Dim(DimId(d as nat)))]);
    }
    Some(t)
}

/// Whether event `e` or one before it asks that `t` is 0 past the live requests, of the words that
/// `e` finds there.
fn is_asked_zero(c: &ContractData, e: usize, t: &RowTable) -> (r: bool)
    ensures
        r ==> asked_zero(*c, e as int, *t),
{
    for i in 0..c.events.len() {
        if i <= e && says_zero_past_live(&c.events[i].int_pre, t) && !check_written_between(
            &c.events,
            i,
            e,
            t.buffer.0,
        ) {
            proof {
                assert(asks_zero(c.events@[i as int], *t)) by {
                    reveal(asks_zero);
                }
            }
            return true;
        }
    }
    false
}

/// Whether each of the tables is asked to be so.
fn are_asked_zero(c: &ContractData, e: usize, all: &Vec<RowTable>) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < all@.len() ==> asked_zero(*c, e as int, #[trigger] all@[i]),
{
    for i in 0..all.len()
        invariant
            forall|k: int| 0 <= k < i ==> asked_zero(*c, e as int, #[trigger] all@[k]),
    {
        if !is_asked_zero(c, e, &all[i]) {
            return false;
        }
    }
    true
}

/// Whether `x` is one of the buffers.
fn is_table(all: &Vec<Buf>, x: &BufferIx) -> (r: bool)
    ensures
        r ==> exists|i: int| 0 <= i < all@.len() && (#[trigger] all@[i]).ix.0 == x.0,
{
    for i in 0..all.len() {
        if all[i].ix.0 == x.0 {
            return true;
        }
    }
    false
}

/// The one launch before `e` that writes the list, or none: then the host fills it.
fn maker_of(c: &ContractData, e: usize, list: &BufferIx) -> (r: Result<Option<usize>, WhyNot>)
    ensures
        r matches Ok(maker) ==> is_made_by(*c, e as int, list.0, place(maker)),
{
    let mut maker = None::<usize>;
    for i in 0..c.events.len()
        invariant
            maker matches Some(m) ==> m < e,
            forall|k: int|
                0 <= k < i && Some(k) != place(maker) ==> !shown(
                    (#[trigger] c.events@[k]).writes@,
                    list.0,
                ),
    {
        if shows(&c.events[i].writes, list.0) {
            if maker.is_some() || i >= e {
                return Err(
                    "a list by which a launch finds its rows is written once, before that launch",
                );
            }
            maker = Some(i);
        }
    }
    Ok(maker)
}

/// The number of an event.
spec fn place(maker: Option<usize>) -> Option<int> {
    match maker {
        Some(m) => Some(m as int),
        None => None,
    }
}

/// The facts of event `f` that hold of a list where launch `e` reads it.
fn facts_on_list(c: &ContractData, e: usize, maker: Option<usize>, f: usize) -> (r: Option<
    &Vec<AssertData>,
>)
    ensures
        r matches Some(all) ==> all@ == facts_on(*c, e as int, place(maker), f as int),
{
    if f >= c.events.len() {
        return None;
    }
    match maker {
        Some(m) => if f == m {
            Some(&c.events[f].int_post)
        } else {
            None
        },
        None => if f <= e {
            Some(&c.events[f].int_pre)
        } else {
            None
        },
    }
}

/// Whether a fact says that word `j` of a request in `list` is a word of the same request in `t`.
fn is_word_of(
    c: &ContractData,
    e: usize,
    maker: Option<usize>,
    list: &RowTable,
    t: &RowTable,
    j: u64,
) -> (r: bool)
    ensures
        r ==> has_word_of(*c, e as int, place(maker), *list, *t, j as int),
{
    for f in 0..c.events.len() {
        if let Some(all) = facts_on_list(c, e, maker, f) {
            if tells(all, list, t, j) {
                assert(is_told(
                    asserts_den(facts_on(*c, e as int, place(maker), f as int)),
                    *list,
                    *t,
                    j as int,
                ));
                return true;
            }
        }
    }
    false
}

/// The list of `by` as a table of rows, for the requests of the tables `named`.
fn list_of(by: &RowsBy, named: &Vec<RowTable>, lives: &Vec<LiveCount>) -> (r: Result<
    RowTable,
    WhyNot,
>)
    ensures
        r matches Ok(list) ==> is_list(*by, list, lives@),
{
    if named.len() == 0 {
        return Err(
            "a launch finds rows by a list, and none of its views names a row by the tables",
        );
    }
    let list = &by.list;
    let Some(kind) = &list.format.word else {
        return Err("a list holds whole numbers");
    };
    let live = ParamIx(named[0].live.0);
    let words = list.rows.most().checked_mul(list.len.unwrap_or(1));
    if let (Some(most), Some(words)) = (captured(lives, &live), words) {
        let words = words as u64;
        if most != 0 && words % most == 0 {
            let each = words / most;
            proof {
                lemma_fundamental_div_mod(words as int, most as int);
                lemma_mul_is_commutative(most as int, each as int);
            }
            return Ok(
                RowTable { buffer: BufferIx(list.ix.0), kind: *kind, from: 0, live, each, most },
            );
        }
    }
    Err("a list has as many words for each request that the launch was captured for")
}

/// The place in `named` of a table of `by` of which word `j` of a request in the list is a word.
fn told_by(
    c: &ContractData,
    by: &RowsBy,
    maker: Option<usize>,
    list: &RowTable,
    named: &Vec<RowTable>,
    j: u64,
) -> (r: bool)
    ensures
        r ==> has_word(*c, *by, place(maker), *list, j as int),
{
    for i in 0..named.len() {
        if is_table(&by.tables, &named[i].buffer) && is_word_of(
            c,
            by.event,
            maker,
            list,
            &named[i],
            j,
        ) {
            assert(is_table_of(*by, named@[i as int]));
            return true;
        }
    }
    false
}

/// The event whose facts say that the list is 0 past the live requests.
fn zero_by(
    c: &ContractData,
    e: usize,
    maker: Option<usize>,
    list: &RowTable,
    named: &Vec<RowTable>,
) -> (r: bool)
    ensures
        r ==> exists|f: int, of: Seq<RowTable>| #[trigger]
            is_zero_by(*c, e as int, place(maker), *list, of, f),
{
    for f in 0..c.events.len() {
        if let Some(all) = facts_on_list(c, e, maker, f) {
            if says_zero_past_live(all, list) {
                assert(is_zero_by(*c, e as int, place(maker), *list, Seq::empty(), f as int));
                return true;
            }
            if says_list_follows(all, list, named) && are_asked_zero(c, f, named) {
                assert(is_zero_by(*c, e as int, place(maker), *list, named@, f as int));
                return true;
            }
        }
    }
    false
}

/// The tables by which the list is 0 past the live requests, and the event that says it.
proof fn zero_by_these(c: ContractData, e: int, maker: Option<int>, list: RowTable) -> (r: (
    Seq<RowTable>,
    int,
))
    requires
        exists|f: int, of: Seq<RowTable>| #[trigger] is_zero_by(c, e, maker, list, of, f),
    ensures
        is_zero_by(c, e, maker, list, r.0, r.1),
{
    let (f, of) = choose|f: int, of: Seq<RowTable>| #[trigger] is_zero_by(c, e, maker, list, of, f);
    (of, f)
}

/// Why the rows of a list that launch `by.event` is given in place of the tables may be no live
/// requests'.
fn list_refused(c: &ContractData, by: &RowsBy, lives: &Vec<LiveCount>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> list_is_told(*c, *by, lives@),
{
    let e = by.event;
    if e >= c.events.len() {
        return Some("the contract has no such launch");
    }
    // Captured for no request the list has no word, and no launch is given a pointer to it.

    if by.list.rows.most() == 0 {
        return None;
    }
    if !gives(&c.events[e], by.list.ix.0) {
        return Some("the launch finds its rows by a list that it is not given");
    }
    for i in 0..by.tables.len()
        invariant
            e < c.events@.len(),
    {
        let t = by.tables[i].ix.0;
        if gives(&c.events[e], t) {
            return Some("the launch is given the table itself, so it needs no list in its place");
        }
        if check_written_between(&c.events, 0, c.events.len(), t) {
            return Some("a table that a list stands in place of is written");
        }
    }
    let maker = match maker_of(c, e, &by.list.ix) {
        Ok(maker) => maker,
        Err(why) => return Some(why),
    };
    for i in 0..by.tables.len() {
        if !is_tied(c, e, maker, by.list.ix.0, by.tables[i].ix.0) {
            return Some(
                "no fact says where a list holds the words of a table that it stands in place of",
            );
        }
    }
    let named = rows_named(&c.events[e], Some(&by.tables), lives);
    let list = match list_of(by, &named, lives) {
        Ok(list) => list,
        Err(why) => return Some(why),
    };
    let mut j = 0;
    while j < list.each
        invariant
            j <= list.each,
            e == by.event,
            forall|k: int| 0 <= k < j ==> #[trigger] has_word(*c, *by, place(maker), list, k),
        decreases list.each - j,
    {
        if !told_by(c, by, maker, &list, &named, j) {
            return Some(
                "no fact says of a word of a list which word of the same request in a table it is: `list[r * W + j] == table[r * V + i]`, `W` the words of a request in the list",
            );
        }
        j += 1;
    }
    if !zero_by(c, e, maker, &list, &named) {
        return Some(
            "no fact says what each word of a list past the live requests is: 0, or a word of the same request in a table, over all requests of the capture",
        );
    }
    proof {
        let (of, f) = zero_by_these(*c, e as int, place(maker), list);
        assert(holds_rows(*c, *by, list, of, place(maker), lives@));
    }
    None
}

/// Whether the text names a list for launch `e` in place of the table `t`, and a word of the list
/// is one of `t`.
fn is_listed(c: &ContractData, e: usize, t: &RowTable, by: &RowsBy, lives: &Vec<LiveCount>) -> (r:
    bool)
    ensures
        r ==> is_in_list(*c, e as int, *t, *by, lives@),
{
    if by.event != e || e >= c.events.len() || !is_table(&by.tables, &t.buffer) {
        return false;
    }
    let Ok(maker) = maker_of(c, e, &by.list.ix) else {
        return false;
    };
    let named = rows_named(&c.events[e], Some(&by.tables), lives);
    let Ok(list) = list_of(by, &named, lives) else {
        return false;
    };
    assert(is_table_of(*by, *t));
    let mut j = 0;
    while j < list.each
        invariant
            j <= list.each,
            is_table_of(*by, *t),
            by.event == e,
            is_list(*by, list, lives@),
            is_made_by(*c, e as int, list.buffer.0, place(maker)),
        decreases list.each - j,
    {
        if is_word_of(c, e, maker, &list, t, j) {
            return true;
        }
        j += 1;
    }
    false
}

/// Whether launch `e` is given `g`, and facts say that it holds every word of `t`.
fn holds_words(c: &ContractData, e: usize, t: &RowTable, g: &RowTable) -> (r: bool)
    requires
        e < c.events@.len(),
    ensures
        r ==> is_held_by(*c, e as int, *t, *g),
{
    if !gives(&c.events[e], g.buffer.0) || !matches!(maker_of(c, e, &t.buffer), Ok(None))
        || !matches!(
        maker_of(c, e, &g.buffer),
        Ok(None)
    ) {
        return false;
    }
    let mut j = 0;
    while j < t.each
        invariant
            j <= t.each,
            forall|k: int| 0 <= k < j ==> #[trigger] has_word_of(*c, e as int, None, *t, *g, k),
        decreases t.each - j,
    {
        if !is_word_of(c, e, None, t, g, j) {
            return false;
        }
        j += 1;
    }
    true
}

/// Whether launch `e` finds the words of `t`.
fn finds(c: &ContractData, e: usize, t: &RowTable, all: &Vec<RowsBy>, lives: &Vec<LiveCount>) -> (r:
    bool)
    requires
        e < c.events@.len(),
    ensures
        r ==> is_found(*c, e as int, *t, all@, lives@),
{
    if t.most == 0 || gives(&c.events[e], t.buffer.0) {
        return true;
    }
    for i in 0..all.len() {
        if is_listed(c, e, t, &all[i], lives) {
            return true;
        }
    }
    let named = rows_named(&c.events[e], None, lives);
    for i in 0..named.len()
        invariant
            e < c.events@.len(),
    {
        if holds_words(c, e, t, &named[i]) {
            return true;
        }
    }
    false
}

/// Why a word by which cell `x` of view `v` is found may name a row that is no live request's.
fn cell_refused(
    c: &ContractData,
    e: usize,
    v: &ViewData,
    x: &CellData,
    by: &Vec<RowsBy>,
    lives: &Vec<LiveCount>,
) -> (r: Option<WhyNot>)
    requires
        e < c.events@.len(),
    ensures
        r is None ==> cell_is_live(*c, e as int, *v, *x, by@, lives@),
{
    for w in 0..x.offset.words.len()
        invariant
            e < c.events@.len(),
            forall|j: int|
                0 <= j < w ==> word_is_live(
                    *c,
                    e as int,
                    *v,
                    (#[trigger] x.offset.words@[j]).1,
                    by@,
                    lives@,
                ),
    {
        let Some(t) = table_of(v, &x.offset.words[w].1, lives) else {
            return Some(
                "a view names a row of a store by no word of a table with a row for each live request",
            );
        };
        if !is_asked_zero(c, e, &t) {
            return Some(
                "no fact at this launch, or before it, says that the words past the live requests that name rows of a store are 0",
            );
        }
        if !finds(c, e, &t, by, lives) {
            return Some(
                "a launch is given no word that names a row of its store: neither the table of its view, nor a list that the text names in its place (`rows_by`), nor a table that a fact says to hold the same rows",
            );
        }
        proof {
            assert(names_row(*v, x.offset.words@[w as int].1, t, lives@));
        }
    }
    None
}

/// Why a row that a view of `all` names in a store may be no live request's.
fn views_refused(
    c: &ContractData,
    e: usize,
    all: &Vec<ViewData>,
    stores: &Vec<BufferIx>,
    by: &Vec<RowsBy>,
    lives: &Vec<LiveCount>,
) -> (r: Option<WhyNot>)
    requires
        e < c.events@.len(),
    ensures
        r is None ==> forall|v: int|
            0 <= v < all@.len() ==> view_is_live(
                *c,
                e as int,
                #[trigger] all@[v],
                stores@,
                by@,
                lives@,
            ),
{
    for v in 0..all.len()
        invariant
            e < c.events@.len(),
            forall|j: int|
                0 <= j < v ==> view_is_live(*c, e as int, #[trigger] all@[j], stores@, by@, lives@),
    {
        let why = view_refused(c, e, &all[v], stores, by, lives);
        if why.is_some() {
            return why;
        }
    }
    None
}

/// The same of view `v` alone.
fn view_refused(
    c: &ContractData,
    e: usize,
    v: &ViewData,
    stores: &Vec<BufferIx>,
    by: &Vec<RowsBy>,
    lives: &Vec<LiveCount>,
) -> (r: Option<WhyNot>)
    requires
        e < c.events@.len(),
    ensures
        r is None ==> view_is_live(*c, e as int, *v, stores@, by@, lives@),
{
    for k in 0..v.cells.len()
        invariant
            e < c.events@.len(),
            forall|j: int|
                0 <= j < k && is_one_of((#[trigger] v.cells@[j]).buffer, stores@) ==> cell_is_live(
                    *c,
                    e as int,
                    *v,
                    v.cells@[j],
                    by@,
                    lives@,
                ),
    {
        if one_of(&v.cells[k].buffer, stores) {
            let why = cell_refused(c, e, v, &v.cells[k], by, lives);
            if why.is_some() {
                return why;
            }
        }
    }
    None
}

/// Whether a fact on the list where launch `e` reads it speaks of the table too.
fn is_tied(c: &ContractData, e: usize, maker: Option<usize>, list: u64, table: u64) -> bool {
    for f in 0..c.events.len() {
        if let Some(all) = facts_on_list(c, e, maker, f) {
            for i in 0..all.len() {
                if let Some(of) = buffers_of(&all[i]) {
                    if has_number(&of, list) && has_number(&of, table) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Whether `n` is one of `all`.
fn has_number(all: &Vec<u64>, n: u64) -> bool {
    for i in 0..all.len() {
        if all[i] == n {
            return true;
        }
    }
    false
}

/// The tables among `tables`, or all without a list of them, by which a view of event `e` names a
/// row, each as the rows are named by it.
fn rows_named(e: &EventData, tables: Option<&Vec<Buf>>, lives: &Vec<LiveCount>) -> Vec<RowTable> {
    let mut r: Vec<RowTable> = Vec::new();
    for v in 0..e.reads.len() {
        add_view(&e.reads[v], tables, lives, &mut r);
    }
    for v in 0..e.writes.len() {
        add_view(&e.writes[v], tables, lives, &mut r);
    }
    r
}

/// Adds those of view `v` that `r` has not.
fn add_view(
    v: &ViewData,
    tables: Option<&Vec<Buf>>,
    lives: &Vec<LiveCount>,
    r: &mut Vec<RowTable>,
) {
    for k in 0..v.cells.len() {
        add_named(v, &v.cells[k].offset, tables, lives, r);
    }
}

/// Adds those that the offset `at` of a cell of view `v` reads.
fn add_named(
    v: &ViewData,
    at: &AffineData,
    tables: Option<&Vec<Buf>>,
    lives: &Vec<LiveCount>,
    r: &mut Vec<RowTable>,
) {
    for w in 0..at.words.len() {
        let asked = match tables {
            Some(all) => is_table(all, &at.words[w].1.buffer),
            None => true,
        };
        if asked {
            if let Some(t) = table_of(v, &at.words[w].1, lives) {
                if !has_table(r, &t) {
                    r.push(t);
                }
            }
        }
    }
}

/// Whether `t` is one of them.
fn has_table(all: &Vec<RowTable>, t: &RowTable) -> bool {
    for i in 0..all.len() {
        if all[i].buffer.0 == t.buffer.0 && all[i].from == t.from && all[i].each == t.each {
            return true;
        }
    }
    false
}

/// One of the cells is of buffer `b`.
pub(crate) open spec fn cells_have(all: Seq<CellData>, b: u64) -> bool {
    exists|j: int| 0 <= j < all.len() && (#[trigger] all[j]).buffer.0 == b
}

/// Whether one of the cells is of `x`.
pub(crate) fn has_cell(all: &Vec<CellData>, x: &BufferIx) -> (r: bool)
    ensures
        r == cells_have(all@, x.0),
{
    for k in 0..all.len()
        invariant
            forall|j: int| 0 <= j < k ==> (#[trigger] all@[j]).buffer.0 != x.0,
    {
        if all[k].buffer.0 == x.0 {
            return true;
        }
    }
    false
}

/// Why a row of a store that the contract names may be no live request's.
pub(crate) fn refuses(
    c: &ContractData,
    stores: &Vec<BufferIx>,
    lives: &Vec<LiveCount>,
    by: &Vec<RowsBy>,
) -> (r: Option<WhyNot>)
    ensures
        r is None ==> rows_are_live(*c, stores@, by@, lives@) && forall|i: int|
            0 <= i < by@.len() ==> list_is_told(*c, #[trigger] by@[i], lives@),
{
    for i in 0..by.len()
        invariant
            forall|k: int| 0 <= k < i ==> list_is_told(*c, #[trigger] by@[k], lives@),
    {
        let why = list_refused(c, &by[i], lives);
        if why.is_some() {
            return why;
        }
    }
    for e in 0..c.events.len()
        invariant
            forall|k: int| 0 <= k < by@.len() ==> list_is_told(*c, #[trigger] by@[k], lives@),
            forall|f: int|
                #![trigger c.events@[f]]
                0 <= f < e ==> event_is_live(*c, f, stores@, by@, lives@),
    {
        let why = views_refused(c, e, &c.events[e].reads, stores, by, lives);
        if why.is_some() {
            return why;
        }
        let why = views_refused(c, e, &c.events[e].writes, stores, by, lives);
        if why.is_some() {
            return why;
        }
    }
    None
}

} // verus!
