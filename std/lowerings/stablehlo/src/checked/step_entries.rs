//! **The tables of a request's entries, as a program has them and as its contract speaks of them**
//! (`find_step_tables`): the pages that the entries of each request lie on, the first row of each
//! request, and how many blocks are closed at each row. Each is an argument of the program, or the
//! first rows of one. What only the contract's facts name stands beside them: how long the requests
//! are, and how many blocks each had closed before the step.
//!
//! **The program's own starts name the request of each row** (`lemma_rows_named`), and by the facts
//! it is the one that a port over the entries speaks of.
#[cfg(verus_keep_ghost)]
use super::attended::{
    is_array,
    node::{lemma_request_below, request_of},
    step::rows_stand,
    tables::{lemma_has_request, lemma_rise, lemma_row_ends},
};
use super::asked::No;
use super::bytes::named::Lies;
use super::entries::{
    asked::{check_entries_asked, AskedBeside},
    beside::beside_of,
    EntriesSeen,
};
#[cfg(verus_keep_ghost)]
use super::entries::asked::{all_stand, as_step, has_room};
use super::entries_kept::by_coordinate;
use super::first_rows::find_first_rows;
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::pool::{check_numbers, facts::SlotWords, flat::is_param};
#[cfg(verus_keep_ghost)]
use super::pool::{
    flat::{lemma_param, param_sum},
    numbers_fit,
};
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, wire::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    entries_shown::*,
    pages_shown::*,
    paged_port::*,
    rows_stand::{line_of_i32, starts_rise},
};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::*, memory::*},
    model::eval::CodecId,
};
use coral_plan_schema::data::OperandWire;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is named
/// The sizes and the values that a note names of the tables of a step's entries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntriesNamed {
    /// Rows of the step.
    pub rows: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that are listed of a request.
    pub listed: u64,
    /// Pages of the pool.
    pub pages: u64,
    /// Entries of a page.
    pub page: u64,
    /// Positions of a block.
    pub block: u64,
    /// The pages of each request's entries.
    pub lists: Val,
    /// The first row of each request, and behind the last one's how many rows there are.
    pub starts: Val,
}

impl EntriesNamed {
    /// The module has the values, each of its type.
    pub(crate) open spec fn typed(self, b: ModuleValues) -> bool {
        &&& b.has(self.lists) && b.has(self.starts) && self.requests < u64::MAX
        &&& b.ty(self.lists) == (Ty {
            element: Element::I32,
            shape: seq![self.requests, self.listed],
        })
        &&& b.ty(self.starts) == line_of_i32((self.requests + 1) as u64)
    }

    /// The request of each row, by the program's own starts on chip `c`.
    pub(crate) open spec fn who(self, b: ModuleValues, c: int) -> RequestOf {
        request_of((b.m)(self.starts), c, self.requests as int)
    }
}

/// The tables where the launch has them, and what stands beside them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TablesFound {
    /// The tables.
    pub t: EntriesSeen,
    /// And what only the facts name.
    pub beside: AskedBeside,
}

impl TablesFound {
    /// The sizes are the note's.
    pub(crate) open spec fn sized(self, n: EntriesNamed) -> bool {
        let t = self.t;
        &&& t.requests == n.requests && t.listed == n.listed && t.pages == n.pages
        &&& t.page == n.page
        &&& t.table.element is I32 && t.closed.element is I32 && t.starts.element is I32
        &&& n.rows <= i32::MAX && 0 < n.requests <= i32::MAX
        &&& 0 < self.beside.block && t.page * self.beside.block <= u64::MAX
    }

    /// The program's lists and starts are the launch's tables.
    pub(crate) open spec fn there(
        self,
        n: EntriesNamed,
        f: ModuleValues,
        u: Lowered,
        c: int,
    ) -> bool {
        &&& is_array(u, (f.m)(n.lists), self.t.table, c, f.ty(n.lists).shape)
        &&& is_array(u, (f.m)(n.starts), self.t.starts, c, f.ty(n.starts).shape)
    }

    /// What the facts give in each launch.
    pub(crate) open spec fn said(self, facts: Seq<MemAssert>, n: EntriesNamed) -> bool {
        let (t, s) = (self.t, as_step(self.t, self.beside));
        forall|m: Mem, args: Args| #[trigger]
            ints_hold(facts, m, args) ==> {
                &&& has_room(t, self.beside, args) && 0 <= s.live(args) <= n.rows
                &&& t.tables().sound(m, args) && rows_stand(s, m, args)
                &&& all_stand((t, self.beside), m, args)
            }
    }
}

/// **What was found of the tables of a contract and a program**: the sizes, where the program has
/// the lists and the starts on that chip, and what the facts say of all tables in each launch.
pub(crate) open spec fn tables_found(
    x: NodesAsked<'_>,
    n: EntriesNamed,
    g: TablesFound,
    chip: int,
) -> bool {
    &&& g.sized(n) && x.asked.contract.items.words@.len() == 0
    &&& read_linear(x.asked.contract.items.linear) == param_sum(g.t.rows)
    &&& forall|u: Lowered| #[trigger] x.held().is_unit(u) ==> g.there(n, x.f.values(), u, chip)
    &&& g.said(read_asserts(x.asked.facts@), n)
}

/// The same, and `closed` is the contract's table of closed blocks in each launch: a value that the
/// program has, or what its other tables come to.
pub(crate) open spec fn are_tables(
    x: NodesAsked<'_>,
    (n, closed): (EntriesNamed, HloMeaning),
    g: TablesFound,
    chip: int,
) -> bool {
    &&& tables_found(x, n, g, chip)
    &&& forall|u: Lowered| #[trigger]
        x.held().is_unit(u) ==> is_array(u, closed, g.t.closed, chip, seq![n.rows])
}

/// Where the contract's table of closed blocks lies, by operand `a` of node `b`: one that goes on
/// with the step's entries counts them by the row's word of it.
#[allow(dead_code, reason = "the check over taken entries calls it, which is written beside this")]
pub(crate) fn counted_at(x: NodesAsked<'_>, (b, a): (usize, usize)) -> Option<Lies>
    requires
        x.right() && b < x.who.nodes@.len() && a < x.asked.contract.body@[b as int].args@.len(),
{
    match &x.asked.contract.body[b].args[a] {
        OperandWire::Extended { count, .. } if count.words.len() == 1 => by_coordinate(
            &count.words[0],
            0,
        ),
        _ => None,
    }
}

/// **Where the tables of the note lie**, and by which numbers the contract speaks of them. `closed`
/// is where the contract has the table of closed blocks: the facts are asked of that one.
pub(crate) fn find_step_tables(
    x: NodesAsked<'_>,
    n: &EntriesNamed,
    (chip, served): (u64, u64),
    closed: Lies,
) -> (r: Result<TablesFound, No>)
    requires
        x.right() && n.typed(x.f.values()),
    ensures
        r matches Ok(g) ==> g.t.served == served && g.t.closed == closed && tables_found(
            x,
            *n,
            g,
            chip as int,
        ),
{
    if n.rows > i32::MAX as u64 || n.requests > i32::MAX as u64 || n.requests == 0 {
        return Err("more rows or requests than an i32 counts, or none");
    }
    let table = find_first_rows(x, n.lists, chip)?;
    let starts = find_first_rows(x, n.starts, chip)?;
    if !matches!(closed.element, Element::I32) {
        return Err("closed blocks that are counted in another type than i32");
    }
    let items = &x.asked.contract.items;
    let Some(rows) = is_param(&items.linear) else {
        return Err("a step whose rows no number of the launch counts");
    };
    if !items.words.is_empty() {
        return Err("a step whose rows no number of the launch counts");
    }
    proof {
        assert(n.listed <= u64::MAX);
    }
    let t = EntriesSeen {
        table,
        starts,
        closed,
        rows,
        served,
        requests: n.requests,
        listed: n.listed,
        pages: n.pages,
        page: n.page,
    };
    let Some(beside) = beside_of(x.asked.facts, &t, n.block) else {
        return Err(
            "a contract that does not say how long the requests are, or how many blocks they have closed",
        );
    };
    let facts = x.asked.facts;
    let own = SlotWords { table, rows, pages: beside.pages, positions: 1 };
    let (texts, live) = (SlotWords { pages: served, ..own }, SlotWords { pages: rows, ..own });
    if !check_numbers(x.asked, &own, n.rows, n.pages) || !check_numbers(
        x.asked,
        &texts,
        n.rows,
        n.requests,
    ) || !check_numbers(x.asked, &live, n.rows, n.rows) {
        return Err("more rows, requests or pages than the index's arrays have");
    }
    check_entries_asked(facts, &t, &beside)?;
    let g = TablesFound { t, beside };
    proof {
        reveal(numbers_fit);
    }
    Ok(g)
}

// ---------------------------------------------------------------- Whose the rows are
/// **The program's own starts name the request of each row**, one that the contract has.
pub(crate) proof fn lemma_who_is(
    n: EntriesNamed,
    f: ModuleValues,
    g: TablesFound,
    u: Lowered,
    c: int,
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && u.happened(r),
        g.said(u.k.events[0].int_pre, n) && ints_hold(u.k.events[0].int_pre, r.m0, r.args),
        0 <= i < as_step(g.t, g.beside).live(r.args),
    ensures
        ({
            let (w, starts) = (u.start(r), (f.m)(n.starts));
            let q = request_of(starts, c, n.requests as int)(w, i);
            &&& 0 <= q < n.requests && g.t.tables().has_row(r.m0, r.args, i, q)
            &&& starts_rise(starts(w), c, n.requests as int)
            &&& index_at(starts(w), c, q)->Int_0 <= i < index_at(starts(w), c, q + 1)->Int_0
        }),
{
    let (t, s, m, args, w) = (g.t.tables(), as_step(g.t, g.beside), r.m0, r.args, u.start(r));
    let (starts, all) = ((f.m)(n.starts), n.requests as int);
    assert(rows_stand(s, m, args) && has_room(g.t, g.beside, args));
    lemma_row_ends(s, m, args);
    assert forall|q: int| 0 <= q <= all implies (#[trigger] index_at(starts(w), c, q))
        == HloNum::Int(s.first(m, args, q)->0) && s.first(m, args, q) is Some by {
        lemma_rise(s, m, args, q, q);
        let shape = seq![(n.requests + 1) as u64];
        crate::proofs::store::lemma_flat_one((n.requests + 1) as u64, q);
        assert(inside(shape, seq![q])) by {
            reveal(inside);
        }
        reveal(is_array);
        reveal(crate::proofs::array_places::numbers_of);
    }
    assert(starts_rise(starts(w), c, all)) by {
        assert forall|q: int| 0 <= q < all implies (#[trigger] index_at(starts(w), c, q))->Int_0
            <= index_at(starts(w), c, q + 1)->Int_0 by {
            lemma_rise(s, m, args, q, q + 1);
            assert(index_at(starts(w), c, q + 1) == HloNum::Int(s.first(m, args, q + 1)->0));
        }
        reveal(starts_rise);
    }
    let known = lemma_has_request(s, m, args, i, s.on(args));
    assert(index_at(starts(w), c, known) == HloNum::Int(s.first(m, args, known)->0));
    assert(index_at(starts(w), c, known + 1) == HloNum::Int(s.first(m, args, known + 1)->0));
    assert(entry_of(starts, w, c, seq![known]) <= i < entry_of(starts, w, c, seq![known + 1]));
    lemma_request_below(starts, w, c, i, all, known);
    let q = request_of(starts, c, all)(w, i);
    assert(0 <= q < all && entry_of(starts, w, c, seq![q]) <= i < entry_of(
        starts,
        w,
        c,
        seq![q + 1],
    ));
    assert(index_at(starts(w), c, q) == HloNum::Int(s.first(m, args, q)->0));
    assert(index_at(starts(w), c, q + 1) == HloNum::Int(s.first(m, args, q + 1)->0));
    if s.on(args) <= q {
        lemma_rise(s, m, args, s.on(args), q);
    }
    lemma_param(g.t.rows, args, Seq::empty());
    lemma_param(g.t.served, args, Seq::empty());
}

/// The launch of a run keeps the contract's facts, and its items are the live rows.
pub(crate) proof fn lemma_run_asked(u: Lowered, g: TablesFound, n: EntriesNamed, r: ProgramLaunch)
    requires
        u.happened(r) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
    ensures
        ints_hold(u.k.events[0].int_pre, r.m0, r.args),
        item_count(r.m0, r.args, u.k) == as_step(g.t, g.beside).live(r.args),
{
    reveal(Lowered::happened);
    assert(ints_hold(u.k.events[0].int_pre, r.m0, r.args));
    lemma_param(g.t.rows, r.args, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// **The rows of a run are those that the port speaks of**, each of the request that the program's
/// starts name.
pub(crate) proof fn lemma_rows_named(
    n: EntriesNamed,
    f: ModuleValues,
    g: TablesFound,
    u: Lowered,
    c: int,
    (run, codec): (EntryRun, CodecId),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        forall|r: ProgramLaunch| #[trigger]
            u.happened(r) ==> r.args.base.contains_key(run.array.buffer),
    ensures
        rows_are(u, g.t.tables().shown(run, codec), n.who(f, c)),
{
    let (shown, who) = (g.t.tables().shown(run, codec), n.who(f, c));
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        &&& r.args.base.contains_key(shown.buffer) && (shown.sound)(r.m0, r.args)
        &&& shown.is_row(r.m0, r.args, i, who(u.start(r), i))
    } by {
        lemma_run_asked(u, g, n, r);
        lemma_who_is(n, f, g, u, c, (r, i));
    }
    reveal(rows_are);
}

/// What the tables are in one of the units.
pub(crate) proof fn lemma_step_tables_of(
    x: NodesAsked<'_>,
    (n, g): (EntriesNamed, TablesFound),
    (u, b): (Lowered, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && tables_found(
            x,
            n,
            g,
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
    ensures
        u.nodes[b].chip == x.who.nodes@[b].chip && u.nodes.len() == u.k.body.len() && b
            < u.k.body.len(),
        g.sized(n) && g.there(n, x.f.values(), u, u.nodes[b].chip) && g.said(
            u.k.events[0].int_pre,
            n,
        ),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        u.rd.codecs == u.sem.codecs && u.p == x.f.it().program() && reads_codecs(
            u.rd,
            x.asked.codecs@,
        ),
        u.k.body[b] == read_body_node(x.asked.contract.body@[b]),
{
    lemma_unit(x.held(), u);
    x.asked.lemma_reads();
    assert(u.rd.codecs == u.sem.codecs && u.p == x.f.it().program() && reads_codecs(
        u.rd,
        x.asked.codecs@,
    )) by {
        reveal(HeldAgainst::is_unit);
    }
}

} // verus!
