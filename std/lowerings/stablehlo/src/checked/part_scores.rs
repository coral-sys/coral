//! **A chip's part of V4's search**: its scores ([`LoweringNote::PartScores`], `check_part_scores`)
//! and how many entries it has ([`LoweringNote::PartCount`], `check_part_count`). The contract has
//! a node `coral/block-scores` and a node `coral/entries-of-part` for each chip, and their words
//! name the chip's part. The queries and the weights are values of the chip; the codes and the
//! scales are two lists of the entries of the row's closed blocks.
//!
//! The index may lie in memory before the launch, and then both lists are ports (`find_in_memory`).
//! Or the same launch stores the entries that its rows close and the search reads what that left;
//! then each list is a port and goes on with a node's rows (`behind`). What a node is told of its
//! lists is the same either way (`lists_told`, `count_told`), and so is why it owes
//! nothing.
//!
//! The note says what the text made of which values. That these values are the arrays that the two
//! ports read, that the tables are right, and that the program's own starts name the row's request
//! is asked here, of the module's steps and of the contract's facts.
#[cfg(verus_keep_ghost)]
use super::attended::{
    is_array,
    node::{lemma_request_below, request_of},
    step::rows_stand,
    tables::{lemma_has_request, lemma_rise, lemma_row_ends},
};
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::bytes::named::Lies;
use super::entries::{
    asked::{check_entries_asked, AskedBeside},
    beside::beside_of,
    check_entries_port, EntriesSeen, RunSeen,
};
#[cfg(verus_keep_ghost)]
use super::entries::asked::{all_stand, as_step, has_room};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // the contract's own word of that name is another
use super::nodes::{check_head, check_operand};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::origin::Origin;
#[cfg(verus_keep_ghost)]
use super::places::*;
use super::pool::{check_numbers, facts::SlotWords, flat::is_param};
#[cfg(verus_keep_ghost)]
use super::pool::{
    flat::{lemma_param, param_sum},
    numbers_fit,
};
#[cfg(verus_keep_ghost)]
use super::ports::shown::lemma_has_base;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::traced::lemma_same_places;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::builder::same_element;
#[cfg(verus_keep_ghost)]
use crate::builder::part_of;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, wire::*, HloMeaning, RunStart};
use crate::proofs::operators::ProvedOperator;
use crate::proofs::search_told::IndexTold;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    entries_shown::*,
    operators::{lemma_is_operator, stands_for},
    pages_shown::*,
    paged_port::*,
    request_found::*,
    rows::*,
    rows_stand::{line_of_i32, starts_rise},
    search_entries::*,
    search_index::*,
    search_list::*,
    search_places::*,
    search_scores::*,
    search_told::*,
    shared_rows::lemma_part_number,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::BlockScores;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::*, memory::*},
    model::eval::CodecId,
};
use vstd::prelude::*;

mod behind;
pub mod count;

verus! {

// ---------------------------------------------------------------- What is noted
/// `score` is on each chip its part's scores: those of the closed entries of each row's text that
/// are the part's, and 0 behind them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PartScoresNote {
    /// Heads of a query.
    pub heads: u64,
    /// Numbers of a head, and of an entry.
    pub width: u64,
    /// Positions of a block.
    pub block: u64,
    /// Entries of a page.
    pub each: u64,
    /// Parts of a text.
    pub parts: u64,
    /// Pages of a part that a text has room for.
    pub pages: u64,
    /// Places of a part.
    pub places: u64,
    /// Rows of the step.
    pub rows: u64,
    /// Texts that the tables have.
    pub texts: u64,
    /// Pages of the index.
    pub stored: u64,
    /// The queries as the node before has them, `[rows, heads * width]`.
    pub flat: Val,
    /// The same by heads, `[rows, heads, width]`.
    pub query: Val,
    /// The heads' weights, `[rows, heads]`.
    pub weights: Val,
    /// The codes, `[stored, each, width]`.
    pub codes: Val,
    /// The scales, `[stored, each]`.
    pub scales: Val,
    /// The pages of each text, `[texts, pages * parts]`.
    pub lists: Val,
    /// The first row of each request, and behind the last one's how many rows there are.
    pub starts: Val,
    /// The text of each row.
    pub text: Val,
    /// How many entries each row may read.
    pub closed: Val,
    /// Which places have an entry that the row may read, `[rows, places]`.
    pub seen: Val,
    /// The scores, `[rows, places]`.
    pub score: Val,
}

/// Number `h * width + e` of each row's queries is number `e` of its head `h`.
#[verifier::opaque]
pub(crate) open spec fn heads_cut(s: ScoreSizes, query: HloMeaning, flat: HloMeaning) -> bool {
    forall|w: RunStart, c: int, t: int|
        w.exact && 0 <= t < s.rows ==> #[trigger] query_in_heads(s, query, flat, (w, c), t)
}

impl PartScoresNote {
    /// The sizes of the scores.
    pub(crate) open spec fn sizes(self) -> ScoreSizes {
        ScoreSizes { rows: self.rows, heads: self.heads, width: self.width, places: self.places }
    }

    /// The sizes of the index.
    pub(crate) open spec fn of_index(self) -> IndexSizes {
        IndexSizes {
            stored: self.stored,
            each: self.each,
            width: self.width,
            texts: self.texts,
            pages: self.pages,
            parts: self.parts,
        }
    }

    /// The operator's words on chip `p`.
    pub(crate) open spec fn words_on(self, p: int) -> Seq<nat> {
        seq![
            self.heads as nat,
            self.width as nat,
            self.block as nat,
            self.width as nat,
            self.each as nat,
            self.parts as nat,
            p as nat,
            self.places as nat,
        ]
    }

    /// The index, as the module has it.
    pub(crate) open spec fn arrays(self, b: ModuleValues) -> IndexArrays {
        IndexArrays {
            codes: (b.m)(self.codes),
            scales: (b.m)(self.scales),
            lists: (b.m)(self.lists),
            kept: (b.ty(self.codes).element, b.ty(self.scales).element),
        }
    }

    /// The request of each row, by the program's own starts on chip `c`.
    pub(crate) open spec fn who(self, b: ModuleValues, c: int) -> RequestOf {
        request_of((b.m)(self.starts), c, self.texts as int)
    }

    /// What the scores are made of.
    pub(crate) open spec fn given(self, b: ModuleValues) -> GivenScores {
        GivenScores {
            query: (b.m)(self.query),
            weights: (b.m)(self.weights),
            text: (b.m)(self.text),
            closed: (b.m)(self.closed),
            index: self.arrays(b),
            part: part_of(1),
        }
    }

    /// `x` speaks of this note's index and of its rows, on chip `c`.
    pub(crate) open spec fn tells(self, b: ModuleValues, c: int, x: IndexTold) -> bool {
        &&& x.z == self.of_index() && x.index == self.arrays(b) && x.closed == (b.m)(self.closed)
        &&& x.who == self.who(b, c)
    }

    /// The node's operands, with the two lists of `x`.
    pub(crate) open spec fn operands(self, b: ModuleValues, x: IndexTold) -> Seq<OperandMeaning> {
        seq![
            OperandMeaning::Rows((b.m)(self.flat)),
            OperandMeaning::Rows((b.m)(self.weights)),
            OperandMeaning::List(Element::F8E4M3Fn, x.codes),
            OperandMeaning::List(Element::F32, x.scales),
        ]
    }

    /// The module has the values, each of its type.
    pub(crate) open spec fn typed(self, b: ModuleValues) -> bool {
        &&& b.has(self.flat) && b.has(self.query) && b.has(self.weights) && b.has(self.codes)
        &&& b.has(self.scales) && b.has(self.lists) && b.has(self.starts) && b.has(self.text)
        &&& b.has(self.closed) && b.has(self.seen) && b.has(self.score)
        &&& b.ty(self.weights).shape == seq![self.rows, self.heads] && float_format(
            b.ty(self.weights).element,
        )
        &&& b.ty(self.codes).shape == seq![self.stored, self.each, self.width]
        &&& b.ty(self.scales).shape == seq![self.stored, self.each]
        &&& b.ty(self.lists) == (Ty {
            element: Element::I32,
            shape: seq![self.texts, (self.pages * self.parts) as u64],
        })
        &&& b.ty(self.starts) == line_of_i32((self.texts + 1) as u64) && 0 < self.texts < u64::MAX
        &&& b.ty(self.closed) == line_of_i32(self.rows)
        &&& b.ty(self.score) == self.sizes().all() && b.ty(self.seen).shape
            == self.sizes().all().shape
    }

    /// The note is true of a module with these values.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let (s, z, x) = (self.sizes(), self.of_index(), self.given(b));
        &&& self.typed(b) && b.chips == self.parts && scores_fit(s, z)
        &&& 0 < self.width && self.places < u64::MAX
        &&& heads_cut(s, x.query, (b.m)(self.flat))
        &&& x.text == requests_found((b.m)(self.starts), (self.rows, self.texts))
        &&& scores_made((s, z), x, (b.m)(self.score))
        &&& (b.m)(self.seen) == seen_entries(places_text(s, z), (x.closed, x.part))
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(ModuleValues::keep);
        assert(was.has(self.flat) && was.has(self.query) && was.has(self.weights) && was.has(
            self.codes,
        ) && was.has(self.scales) && was.has(self.lists));
        assert(was.has(self.starts) && was.has(self.text) && was.has(self.closed) && was.has(
            self.score,
        ) && was.has(self.seen));
        assert(self.given(now) == self.given(was));
    }
}

// ---------------------------------------------------------------- Where a value lies
/// The array that value `v` is on chip `chip`, whole and in its order from the pointer's first byte
/// on: an argument, or another shape of it, or its first rows.
pub(super) fn find_laid(x: NodesAsked<'_>, v: Val, chip: u64) -> (r: Result<Lies, No>)
    requires
        x.right(),
    ensures
        r matches Ok(at) ==> {
            let f = x.f.values();
            &&& f.has(v) && at.element == f.ty(v).element
            &&& forall|u: Lowered| #[trigger]
                x.held().is_unit(u) ==> is_array(u, (f.m)(v), at, chip as int, f.ty(v).shape)
        },
{
    let other = "an array of the search that is no argument in its own order";
    let p = match x.steps.origin(v, chip) {
        Ok(Origin::Placed(p)) => p,
        Ok(_) => return Err(other),
        Err(why) => return Err(why),
    };
    let module = x.steps.whole();
    if p.take >= module.takes.len() || p.origin != 0 || !p.in_a_row() || !same_element(
        p.element,
        p.kept,
    ) {
        return Err(other);
    }
    let (buffer, first) = x.asked.pointer(module.takes[p.take].slot)?;
    let at = Lies { buffer, first, element: p.element };
    proof {
        let (f, h) = (x.f.values(), x.held());
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies is_array(
            u,
            (f.m)(v),
            at,
            chip as int,
            f.ty(v).shape,
        ) by {
            let a = at.array();
            lemma_unit(h, u);
            x.asked.lemma_reads();
            assert(u.p == x.f.it().program()) by {
                reveal(HeldAgainst::is_unit);
            }
            assert(a == array_at(at.buffer, at.first, p.element));
            assert(u.p.takes[p.take as int] == crate::proofs::module::taken_of(
                x.f.it().takes@[p.take as int],
            ));
            assert(p.is_in(u, a));
            assert(p.read(a) == a);
            let (by, flatly) = (|i: HloIndex| p.place(i), |i: HloIndex| flat(p.shape@, i));
            assert(crate::proofs::array_places::numbers_of(
                (f.m)(v),
                u,
                a,
                chip as int,
                p.shape@,
                by,
            )) by {
                reveal(super::origin::is_placed);
            }
            assert forall|i: HloIndex| #[trigger] inside(p.shape@, i) implies by(i) == flatly(
                i,
            ) by {
                lemma_in_order(0, p.shape@, p.strides@, i);
            }
            lemma_same_places((f.m)(v), u, a, chip as int, p.shape@, by, flatly);
            assert forall|r: ProgramLaunch| #[trigger]
                u.happened(r) implies r.args.base.contains_key(a.buffer) by {
                lemma_has_base(u, r, p, a);
            }
            reveal(is_array);
        }
    }
    Ok(at)
}

/// The tables of the index, where the launch has them, and what stands beside them. They are the
/// same whether the index lies in memory or a store of the same launch left it.
#[derive(Clone, Copy)]
struct FoundTables {
    /// The tables.
    t: EntriesSeen,
    /// And what only the facts name.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
    beside: AskedBeside,
}

impl FoundTables {
    /// The sizes are the note's.
    spec fn sized(self, n: PartScoresNote) -> bool {
        let t = self.t;
        &&& t.requests == n.texts && t.listed == n.pages * n.parts && t.pages == n.stored
        &&& t.page == n.each
        &&& t.table.element is I32 && t.closed.element is I32 && t.starts.element is I32
        &&& n.rows <= i32::MAX && n.texts <= i32::MAX
        &&& 0 < self.beside.block && t.page * self.beside.block <= u64::MAX
    }

    /// The program's values are the launch's tables.
    spec fn there(self, n: PartScoresNote, f: ModuleValues, u: Lowered, c: int) -> bool {
        &&& is_array(u, (f.m)(n.lists), self.t.table, c, f.ty(n.lists).shape)
        &&& is_array(u, (f.m)(n.starts), self.t.starts, c, f.ty(n.starts).shape)
        &&& is_array(u, (f.m)(n.closed), self.t.closed, c, f.ty(n.closed).shape)
    }

    /// What the facts give in each launch.
    spec fn said(self, facts: Seq<MemAssert>, n: PartScoresNote) -> bool {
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
/// them on that chip, and what the facts say of them in each launch.
spec fn are_tables(x: NodesAsked<'_>, n: PartScoresNote, g: FoundTables, chip: int) -> bool {
    &&& g.sized(n) && x.asked.contract.items.words@.len() == 0
    &&& read_linear(x.asked.contract.items.linear) == param_sum(g.t.rows)
    &&& forall|u: Lowered| #[trigger] x.held().is_unit(u) ==> g.there(n, x.f.values(), u, chip)
    &&& g.said(read_asserts(x.asked.facts@), n)
}

/// Where the codes and the scales lie before the launch.
#[derive(Clone, Copy)]
struct FoundPools {
    /// The codes, as bytes.
    codes: Lies,
    /// The scales, as the bits of their numbers.
    scales: Lies,
}

impl FoundPools {
    /// The codes as a port shows them.
    spec fn run_of_codes(self, n: PartScoresNote) -> RunSeen {
        RunSeen { array: self.codes, of: Element::F8E4M3Fn, wide: n.width, first: 0, many: n.width }
    }

    /// The scales.
    spec fn run_of_scales(self) -> RunSeen {
        RunSeen { array: self.scales, of: Element::F32, wide: 1, first: 0, many: 1 }
    }

    /// The same with the tables, in the words of the index's proof, on chip `c`.
    spec fn lies(self, t: EntriesSeen, n: PartScoresNote, f: ModuleValues, c: int) -> IndexLies {
        IndexLies {
            z: n.of_index(),
            rows: n.rows,
            tables: t.tables(),
            arrays: (self.codes.array(), self.scales.array()),
            index: n.arrays(f),
            closed: (f.m)(n.closed),
            who: n.who(f, c),
        }
    }

    /// The program's values are these arrays.
    spec fn there(self, n: PartScoresNote, f: ModuleValues, u: Lowered, c: int) -> bool {
        &&& self.codes.element is U8 && self.scales.element is U32
        &&& f.ty(n.codes).element is U8 && f.ty(n.scales).element is U32
        &&& is_array(u, (f.m)(n.codes), self.codes, c, f.ty(n.codes).shape)
        &&& is_array(u, (f.m)(n.scales), self.scales, c, f.ty(n.scales).shape)
    }
}

/// Where the codes and the scales of the note lie, if they are arguments of the program.
fn find_pools(x: NodesAsked<'_>, n: &PartScoresNote, chip: u64) -> (r: Result<FoundPools, No>)
    requires
        x.right(),
    ensures
        r matches Ok(g) ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> g.there(*n, x.f.values(), u, chip as int),
{
    let codes = find_laid(x, n.codes, chip)?;
    let scales = find_laid(x, n.scales, chip)?;
    if !same_element(codes.element, Element::U8) || !same_element(scales.element, Element::U32) {
        return Err("an index that does not lie as bytes and as the bits of its scales");
    }
    Ok(FoundPools { codes, scales })
}

/// Where the tables of the note lie, and by which numbers the contract speaks of them.
fn find_tables(x: NodesAsked<'_>, n: &PartScoresNote, (chip, served): (u64, u64)) -> (r: Result<
    FoundTables,
    No,
>)
    requires
        x.right() && n.holds(x.f.values()),
    ensures
        r matches Ok(g) ==> g.t.served == served && are_tables(x, *n, g, chip as int),
{
    if n.rows > i32::MAX as u64 || n.texts > i32::MAX as u64 {
        return Err("more rows or texts than an i32 counts");
    }
    let table = find_laid(x, n.lists, chip)?;
    let starts = find_laid(x, n.starts, chip)?;
    let closed = find_laid(x, n.closed, chip)?;
    let items = &x.asked.contract.items;
    let Some(rows) = is_param(&items.linear) else {
        return Err("a step whose rows no number of the launch counts");
    };
    if !items.words.is_empty() {
        return Err("a step whose rows no number of the launch counts");
    }
    proof {
        assert(n.pages * n.parts <= u64::MAX);
    }
    let t = EntriesSeen {
        table,
        starts,
        closed,
        rows,
        served,
        requests: n.texts,
        listed: n.pages * n.parts,
        pages: n.stored,
        page: n.each,
    };
    let Some(beside) = beside_of(x.asked.facts, &t, n.block) else {
        return Err(
            "a contract that does not say how long the requests are, or how many blocks they have closed",
        );
    };
    let facts = x.asked.facts;
    let own = SlotWords { table, rows, pages: beside.pages, positions: 1 };
    let (texts, live) = (SlotWords { pages: served, ..own }, SlotWords { pages: rows, ..own });
    if !check_numbers(x.asked, &own, n.rows, n.stored) || !check_numbers(
        x.asked,
        &texts,
        n.rows,
        n.texts,
    ) || !check_numbers(x.asked, &live, n.rows, n.rows) {
        return Err("more rows, requests or pages than the index's arrays have");
    }
    check_entries_asked(facts, &t, &beside)?;
    let g = FoundTables { t, beside };
    proof {
        reveal(numbers_fit);
    }
    Ok(g)
}

// ---------------------------------------------------------------- Why it owes nothing
/// A port that lists so is the operand of a node on that chip.
proof fn lemma_listed_operand(
    u: Lowered,
    (b, a): (int, int),
    p: nat,
    (of, l): (Element, ListMeaning),
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && p < u.k.inputs.len(),
        u.k.body[b].args[a] == Operand::Input(p),
        u.port_lists(p as int, u.nodes[b].chip, of, l),
    ensures
        u.operand_is(b, a, OperandMeaning::List(of, l)),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    reveal(Lowered::port_lists);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), OperandMeaning::List(of, l), u.nodes[b].chip) by {
        assert(u.item(r, i));
    }
}

/// **The program's own starts name the request of each row**, one that the contract has.
proof fn lemma_who_is(
    n: PartScoresNote,
    f: ModuleValues,
    g: FoundTables,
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
            let q = request_of(starts, c, n.texts as int)(w, i);
            &&& 0 <= q < n.texts && g.t.tables().has_row(r.m0, r.args, i, q)
            &&& starts_rise(starts(w), c, n.texts as int)
            &&& index_at(starts(w), c, q)->Int_0 <= i < index_at(starts(w), c, q + 1)->Int_0
        }),
{
    let (t, s, m, args, w) = (g.t.tables(), as_step(g.t, g.beside), r.m0, r.args, u.start(r));
    let (starts, all) = ((f.m)(n.starts), n.texts as int);
    assert(rows_stand(s, m, args) && has_room(g.t, g.beside, args));
    lemma_row_ends(s, m, args);
    assert forall|q: int| 0 <= q <= all implies (#[trigger] index_at(starts(w), c, q))
        == HloNum::Int(s.first(m, args, q)->0) && s.first(m, args, q) is Some by {
        lemma_rise(s, m, args, q, q);
        let shape = seq![(n.texts + 1) as u64];
        crate::proofs::store::lemma_flat_one((n.texts + 1) as u64, q);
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
proof fn lemma_run_asked(u: Lowered, g: FoundTables, n: PartScoresNote, r: ProgramLaunch)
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

// ---------------------------------------------------------------- The index in memory
/// The program's arrays hold the entries, each run of them, as the lists' lemma asks.
proof fn lemma_index_lies(
    n: PartScoresNote,
    f: ModuleValues,
    (g, pools): (FoundTables, FoundPools),
    u: Lowered,
    c: int,
)
    requires
        n.holds(f) && g.sized(n) && g.there(n, f, u, c) && pools.there(n, f, u, c),
    ensures
        pools.lies(g.t, n, f, c).fits() && pools.lies(g.t, n, f, c).lies(u, c),
{
    reveal(is_array);
    reveal(holds_entries);
}

/// **The rows of a run are those that the port speaks of**, each of the request that the program's
/// starts name.
proof fn lemma_rows_named(
    n: PartScoresNote,
    f: ModuleValues,
    g: FoundTables,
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

/// **Each row is told its entries**, where the index lies in memory before the launch.
proof fn lemma_memory_told(
    n: PartScoresNote,
    f: ModuleValues,
    (g, pools): (FoundTables, FoundPools),
    u: Lowered,
    b: int,
)
    requires
        n.holds(f) && g.sized(n) && g.there(n, f, u, u.nodes[b].chip) && pools.there(
            n,
            f,
            u,
            u.nodes[b].chip,
        ),
        g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
    ensures
        ({
            let c = u.nodes[b].chip;
            index_told(u, b, told_by_memory(pools.lies(g.t, n, f, c)), c)
        }),
{
    let c = u.nodes[b].chip;
    let x = pools.lies(g.t, n, f, c);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies 0 <= i
        < n.rows && x.tables.sound(r.m0, r.args) && x.tables.has_row(
        r.m0,
        r.args,
        i,
        (x.who)(u.start(r), i),
    ) by {
        lemma_run_asked(u, g, n, r);
        lemma_who_is(n, f, g, u, c, (r, i));
    }
    lemma_index_lies(n, f, (g, pools), u, c);
    lemma_told_by_memory(u, b, x, c);
}

/// **A port over such an index is a list of the node**: the codes, or the scales.
proof fn lemma_memory_list(
    n: PartScoresNote,
    f: ModuleValues,
    (g, pools): (FoundTables, FoundPools),
    u: Lowered,
    (b, a): (int, int),
    (p, codes): (nat, bool),
)
    requires
        n.holds(f) && g.sized(n) && g.there(n, f, u, u.nodes[b].chip) && pools.there(
            n,
            f,
            u,
            u.nodes[b].chip,
        ),
        g.said(u.k.events[0].int_pre, n) && 0 <= b < u.k.body.len() && 0 <= a
            < u.k.body[b].args.len(),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        u.rd.codecs == u.sem.codecs && p < u.k.inputs.len() && u.k.body[b].args[a]
            == Operand::Input(p),
        codes ==> shows_pages(
            u.k.inputs[p as int],
            g.t.tables().shown(pools.run_of_codes(n).run(), (u.rd.codec)(Element::F8E4M3Fn)),
        ),
        !codes ==> shows_pages(
            u.k.inputs[p as int],
            g.t.tables().shown(pools.run_of_scales().run(), (u.rd.codec)(Element::F32)),
        ),
    ensures
        ({
            let x = told_by_memory(pools.lies(g.t, n, f, u.nodes[b].chip));
            &&& codes ==> u.operand_is(b, a, OperandMeaning::List(Element::F8E4M3Fn, x.codes))
            &&& !codes ==> u.operand_is(b, a, OperandMeaning::List(Element::F32, x.scales))
        }),
{
    let c = u.nodes[b].chip;
    let x = pools.lies(g.t, n, f, c);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies 0 <= i
        < n.rows by {
        lemma_run_asked(u, g, n, r);
    }
    lemma_index_lies(n, f, (g, pools), u, c);
    lemma_index_fits(x);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies r.args.base.contains_key(
        x.codes().array.buffer,
    ) && r.args.base.contains_key(x.scales().array.buffer) by {
        reveal(is_array);
    }
    assert(pools.run_of_codes(n).run() == x.codes() && pools.run_of_scales().run() == x.scales());
    if codes {
        let three = seq![n.stored, n.each, n.width];
        lemma_rows_named(n, f, g, u, c, (x.codes(), (u.rd.codec)(Element::F8E4M3Fn)));
        lemma_entries_listed(
            u,
            p,
            (x.tables, x.codes()),
            x.values(true),
            c,
            (three, n.rows),
            x.who,
        );
        lemma_listed_operand(u, (b, a), p, (Element::F8E4M3Fn, x.listed_codes()));
    } else {
        let two = seq![n.stored, n.each];
        lemma_rows_named(n, f, g, u, c, (x.scales(), (u.rd.codec)(Element::F32)));
        lemma_entries_listed(
            u,
            p,
            (x.tables, x.scales()),
            x.values(false),
            c,
            (two, n.rows),
            x.who,
        );
        lemma_listed_operand(u, (b, a), p, (Element::F32, x.listed_scales()));
    }
}

/// **The node's lists, whoever made the index**: each row is told its entries, and the operands at
/// `codes`, if the node has them, and at `scales` are the lists that tell them.
#[verifier::opaque]
spec fn lists_told(
    h: HeldAgainst,
    (b, codes, scales): (int, Option<int>, int),
    x: IndexTold,
) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> {
            &&& index_told(u, b, x, u.nodes[b].chip)
            &&& codes matches Some(a) ==> u.operand_is(
                b,
                a,
                OperandMeaning::List(Element::F8E4M3Fn, x.codes),
            )
            &&& u.operand_is(b, scales, OperandMeaning::List(Element::F32, x.scales))
        }
}

/// What the tables are in one of the units.
proof fn lemma_tables_of(
    x: NodesAsked<'_>,
    (n, g): (PartScoresNote, FoundTables),
    (u, b): (Lowered, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && are_tables(x, n, g, x.who.nodes@[b].chip as int)
            && x.held().is_unit(u),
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

/// **The lists of a node whose ports read the index where it lay before the launch.**
fn find_in_memory(
    x: NodesAsked<'_>,
    (b, codes_at, scales_at): (usize, Option<usize>, usize),
    (n, g): (&PartScoresNote, &FoundTables),
) -> (r: Result<Ghost<IndexTold>, No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, *n, *g, x.who.nodes@[b as int].chip as int),
        codes_at matches Some(a) ==> a < x.asked.contract.body@[b as int].args@.len(),
        scales_at < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r matches Ok(told) ==> n.tells(x.f.values(), x.who.nodes@[b as int].chip as int, told@)
            && lists_told(
            x.held(),
            (
                b as int,
                match codes_at {
                    Some(a) => Some(a as int),
                    None => None,
                },
                scales_at as int,
            ),
            told@,
        ),
{
    let chip = x.who.nodes[b].chip;
    let pools = find_pools(x, n, chip)?;
    let codes = RunSeen {
        array: pools.codes,
        of: Element::F8E4M3Fn,
        wide: n.width,
        first: 0,
        many: n.width,
    };
    let scales = RunSeen { array: pools.scales, of: Element::F32, wide: 1, first: 0, many: 1 };
    let p = match codes_at {
        Some(a) => check_list(x, (b, a), &g.t, &codes)?,
        None => Ghost(0),
    };
    let q = check_list(x, (b, scales_at), &g.t, &scales)?;
    let ghost told = told_by_memory(pools.lies(g.t, *n, x.f.values(), chip as int));
    proof {
        let f = x.f.values();
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies {
            &&& index_told(u, b as int, told, u.nodes[b as int].chip)
            &&& codes_at matches Some(a) ==> u.operand_is(
                b as int,
                a as int,
                OperandMeaning::List(Element::F8E4M3Fn, told.codes),
            )
            &&& u.operand_is(
                b as int,
                scales_at as int,
                OperandMeaning::List(Element::F32, told.scales),
            )
        } by {
            lemma_tables_of(x, (*n, *g), (u, b as int));
            lemma_memory_told(*n, f, (*g, pools), u, b as int);
            if let Some(a) = codes_at {
                lemma_memory_list(*n, f, (*g, pools), u, (b as int, a as int), (p@, true));
            }
            lemma_memory_list(*n, f, (*g, pools), u, (b as int, scales_at as int), (q@, false));
        }
        reveal(lists_told);
    }
    Ok(Ghost(told))
}

// ---------------------------------------------------------------- The node
/// What one row of one run is given, whoever made the index: its own queries, its text, and the
/// entries of it that are closed.
proof fn lemma_row_has(
    n: PartScoresNote,
    f: ModuleValues,
    (g, x): (FoundTables, IndexTold),
    u: Lowered,
    (b, c): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.holds(f) && has_types(f) && g.sized(n) && g.there(n, f, u, c) && 0 <= c < n.parts,
        g.said(u.k.events[0].int_pre, n) && u.happened(r) && u.item(r, i) && i < n.rows,
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        n.tells(f, c, x) && index_told(u, b, x, c),
        u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        ({
            let (w, q) = (u.start(r), (x.who)(u.start(r), i));
            let given = x.listed((w, c, i));
            &&& row_given(
                n.sizes(),
                n.of_index(),
                n.given(f),
                (f.m)(n.flat),
                (w, c),
                (c, i, q, given.codes.len()),
            )
            &&& index_has(n.of_index(), n.arrays(f), (w, c), q, given)
        }),
{
    let (w, s, given) = (u.start(r), n.sizes(), n.given(f));
    lemma_run_asked(u, g, n, r);
    lemma_who_is(n, f, g, u, c, (r, i));
    let q = (x.who)(w, i);
    assert(x.row_told((w, c, i))) by {
        reveal(index_told);
    }
    lemma_own_run(u, r);
    lemma_part_number(w, c, Seq::empty());
    lemma_request_found((f.m)(n.starts), (n.rows, n.texts), (w, c), (i, q));
    assert(query_in_heads(s, given.query, (f.m)(n.flat), (w, c), i)) by {
        reveal(heads_cut);
    }
    assert((f.m)(n.weights)(w).ty == f.ty(n.weights)) by {
        reveal(has_types);
    }
}

/// One row whose queries, text and entries are these: the scores are the operator's.
proof fn lemma_row_from(
    n: PartScoresNote,
    f: ModuleValues,
    x: IndexTold,
    (w, c, i): (RunStart, int, int),
    q: int,
)
    requires
        scores_fit(n.sizes(), n.of_index()) && 0 < n.width && n.places < u64::MAX,
        scores_made((n.sizes(), n.of_index()), n.given(f), (f.m)(n.score)),
        row_given(
            n.sizes(),
            n.of_index(),
            n.given(f),
            (f.m)(n.flat),
            (w, c),
            (c, i, q, x.listed((w, c, i)).codes.len()),
        ),
        index_has(n.of_index(), n.arrays(f), (w, c), q, x.listed((w, c, i))),
    ensures
        lowers_at::<BlockScores>(n.words_on(c), n.operands(f, x), (f.m)(n.score), w, c, i),
{
    lemma_scores_are_the_parts(
        n.words_on(c),
        (n.sizes(), n.of_index()),
        (n.given(f), (f.m)(n.flat)),
        ((f.m)(n.score), (x.codes, x.scales), (Element::F8E4M3Fn, Element::F32)),
        (w, c),
        (c, i, q),
    );
}

/// One row of one run: the scores are the operator's.
proof fn lemma_row_scored(
    n: PartScoresNote,
    f: ModuleValues,
    (g, x): (FoundTables, IndexTold),
    u: Lowered,
    (b, c): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.holds(f) && has_types(f) && g.sized(n) && g.there(n, f, u, c) && 0 <= c < n.parts,
        g.said(u.k.events[0].int_pre, n) && u.happened(r) && u.item(r, i) && i < n.rows,
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        n.tells(f, c, x) && index_told(u, b, x, c),
        u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        lowers_at::<BlockScores>(n.words_on(c), n.operands(f, x), (f.m)(n.score), u.start(r), c, i),
{
    lemma_row_has(n, f, (g, x), u, (b, c), (r, i));
    let w = u.start(r);
    lemma_row_from(n, f, x, (w, c, i), (x.who)(w, i));
}

/// **Such a node owes nothing**, where its two lists are `x`'s and each row is told its entries.
proof fn lemma_scores_owe(
    n: PartScoresNote,
    f: ModuleValues,
    (g, x): (FoundTables, IndexTold),
    u: Lowered,
    b: int,
)
    requires
        n.holds(f) && has_types(f) && g.sized(n) && f.chips == u.p.chips,
        g.there(n, f, u, u.nodes[b].chip) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        n.tells(f, u.nodes[b].chip, x) && index_told(u, b, x, u.nodes[b].chip),
        has_its_rows(u, b, n.rows as int, f.ty(n.score)) && u.nodes[b].m == (f.m)(n.score),
        stands_for::<BlockScores>(u.sem.policy, u.k.body[b].op, n.words_on(u.nodes[b].chip)),
        u.k.body[b].args.len() == 4,
        is_found(u, b, 0, OperandMeaning::Rows((f.m)(n.flat))),
        is_found(u, b, 1, OperandMeaning::Rows((f.m)(n.weights))),
        u.operand_is(b, 2, OperandMeaning::List(Element::F8E4M3Fn, x.codes)),
        u.operand_is(b, 3, OperandMeaning::List(Element::F32, x.scales)),
    ensures
        u.node_owed(b),
{
    let c = u.nodes[b].chip;
    let (words, xs) = (n.words_on(c), n.operands(f, x));
    lemma_is_operator::<BlockScores>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, n.rows as int, f.ty(n.score));
    assert(0 <= c < u.p.chips && 0 <= b < u.k.body.len());
    lemma_found_one(u, b, 0, xs[0]);
    lemma_found_one(u, b, 1, xs[1]);
    assert(lowers_in_runs::<BlockScores>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<BlockScores>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            c,
            i,
        ) by {
            assert(i < n.rows) by {
                reveal(fewer_items);
            }
            lemma_row_scored(n, f, (g, x), u, (b, c), (r, i));
        }
    }
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(a == 0 || a == 1 || a == 2 || a == 3);
    }
    lemma_node_in_runs::<BlockScores>(u, b, words, n.rows as int, xs);
}

// ---------------------------------------------------------------- The check
/// Whether operand `a` of node `b` is a port over such a run of the entries; which port it is.
fn check_list(x: NodesAsked<'_>, (b, a): (usize, usize), t: &EntriesSeen, run: &RunSeen) -> (r:
    Result<Ghost<nat>, No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r matches Ok(p) ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> {
                &&& p@ < u.k.inputs.len() && u.k.body[b as int].args[a as int] == Operand::Input(p@)
                &&& shows_pages(
                    u.k.inputs[p@ as int],
                    t.tables().shown(run.run(), (u.rd.codec)(run.of)),
                )
            },
{
    proof {
        reveal(read_operand);
    }
    let OperandWire::Input(p) = &x.asked.contract.body[b].args[a] else {
        return Err("entries of an index that no port has");
    };
    if *p >= x.asked.contract.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let port = &x.asked.contract.inputs[*p as usize];
    check_entries_port(x.asked, port, t, run)?;
    proof {
        let h = x.held();
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies {
            &&& (*p as nat) < u.k.inputs.len() && u.k.body[b as int].args[a as int]
                == Operand::Input(*p as nat)
            &&& shows_pages(
                u.k.inputs[*p as int],
                t.tables().shown(run.run(), (u.rd.codec)(run.of)),
            )
        } by {
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.inputs[*p as int] == read_port(h.c.inputs@[*p as int])) by {
                reveal(read_contract);
            }
            assert(reads_codecs(u.rd, x.asked.codecs@));
        }
    }
    Ok(Ghost(*p as nat))
}

/// Which number of the launch counts the requests, by the port that operand `a` of node `b` is.
fn served_by(x: NodesAsked<'_>, (b, a): (usize, usize)) -> Option<u64>
    requires
        x.right() && b < x.who.nodes@.len(),
{
    let args = &x.asked.contract.body[b].args;
    if a >= args.len() {
        return None;
    }
    let p = match &args[a] {
        OperandWire::Input(p) => p,
        OperandWire::Extended { init, .. } => init,
        _ => return None,
    };
    if *p >= x.asked.contract.inputs.len() as u64 {
        return None;
    }
    match &x.asked.contract.inputs[*p as usize].pin {
        Some(pin) => is_param(&pin.count),
        None => None,
    }
}

/// Whether operand `a` of node `b` goes on with entries of the step: then the launch stores them
/// first, and the search reads what the stores left.
fn goes_on_with_own(x: NodesAsked<'_>, (b, a): (usize, usize)) -> bool
    requires
        x.right() && b < x.who.nodes@.len() && a < x.asked.contract.body@[b as int].args@.len(),
{
    matches!(x.asked.contract.body[b].args[a], OperandWire::Extended { .. })
}

/// The lists of node `b`: over what the launch stores first, or over what lay there before it.
fn find_lists(x: NodesAsked<'_>, b: usize, (n, g): (&PartScoresNote, &FoundTables)) -> (r: Result<
    Ghost<IndexTold>,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        are_tables(x, *n, *g, x.who.nodes@[b as int].chip as int),
        x.asked.contract.body@[b as int].args@.len() == 4,
    ensures
        r matches Ok(told) ==> n.tells(x.f.values(), x.who.nodes@[b as int].chip as int, told@)
            && lists_told(x.held(), (b as int, Some(2int), 3), told@),
{
    if goes_on_with_own(x, (b, 2)) {
        behind::find_scores_behind(x, b, (n, g))
    } else {
        find_in_memory(x, (b, Some(2), 3), (n, g))
    }
}

/// Whether the first two operands of node `b` are the queries and the weights of the note.
fn check_rows_read(
    x: NodesAsked<'_>,
    b: usize,
    n: &PartScoresNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        x.asked.contract.body@[b as int].args@.len() == 4,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& operand_right(h, final(asks)@, b as int, 0, OperandMeaning::Rows((f.m)(n.flat)))
            &&& operand_right(h, final(asks)@, b as int, 1, OperandMeaning::Rows((f.m)(n.weights)))
        },
{
    let ghost start = asks@;
    check_operand(x, (b, 0), OperatorInput::Rows(n.flat), (None, None), asks)?;
    let ghost first = asks@;
    let two = check_operand(x, (b, 1), OperatorInput::Rows(n.weights), (None, None), asks);
    proof {
        lemma_prefix(start, first, asks@);
        lemma_operand_kept(
            x.held(),
            first,
            asks@,
            (b as int, 0),
            OperandMeaning::Rows((x.f.values().m)(n.flat)),
        );
    }
    two
}

/// **Whether node `b` is the chip's scores that its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_part_scores(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is PartScores && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None && !x.held().is_drawn(b as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let n = match note {
        LoweringNote::PartScores(n) => n,
        _ => return Err("a node whose note is no scores"),
    };
    assert(n.holds(x.f.values())) by {
        reveal(LoweringNote::holds);
    }
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    let chip = x.who.nodes[b].chip;
    let words = [n.heads, n.width, n.block, n.width, n.each, n.parts, chip, n.places];
    check_head(x, b, ProvedOperator::BlockScores, &words, n.rows, n.score)?;
    if x.asked.contract.body[b].args.len() != 4 {
        return Err("scores that are not of queries, weights, codes and scales");
    }
    let Some(served) = served_by(x, (b, 2)) else {
        return Err("a step whose requests no number of the launch counts");
    };
    let g = find_tables(x, n, (chip, served))?;
    let told = find_lists(x, b, (n, &g))?;
    check_rows_read(x, b, n, asks)?;
    proof {
        assert(attr_words(words@) =~= n.words_on(chip as int));
        lemma_scores_right(x, b as int, (*n, g), told@, (asks@, words@));
    }
    Ok(())
}

/// So the node is right.
proof fn lemma_scores_right(
    x: NodesAsked<'_>,
    b: int,
    (n, g): (PartScoresNote, FoundTables),
    told: IndexTold,
    (asked, words): (Seq<PortAsked>, Seq<u64>),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        !x.held().is_everywhere(b) && x.held().tokens_of(b) is None && !x.held().is_drawn(b),
        x.who.nodes@[b].at == (ValueSeen { value: n.score, bits_of: None, of: SeenAs::Itself }),
        x.who.nodes@[b].chip < x.f.it().chips && x.asked.contract.body@[b].args@.len() == 4,
        are_tables(x, n, g, x.who.nodes@[b].chip as int),
        n.tells(x.f.values(), x.who.nodes@[b].chip as int, told) && lists_told(
            x.held(),
            (b, Some(2int), 3),
            told,
        ),
        head_right(x.held(), b, ProvedOperator::BlockScores, words, n.rows),
        attr_words(words) == n.words_on(x.who.nodes@[b].chip as int),
        operand_right(x.held(), asked, b, 0, OperandMeaning::Rows((x.f.values().m)(n.flat))),
        operand_right(x.held(), asked, b, 1, OperandMeaning::Rows((x.f.values().m)(n.weights))),
    ensures
        node_right(x.held(), asked, b),
{
    reveal(ProvedOperator::stands);
    let (h, f) = (x.held(), x.f.values());
    let (one, two) = (OperandMeaning::Rows((f.m)(n.flat)), OperandMeaning::Rows((f.m)(n.weights)));
    lemma_has_types(x.steps);
    reveal(node_right);
    assert forall|u: Lowered| #[trigger] h.given(u, asked, b) implies u.node_owed(b) by {
        assert(h.is_unit(u)) by {
            reveal(HeldAgainst::given);
        }
        lemma_unit(h, u);
        lemma_tables_of(x, (n, g), (u, b));
        assert(is_found(u, b, 0, one) && is_found(u, b, 1, two)) by {
            reveal(operand_right);
        }
        reveal(head_right);
        reveal(lists_told);
        assert(u.nodes[b].m == (f.m)(n.score));
        lemma_scores_owe(n, f, (g, told), u, b);
    }
}

} // verus!
