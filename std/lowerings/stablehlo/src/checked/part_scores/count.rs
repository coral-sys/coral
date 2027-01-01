//! **How many entries a chip's part of a search has** ([`LoweringNote::PartCount`],
//! `check_part_count`): the contract's node `coral/entries-of-part` of the chip, over the one list
//! of scales that its scores read too. What the entries are is not asked, only how many the row
//! has; so nothing of the bytes of the codes is, and no number of a score.
//!
//! The list is found as for the scores: a port over the index where it lay before the launch, or a
//! port that goes on with the step's own entries. Either way the program knows the list's length
//! (`count_told`), and the value counts the places that have one of the entries.
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::attended::is_array;
#[cfg(verus_keep_ghost)]
use super::super::blocks::lemma_has_types;
use super::super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::super::entries::counted::lemma_word_there;
use super::super::entries_kept::same_lies;
use super::super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
#[cfg(verus_keep_ghost)]
use super::super::held::node_right; // the contract's own word of that name is another
use super::super::nodes::check_head;
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::param_sum;
#[cfg(verus_keep_ghost)]
use super::super::scores_behind::told_behind;
#[cfg(verus_keep_ghost)]
use super::super::unit::{SeenAs, ValueSeen};
use super::behind::{check_scales, find_goes, find_stores, runs_seen};
#[cfg(verus_keep_ghost)]
use super::behind::{lemma_scales_unit, lemma_wide, node_of, read_of};
use super::{find_in_memory, find_tables, goes_on_with_own, served_by, FoundTables, PartScoresNote};
#[cfg(verus_keep_ghost)]
use super::{are_tables, lemma_run_asked, lemma_tables_of, lemma_who_is, lists_told};
#[cfg(verus_keep_ghost)]
use crate::builder::part_of;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, num::*, ops::*, unit::*, HloMeaning, RunStart};
use crate::proofs::{operators::ProvedOperator, rows::ListMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    counted_list::counted_up,
    entries_shown::EntryTables,
    operators::{lemma_is_operator, stands_for},
    paged_port::word_of,
    part_counted::*,
    rows::*,
    search_list::*,
    search_places::*,
    search_told::*,
    shared_rows::lemma_part_number,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::EntriesOfPart;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::kernel_contract::{body_ins, item_inputs},
    model::eval::Tensor,
};
use vstd::prelude::*;

verus! {

/// `value` is on each chip how many entries the part of the scores `of` has, one number a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PartCountNote {
    /// The scores.
    pub of: PartScoresNote,
    /// The count.
    pub value: Val,
}

impl PartCountNote {
    /// The operator's words on chip `p`.
    pub(crate) open spec fn words_on(self, p: int) -> Seq<nat> {
        seq![self.of.each as nat, self.of.parts as nat, p as nat, self.of.places as nat]
    }

    /// The note is true of a module with these values.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let n = self.of;
        &&& n.holds(b) && b.has(self.value) && n.places <= 0x100_0000
        &&& b.ty(self.value) == (Ty { element: Element::F32, shape: seq![n.rows, 1] })
        &&& (b.m)(self.value) == counted_up((b.m)(n.seen), (n.rows, n.places))
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        self.of.lemma_kept(now, was);
        reveal(ModuleValues::keep);
        assert(was.has(self.value) && was.has(self.of.seen));
    }
}

// ---------------------------------------------------------------- What it is told
/// **The one list of a node that counts**: the operand at `at` is the list `l`, and the program
/// knows of each row how many entries that has.
#[verifier::opaque]
spec fn count_told(
    h: HeldAgainst,
    (b, at): (int, int),
    (closed, l): (HloMeaning, ListMeaning),
) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> {
            &&& u.operand_is(b, at, OperandMeaning::List(Element::F32, l))
            &&& counts_list(u, b, (closed, l), u.nodes[b].chip)
        }
}

/// In each row that node `b` is asked for, `closed` is how many members `l` has.
#[verifier::opaque]
pub(super) open spec fn counts_list(
    u: Lowered,
    b: int,
    (closed, l): (HloMeaning, ListMeaning),
    c: int,
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) ==> index_at(closed(u.start(r)), c, i) == HloNum::Int(l(u.start(r), c, i).len() as int)
}

/// Who is told each row's entries is told how many they are.
proof fn lemma_told_counts(h: HeldAgainst, (b, at): (int, int), x: IndexTold)
    requires
        lists_told(h, (b, None, at), x),
    ensures
        count_told(h, (b, at), (x.closed, x.scales)),
{
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies u.operand_is(
        b,
        at,
        OperandMeaning::List(Element::F32, x.scales),
    ) && counts_list(u, b, (x.closed, x.scales), u.nodes[b].chip) by {
        reveal(lists_told);
        reveal(index_told);
        reveal(counts_list);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
                r,
                i,
                b,
            ) implies index_at((x.closed)(u.start(r)), u.nodes[b].chip, i) == HloNum::Int(
            (x.scales)(u.start(r), u.nodes[b].chip, i).len() as int,
        ) by {
            let at = (u.start(r), u.nodes[b].chip, i);
            assert(x.row_told(at));
            let given = x.listed(at);
            assert(index_has(x.z, x.index, (at.0, at.1), (x.who)(at.0, i), given));
            reveal(index_has);
            assert(given.codes.len() == given.scales.len() && given.scales == (x.scales)(
                at.0,
                at.1,
                i,
            ));
        }
    }
    reveal(count_told);
}

// ---------------------------------------------------------------- Why it owes nothing
/// A text has room for as many entries as a row may read.
proof fn lemma_has_room_for(
    n: PartScoresNote,
    f: ModuleValues,
    g: FoundTables,
    u: Lowered,
    (c, long): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        u.happened(r) && u.item(r, i) && i < n.rows,
        index_at((f.m)(n.closed)(u.start(r)), c, i) == HloNum::Int(long),
    ensures
        long <= n.pages * n.parts * n.each,
{
    let t = g.t.tables();
    lemma_run_asked(u, g, n, r);
    lemma_who_is(n, f, g, u, c, (r, i));
    let q = n.who(f, c)(u.start(r), i);
    assert(t.has_row(r.m0, r.args, i, q) && t.sound(r.m0, r.args));
    reveal(EntryTables::sound);
    assert(element_bytes(r.m0, t.closed.begins(r.args), t.closed.element, i) is Some);
    lemma_word_there(u, ((f.m)(n.closed), g.t.closed), (c, n.rows, i), r);
}

/// What the program knows of one row: how many entries the contract lists for it.
proof fn lemma_row_known(
    n: PartScoresNote,
    f: ModuleValues,
    (g, l): (FoundTables, ListMeaning),
    u: Lowered,
    (b, c): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        u.happened(r) && u.item(r, i) && i < n.rows,
        counts_list(u, b, ((f.m)(n.closed), l), c),
        u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        ({
            let all = l(u.start(r), c, i).len();
            &&& index_at((f.m)(n.closed)(u.start(r)), c, i) == HloNum::Int(all as int)
            &&& all <= n.pages * n.parts * n.each
        }),
{
    let all = l(u.start(r), c, i).len();
    assert(index_at((f.m)(n.closed)(u.start(r)), c, i) == HloNum::Int(all as int)) by {
        reveal(counts_list);
    }
    lemma_has_room_for(n, f, g, u, (c, all as int), (r, i));
}

/// One row of one run: how many entries its part has.
proof fn lemma_row_counted(
    n: PartCountNote,
    (value, closed, l): (HloMeaning, HloMeaning, ListMeaning),
    u: Lowered,
    c: int,
    (r, i): (ProgramLaunch, int),
)
    requires
        scores_fit(n.of.sizes(), n.of.of_index()) && n.of.places <= 0x100_0000,
        value == counted_up(
            seen_entries(places_text(n.of.sizes(), n.of.of_index()), (closed, part_of(1))),
            (n.of.rows, n.of.places),
        ),
        u.happened(r) && 0 <= i < n.of.rows && 0 <= c < n.of.parts,
        index_at(closed(u.start(r)), c, i) == HloNum::Int(l(u.start(r), c, i).len() as int),
        l(u.start(r), c, i).len() <= n.of.pages * n.of.parts * n.of.each,
    ensures
        lowers_at::<EntriesOfPart>(
            n.words_on(c),
            seq![OperandMeaning::List(Element::F32, l)],
            value,
            u.start(r),
            c,
            i,
        ),
{
    let w = u.start(r);
    lemma_own_run(u, r);
    lemma_part_number(w, c, Seq::empty());
    lemma_count_is_the_parts(
        n.words_on(c),
        (n.of.sizes(), n.of.of_index()),
        (closed, part_of(1)),
        (Element::F32, l),
        (w, c),
        (c, i),
    );
}

/// **A node that counts a part's entries owes nothing**, where its list tells each row's entries.
proof fn lemma_count_owes(
    n: PartCountNote,
    f: ModuleValues,
    (g, l): (FoundTables, ListMeaning),
    u: Lowered,
    b: int,
)
    requires
        n.holds(f) && g.sized(n.of) && f.chips == u.p.chips,
        g.there(n.of, f, u, u.nodes[b].chip) && g.said(u.k.events[0].int_pre, n.of),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        counts_list(u, b, ((f.m)(n.of.closed), l), u.nodes[b].chip),
        has_its_rows(u, b, n.of.rows as int, f.ty(n.value)) && u.nodes[b].m == (f.m)(n.value),
        stands_for::<EntriesOfPart>(u.sem.policy, u.k.body[b].op, n.words_on(u.nodes[b].chip)),
        u.k.body[b].args.len() == 1,
        u.operand_is(b, 0, OperandMeaning::List(Element::F32, l)),
    ensures
        u.node_owed(b),
{
    let c = u.nodes[b].chip;
    let (words, xs) = (n.words_on(c), seq![OperandMeaning::List(Element::F32, l)]);
    lemma_is_operator::<EntriesOfPart>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, n.of.rows as int, f.ty(n.value));
    assert(0 <= c < u.p.chips && 0 <= b < u.k.body.len());
    assert(lowers_in_runs::<EntriesOfPart>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<EntriesOfPart>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            c,
            i,
        ) by {
            assert(i < n.of.rows) by {
                reveal(fewer_items);
            }
            lemma_row_known(n.of, f, (g, l), u, (b, c), (r, i));
            lemma_row_counted(n, ((f.m)(n.value), (f.m)(n.of.closed), l), u, c, (r, i));
        }
    }
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(a == 0);
    }
    lemma_node_in_runs::<EntriesOfPart>(u, b, words, n.of.rows as int, xs);
}

// ---------------------------------------------------------------- The check
/// **The one list of the node that counts a part's entries, behind the step's own stores**, and
/// that the program knows its length. What the entries are is not asked.
///
/// # Errors
/// What of the stores or of the operand is another, by its name.
fn find_count_behind(x: NodesAsked<'_>, b: usize, (n, g): (&PartScoresNote, &FoundTables)) -> (r:
    Result<Ghost<ListMeaning>, No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        are_tables(x, *n, *g, x.who.nodes@[b as int].chip as int),
        x.asked.contract.body@[b as int].args@.len() == 1,
    ensures
        r matches Ok(l) ==> count_told(x.held(), (b as int, 0), ((x.f.values().m)(n.closed), l@)),
{
    let chip = x.who.nodes[b].chip;
    let d = find_stores(x, chip, (n, g))?;
    let (_, of_scales) = runs_seen(n, &d);
    let scales = find_goes(x, (b, 0), g, &of_scales)?;
    check_scales(x, b, &d, &scales)?;
    let ghost node = node_of(x, scales.body as int);
    let ghost l = told_behind(
        (d.s, x.f.values()),
        read_of(*n, x.f.values(), (node, node), chip as int),
        (g.t, d.lie),
    ).scales;
    proof {
        let h = x.held();
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies u.operand_is(
            b as int,
            0,
            OperandMeaning::List(Element::F32, l),
        ) && counts_list(u, b as int, ((x.f.values().m)(n.closed), l), u.nodes[b as int].chip) by {
            lemma_unit(h, u);
            lemma_tables_of(x, (*n, *g), (u, b as int));
            assert(node == u.nodes[scales.body as int].m);
            lemma_wide(h, u, (scales.body as int, 1));
            lemma_scales_unit(x, (*n, *g, d), (0, scales), (u, b as int), (node, node));
        }
        reveal(count_told);
    }
    Ok(Ghost(l))
}

/// **The one list of the node**, wherever its index lies.
///
/// # Errors
/// What of the ports, of the stores or of the operand is another, by its name.
fn find_list(x: NodesAsked<'_>, b: usize, (n, g): (&PartScoresNote, &FoundTables)) -> (r: Result<
    Ghost<ListMeaning>,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        are_tables(x, *n, *g, x.who.nodes@[b as int].chip as int),
        x.asked.contract.body@[b as int].args@.len() == 1,
    ensures
        r matches Ok(l) ==> count_told(x.held(), (b as int, 0), ((x.f.values().m)(n.closed), l@)),
{
    if goes_on_with_own(x, (b, 0)) {
        return find_count_behind(x, b, (n, g));
    }
    let Ghost(told) = find_in_memory(x, (b, None, 0), (n, g))?;
    proof {
        lemma_told_counts(x.held(), (b as int, 0), told);
    }
    Ok(Ghost(told.scales))
}

/// A node with this head and this list is right.
proof fn lemma_count_right(
    x: NodesAsked<'_>,
    b: int,
    (n, g): (PartCountNote, FoundTables),
    l: ListMeaning,
    (asked, words): (Seq<PortAsked>, Seq<u64>),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        !x.held().is_everywhere(b) && x.held().tokens_of(b) is None && !x.held().is_drawn(b),
        x.who.nodes@[b].at == (ValueSeen { value: n.value, bits_of: None, of: SeenAs::Itself }),
        x.who.nodes@[b].chip < x.f.it().chips && x.asked.contract.body@[b].args@.len() == 1,
        are_tables(x, n.of, g, x.who.nodes@[b].chip as int),
        count_told(x.held(), (b, 0), ((x.f.values().m)(n.of.closed), l)),
        head_right(x.held(), b, ProvedOperator::EntriesOfPart, words, n.of.rows),
        attr_words(words) == n.words_on(x.who.nodes@[b].chip as int),
    ensures
        node_right(x.held(), asked, b),
{
    reveal(ProvedOperator::stands);
    let (h, f) = (x.held(), x.f.values());
    lemma_has_types(x.steps);
    reveal(node_right);
    assert forall|u: Lowered| #[trigger] h.given(u, asked, b) implies u.node_owed(b) by {
        assert(h.is_unit(u)) by {
            reveal(HeldAgainst::given);
        }
        lemma_unit(h, u);
        lemma_tables_of(x, (n.of, g), (u, b));
        reveal(head_right);
        reveal(count_told);
        assert(u.nodes[b].m == (f.m)(n.value));
        lemma_count_owes(n, f, (g, l), u, b);
    }
}

/// The same of the note's own words.
fn check_count(
    x: NodesAsked<'_>,
    b: usize,
    n: &PartCountNote,
    Ghost(asked): Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        !x.held().is_everywhere(b as int) && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        r is Ok ==> node_right(x.held(), asked, b as int),
{
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    let chip = x.who.nodes[b].chip;
    let words = [n.of.each, n.of.parts, chip, n.of.places];
    check_head(x, b, ProvedOperator::EntriesOfPart, &words, n.of.rows, n.value)?;
    if x.asked.contract.body[b].args.len() != 1 {
        return Err("a count that is not of one list of entries");
    }
    let Some(served) = served_by(x, (b, 0)) else {
        return Err("a step whose requests no number of the launch counts");
    };
    let g = find_tables(x, &n.of, (chip, served))?;
    let list = find_list(x, b, (&n.of, &g))?;
    proof {
        assert(attr_words(words@) =~= n.words_on(chip as int));
        lemma_count_right(x, b as int, (*n, g), list@, (asked, words@));
    }
    Ok(())
}

/// **Whether node `b` is how many entries the chip's part has, as its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_part_count(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    Ghost(asked): Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is PartCount && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None && !x.held().is_drawn(b as int),
    ensures
        r is Ok ==> node_right(x.held(), asked, b as int),
{
    let n = match note {
        LoweringNote::PartCount(n) => n,
        _ => return Err("a node whose note is no count of entries"),
    };
    assert(n.holds(x.f.values())) by {
        reveal(LoweringNote::holds);
    }
    check_count(x, b, n, Ghost(asked))
}

// ---------------------------------------------------------------- For who reads the count
/// What node `b` takes for item `i`.
pub(crate) open spec fn given_to(u: Lowered, (r, i): (ProgramLaunch, int), b: int) -> Seq<
    Seq<Tensor>,
> {
    body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b)
}

/// **The one list that node `b` takes has in each row as many members as the table at `at` says**.
/// The contract has that table once for all chips.
#[verifier::opaque]
pub(crate) open spec fn counts_by_table(u: Lowered, b: int, at: Lies) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) ==> given_to(u, (r, i), b).len() == 1 && given_to(u, (r, i), b)[0].len() == word_of(
            at.array(),
            r.m0,
            r.args,
            i,
        )
}

/// The table has a number for each row of a run, one of the rows that the program has.
proof fn lemma_closed_there(
    (n, f): (PartScoresNote, ModuleValues),
    g: FoundTables,
    u: Lowered,
    c: int,
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && g.said(u.k.events[0].int_pre, n),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        u.happened(r) && u.item(r, i),
    ensures
        0 <= i < n.rows,
        element_bytes(r.m0, g.t.closed.array().begins(r.args), g.t.closed.element, i) is Some,
{
    let t = g.t.tables();
    lemma_run_asked(u, g, n, r);
    lemma_who_is(n, f, g, u, c, (r, i));
    let q = n.who(f, c)(u.start(r), i);
    assert(t.has_row(r.m0, r.args, i, q) && t.sound(r.m0, r.args));
    reveal(EntryTables::sound);
}

/// A node that takes one list takes as many members as that has.
proof fn lemma_one_list_taken(u: Lowered, (b, l): (int, ListMeaning), (r, i): (ProgramLaunch, int))
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 1,
        u.operand_is(b, 0, OperandMeaning::List(Element::F32, l)),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        given_to(u, (r, i), b).len() == 1,
        given_to(u, (r, i), b)[0].len() == l(u.start(r), u.nodes[b].chip, i).len(),
{
    reveal(tensors_at);
    let (w, c, xs) = (u.start(r), u.nodes[b].chip, seq![OperandMeaning::List(Element::F32, l)]);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(a == 0);
    }
    lemma_what_it_takes(u, b, xs, (r, i));
    assert(tensors_at(xs[0], w, c, i) is Some) by {
        reveal(all_known);
    }
    assert(given_to(u, (r, i), b)[0] == list_of(l(w, c, i)));
    reveal(list_of);
}

/// Who knows the list by the program's own numbers knows it by the table.
proof fn lemma_counts_by_table(
    (n, f): (PartScoresNote, ModuleValues),
    (g, l): (FoundTables, ListMeaning),
    u: Lowered,
    b: int,
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, u.nodes[b].chip),
        g.said(u.k.events[0].int_pre, n) && 0 <= b < u.k.body.len(),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows),
        counts_list(u, b, ((f.m)(n.closed), l), u.nodes[b].chip),
        u.k.body[b].args.len() == 1,
        u.operand_is(b, 0, OperandMeaning::List(Element::F32, l)),
    ensures
        counts_by_table(u, b, g.t.closed),
{
    let (c, closed, at) = (u.nodes[b].chip, (f.m)(n.closed), g.t.closed);
    assert(is_array(u, closed, at, c, seq![n.rows]) && at.element is I32);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies given_to(u, (r, i), b).len() == 1 && given_to(u, (r, i), b)[0].len() == word_of(
        at.array(),
        r.m0,
        r.args,
        i,
    ) by {
        lemma_closed_there((n, f), g, u, c, (r, i));
        lemma_word_there(u, (closed, at), (c, n.rows, i), r);
        lemma_one_list_taken(u, (b, l), (r, i));
        reveal(counts_list);
    }
    reveal(counts_by_table);
}

/// **Whether node `b` counts one list that is as long in each row as the table at `at` says**, by
/// the note that it has.
///
/// # Errors
/// What of the node or of its list is another, by its name.
pub(crate) fn check_counts_by_table(x: NodesAsked<'_>, b: usize, at: &Lies) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> counts_by_table(u, b as int, *at),
{
    let (seen, notes) = (&x.who.nodes[b], x.f.notes());
    let unnoted = "a count of entries that has no note";
    if seen.note >= notes.len() {
        return Err(unnoted);
    }
    let LoweringNote::PartCount(n) = &notes[seen.note] else {
        return Err(unnoted);
    };
    proof {
        reveal(all_hold);
        assert(notes@[seen.note as int].holds(x.f.values()));
        reveal(LoweringNote::holds);
    }
    if seen.chip >= x.f.module().chips {
        return Err("a node on a chip that the mesh has not");
    }
    if x.asked.contract.body[b].args.len() != 1 {
        return Err("a count that is not of one list of entries");
    }
    let Some(served) = served_by(x, (b, 0)) else {
        return Err("a step whose requests no number of the launch counts");
    };
    let g = find_tables(x, &n.of, (seen.chip, served))?;
    let list = find_list(x, b, (&n.of, &g))?;
    if !same_lies(&g.t.closed, at) {
        return Err("entries that are counted by another table than the one that says them");
    }
    proof {
        let (h, f) = (x.held(), x.f.values());
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies counts_by_table(
            u,
            b as int,
            *at,
        ) by {
            lemma_unit(h, u);
            lemma_tables_of(x, (n.of, g), (u, b as int));
            reveal(count_told);
            lemma_counts_by_table((n.of, f), (g, list@), u, b as int);
        }
    }
    Ok(())
}

} // verus!
