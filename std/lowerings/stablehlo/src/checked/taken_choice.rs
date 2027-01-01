//! **The entries that an attention is told were taken are what the choice of the same step took**
//! (`check_taken_choice`). `coral/attend-taken-blocks` reads each entry whose bit is set in a row's
//! words, and its text asks of these words, for every row of a request (`Truths::right`): that
//! they are whole numbers of 32 bits, that none of their bits stands for an entry past the row's
//! closed ones, and that no more are set than the text has room for.
//!
//! No contract asks that of the words, for they are no argument of the launch: they are the value
//! of an earlier node. So it is shown from what that node is, a `coral/choice-by-scores` of a list
//! for each part of the index. Each list ends with the count of the part's entries, and a node
//! `coral/entries-of-part` made that count from as many entries as the contract's table of closed
//! blocks says. A scored place behind the count is never taken, whatever stands there.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::entries::counted::lemma_word_there;
#[cfg(verus_keep_ghost)]
use super::held::{lemma_row_stands, lemma_unit, HeldAgainst, PortAsked};
use super::held::NodesAsked;
use super::nodes::{is_everywhere, same_operator};
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::part_scores::count::{counts_by_table, given_to};
use super::part_scores::count::check_counts_by_table;
use super::step_entries::{EntriesNamed, TablesFound};
#[cfg(verus_keep_ghost)]
use super::step_entries::{lemma_run_asked, lemma_step_tables_of, lemma_who_is, tables_found};
use crate::builder::fits::same_shape;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::element_bytes, num::*, ops::*, requests::*, unit::*, wire::*, HloMeaning, RunStart,
};
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::{has_row_of, on_every_chip},
    block_rounds::at2,
    compose::*,
    entries_shown::EntryTables,
    entries_told::Truths,
    operators::stands_for,
    paged_port::word_of,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, OpClass, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    choice_by_scores::{
        self as scored, choice_by_scores_exact, entries_of_part_exact, how_many::*, law::closed::*,
        takes_entry, ChoiceByScores, EntriesOfPart,
    },
    copy::{concat_exact, Concat},
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::Operand, model::eval::Tensor};
#[cfg(verus_keep_ghost)]
use vstd::{arithmetic::power2::pow2, set_lib::set_int_range};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// The choice that an attention reads, and how large it is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChoiceSeen {
    /// The node that chose.
    pub node: usize,
    /// Its value, `[rows, many]`: the words, 32 truths in each.
    pub value: Val,
    /// Words of a row.
    pub many: u64,
    /// So many entries it takes of a row at the most.
    pub most: u64,
    /// The parts that the index has, each with a list.
    pub parts: u64,
    /// The places of a list.
    pub places: u64,
}

impl ChoiceSeen {
    /// The operator's words.
    pub(crate) open spec fn words(self) -> Seq<nat> {
        seq![self.parts as nat, self.most as nat, 32, self.places as nat]
    }

    /// The words of a row have a truth for each place of each part.
    pub(crate) open spec fn sized(self) -> bool {
        &&& 1 <= self.parts && 1 <= self.places && self.places % 32 == 0
        &&& self.parts * self.places == 32 * self.many
    }

    /// **What the attention is told**: these words, so many of a row, and the most that are taken.
    pub(crate) open spec fn truths(self, f: ModuleValues) -> Truths {
        Truths { words: (f.m)(self.value), many: self.many as int, most: self.most as nat }
    }
}

/// **The words are right in each row that node `b` rests on**, on chip `c`: with as many entries as
/// the table at `at` says are closed there.
#[verifier::opaque]
pub(crate) open spec fn truths_stand(u: Lowered, v: Truths, at: Lies, b: int, c: int) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.request_known(r, i, b) ==> v.right(
            (u.start(r), c),
            i,
            word_of(at.array(), r.m0, r.args, i),
        )
}

// ---------------------------------------------------------------- The nodes behind it
/// Node `b` of the unit is an operator of exact results, with these words.
spec fn is_op<A: OpSpec>(u: Lowered, b: int, words: Seq<nat>) -> bool {
    &&& 0 <= b < u.k.body.len() && A::class(words) is Exact
    &&& stands_for::<A>(u.sem.policy, u.k.body[b].op, words)
}

/// What the unit has for node `b` in item `i`, on the node's own chip.
spec fn value_of(u: Lowered, (r, i): (ProgramLaunch, int), b: int) -> Tensor {
    row_of((u.nodes[b].m)(u.start(r)), u.nodes[b].chip, i)
}

/// **Operand `p` of node `j` is the list of part `p`**: its scores, whoever made them, and behind
/// them how many entries of the row are the part's.
#[verifier::opaque]
spec fn is_part_list(u: Lowered, j: int, parts: u64, places: u64, p: int, at: Lies) -> bool {
    let l = u.k.body[j].args[p]->Body_0 as int;
    let (args, k) = (u.k.body[l].args, u.k.body[l].args[1]->Body_0 as int);
    &&& u.k.body[j].args[p] is Body && l < j && is_op::<Concat>(u, l, seq![1, places as nat, 1])
    &&& args.len() == 2 && args[0] is Body && args[0]->Body_0 < l && args[1] is Body && k < l
    &&& is_op::<EntriesOfPart>(u, k, seq![32, parts as nat, p as nat, places as nat])
    &&& u.k.body[k].args.len() == 1 && counts_by_table(u, k, at)
}

/// **Node `j` is the choice of the lists of all parts.**
spec fn is_choice(u: Lowered, j: int, s: ChoiceSeen, at: Lies) -> bool {
    &&& s.sized() && is_op::<ChoiceByScores>(u, j, s.words())
    &&& u.k.body[j].args.len() == s.parts
    &&& forall|p: int| 0 <= p < s.parts ==> #[trigger] is_part_list(u, j, s.parts, s.places, p, at)
}

// ---------------------------------------------------------------- One row
/// A node of exact results that is known has the operator's value.
proof fn lemma_exact_value<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_op::<A>(u, b, words) && u.node_known(r, i, b),
    ensures
        A::exact(words, given_to(u, (r, i), b)) == Some(value_of(u, (r, i), b)),
{
    let (op, ins, out) = (u.k.body[b].op, given_to(u, (r, i), b), value_of(u, (r, i), b));
    assert(u.unit(r).body_values[(i, b)] == out);
    assert((u.exact().policy.rel)(op, ins, out));
    reveal(stands_for);
    assert((u.sem.policy.exact)(op, ins) == A::exact(words, ins));
    assert((u.sem.policy.rel)(op, ins, out) == acceptable::<A>(words, ins, out));
}

/// An operand that is an earlier node's value.
proof fn lemma_given_node(u: Lowered, (r, i): (ProgramLaunch, int), (b, a, k): (int, int, int))
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len(),
        u.k.body[b].args[a] == Operand::Body(k as nat) && 0 <= k < u.k.body.len(),
    ensures
        given_to(u, (r, i), b)[a] == seq![value_of(u, (r, i), k)],
{
    assert(u.unit(r).body_values[(i, k)] == value_of(u, (r, i), k));
}

/// What is known of a request up to one node is known up to each before it.
proof fn lemma_known_before(u: Lowered, (r, i): (ProgramLaunch, int), (b, d): (int, int))
    requires
        u.request_known(r, i, b) && 0 <= d < b,
    ensures
        u.item(r, i) && u.node_known(r, i, d) && u.nodes_known(r, i, d),
        u.sources_known(r, i, d),
{
    reveal(Lowered::request_known);
    assert(u.request_known(r, i, d + 1)) by {
        assert forall|h: int| #[trigger] rows_with(u.k, u.unit(r), i, h) implies u.item(r, h)
            && u.nodes_known(r, h, d + 1) && none_left_out(
            u.exact(),
            u.ops,
            u.k,
            u.unit(r),
            h,
            d + 1,
        ) by {
            assert(u.nodes_known(r, h, b));
            reveal(none_left_out);
            reveal(Lowered::nodes_known);
        }
    }
    lemma_known_with(u, r, i, d);
}

/// So many entries, of which nothing is said.
spec fn so_many(n: nat) -> Seq<Tensor> {
    Seq::new(n, |j: int| Seq::<real>::empty())
}

/// The scores and the count that list `p` of node `j` is joined of.
spec fn joined_of(u: Lowered, (r, i): (ProgramLaunch, int), j: int, p: int) -> (Tensor, Tensor) {
    let args = u.k.body[u.k.body[j].args[p]->Body_0 as int].args;
    (value_of(u, (r, i), args[0]->Body_0 as int), value_of(u, (r, i), args[1]->Body_0 as int))
}

/// What is joined of a row of `places` numbers and one behind it has so many of the first.
proof fn lemma_first_fills(places: nat, (x, y): (Tensor, Tensor), out: Tensor)
    requires
        Concat::exact(seq![1, places, 1], seq![seq![x], seq![y]]) == Some(out),
    ensures
        x.len() == places,
{
    reveal(concat_exact);
    let (two, ins) = (seq![1nat, places, 1], seq![seq![x], seq![y]]);
    assert(ins[0][0].len() == two[0] * two[1]);
    assert(two[0] * two[1] == places) by {
        assert(two[0] == 1 && two[1] == places);
        vstd::arithmetic::mul::lemma_mul_basics(places as int);
    }
}

/// **A list that is joined of two values has a number of the first for each place.**
proof fn lemma_joined_list(
    u: Lowered,
    (r, i): (ProgramLaunch, int),
    (l, q, k): (int, int, int),
    places: nat,
)
    requires
        is_op::<Concat>(u, l, seq![1, places, 1]) && u.node_known(r, i, l),
        u.k.body[l].args.len() == 2 && 0 <= q < u.k.body.len() && 0 <= k < u.k.body.len(),
        u.k.body[l].args[0] == Operand::Body(q as nat),
        u.k.body[l].args[1] == Operand::Body(k as nat),
    ensures
        value_of(u, (r, i), q).len() == places,
        Concat::exact(
            seq![1, places, 1],
            seq![seq![value_of(u, (r, i), q)], seq![value_of(u, (r, i), k)]],
        ) == Some(value_of(u, (r, i), l)),
{
    let (x, y) = (value_of(u, (r, i), q), value_of(u, (r, i), k));
    let (two, ins) = (seq![1nat, places, 1], seq![seq![x], seq![y]]);
    lemma_given_node(u, (r, i), (l, 0, q));
    lemma_given_node(u, (r, i), (l, 1, k));
    lemma_exact_value::<Concat>(u, l, two, (r, i));
    assert(given_to(u, (r, i), l) =~= ins);
    lemma_first_fills(places, (x, y), value_of(u, (r, i), l));
}

/// **A count is made of as many entries as the table says**: what they are is not read.
proof fn lemma_count_made(
    u: Lowered,
    (r, i): (ProgramLaunch, int),
    (k, n): (int, int),
    four: Seq<nat>,
    at: Lies,
)
    requires
        is_op::<EntriesOfPart>(u, k, four) && u.node_known(r, i, k),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, k) && u.nodes_known(r, i, k),
        counts_by_table(u, k, at) && n == word_of(at.array(), r.m0, r.args, i),
    ensures
        0 <= n,
        EntriesOfPart::exact(four, seq![so_many(n as nat)]) == Some(value_of(u, (r, i), k)),
{
    let given = given_to(u, (r, i), k);
    lemma_exact_value::<EntriesOfPart>(u, k, four, (r, i));
    assert(given.len() == 1 && given[0].len() == n) by {
        reveal(counts_by_table);
    }
    reveal(entries_of_part_exact);
}

/// The nodes that the list of part `p` is made by: the join, the scores and the count.
proof fn lemma_nodes_of_list(u: Lowered, j: int, s: ChoiceSeen, p: int, at: Lies) -> (r: (
    int,
    int,
    int,
))
    requires
        is_part_list(u, j, s.parts, s.places, p, at) && 0 <= j < u.k.body.len(),
    ensures
        ({
            let (l, q, k) = r;
            &&& u.k.body[j].args[p] == Operand::Body(l as nat) && 0 <= l < j && 0 <= q < l && 0 <= k
                < l
            &&& is_op::<Concat>(u, l, seq![1, s.places as nat, 1]) && u.k.body[l].args.len() == 2
            &&& u.k.body[l].args[0] == Operand::Body(q as nat)
            &&& u.k.body[l].args[1] == Operand::Body(k as nat)
            &&& is_op::<EntriesOfPart>(u, k, seq![32, s.parts as nat, p as nat, s.places as nat])
            &&& counts_by_table(u, k, at)
        }),
{
    reveal(is_part_list);
    let l = u.k.body[j].args[p]->Body_0 as int;
    (l, u.k.body[l].args[0]->Body_0 as int, u.k.body[l].args[1]->Body_0 as int)
}

/// Of the three values that the nodes of a list have, in the words of the choice's own lemma.
proof fn lemma_joins(s: ChoiceSeen, (n, p): (nat, nat), of: (Tensor, Tensor), list: Tensor)
    requires
        of.0.len() == s.places,
        Concat::exact(seq![1, s.places as nat, 1], seq![seq![of.0], seq![of.1]]) == Some(list),
        EntriesOfPart::exact(seq![32, s.parts as nat, p, s.places as nat], seq![so_many(n)])
            == Some(of.1),
    ensures
        joins_its_count(s.words(), so_many(n), p, of, list),
{
    assert(s.words()[0] == s.parts && s.words()[3] == s.places);
}

/// **The list of a part ends with its count**, of as many entries as the table says.
proof fn lemma_list_counts(
    u: Lowered,
    (r, i): (ProgramLaunch, int),
    (b, j, p): (int, int, int),
    s: ChoiceSeen,
    at: Lies,
)
    requires
        u.happened(r) && u.request_known(r, i, b) && 0 <= j < b && 0 <= p < s.parts,
        is_part_list(u, j, s.parts, s.places, p, at) && j < u.k.body.len(),
        p < u.k.body[j].args.len(),
    ensures
        0 <= word_of(at.array(), r.m0, r.args, i),
        joins_its_count(
            s.words(),
            so_many(word_of(at.array(), r.m0, r.args, i) as nat),
            p as nat,
            joined_of(u, (r, i), j, p),
            given_to(u, (r, i), j)[p][0],
        ),
{
    let (l, q, k) = lemma_nodes_of_list(u, j, s, p, at);
    let four = seq![32nat, s.parts as nat, p as nat, s.places as nat];
    lemma_known_before(u, (r, i), (b, l));
    lemma_known_before(u, (r, i), (b, k));
    lemma_given_node(u, (r, i), (j, p, l));
    lemma_joined_list(u, (r, i), (l, q, k), s.places as nat);
    lemma_count_made(u, (r, i), (k, word_of(at.array(), r.m0, r.args, i)), four, at);
    lemma_joins(
        s,
        (word_of(at.array(), r.m0, r.args, i) as nat, p as nat),
        joined_of(u, (r, i), j, p),
        value_of(u, (r, i), l),
    );
}

/// **What the choice took of a row**: it is the operator's value, and its lists count as many
/// entries as the table says.
proof fn lemma_chosen_of(
    u: Lowered,
    (r, i): (ProgramLaunch, int),
    (b, j): (int, int),
    s: ChoiceSeen,
    at: Lies,
)
    requires
        u.happened(r) && u.request_known(r, i, b) && 0 <= j < b && is_choice(u, j, s, at),
    ensures
        0 <= word_of(at.array(), r.m0, r.args, i),
        ChoiceByScores::exact(s.words(), given_to(u, (r, i), j)) == Some(value_of(u, (r, i), j)),
        counts_closed(
            s.words(),
            given_to(u, (r, i), j),
            word_of(at.array(), r.m0, r.args, i) as nat,
        ),
{
    let n = word_of(at.array(), r.m0, r.args, i);
    let lists = given_to(u, (r, i), j);
    let pairs = Seq::new(s.parts as nat, |p: int| joined_of(u, (r, i), j, p));
    lemma_known_before(u, (r, i), (b, j));
    lemma_exact_value::<ChoiceByScores>(u, j, s.words(), (r, i));
    assert(is_part_list(u, j, s.parts, s.places, 0, at));
    lemma_list_counts(u, (r, i), (b, j, 0), s, at);
    assert forall|p: int| 0 <= p < s.words()[0] implies joins_its_count(
        s.words(),
        so_many(n as nat),
        p as nat,
        pairs[p],
        (#[trigger] lists[p])[0],
    ) by {
        assert(is_part_list(u, j, s.parts, s.places, p, at));
        lemma_list_counts(u, (r, i), (b, j, p), s, at);
    }
    lemma_joined_count_closed(s.words(), so_many(n as nat), pairs, lists);
}

// ---------------------------------------------------------------- Its bits
/// The truths of word `p`.
spec fn truths_in(s: ChoiceSeen, lists: Seq<Seq<Tensor>>, p: int) -> spec_fn(int) -> bool {
    |i: int| takes_entry(s.words(), lists, 32 * p + i)
}

/// Word `p` of a row, as the operator has it and as the program has it: one whole number.
proof fn lemma_word_as_number(
    s: ChoiceSeen,
    (lists, out): (Seq<Seq<Tensor>>, Tensor),
    (x, p): (HloNum, int),
)
    requires
        ChoiceByScores::exact(s.words(), lists) == Some(out) && 0 <= p < out.len(),
        x matches HloNum::Int(m) && out[p] == m as real,
    ensures
        0 <= x->Int_0 < 0x1_0000_0000 && x->Int_0 == out[p].floor(),
        out[p] == scored::word_of(truths_in(s, lists, p)),
{
    let on = truths_in(s, lists, p);
    assert(out[p] == scored::word_of(on)) by {
        reveal(choice_by_scores_exact);
    }
    lemma_word_fits(on);
}

/// A number of truths is laid out by words of 32.
proof fn lemma_entry_in_word(k: int, many: int)
    requires
        0 <= k < 32 * many,
    ensures
        0 <= k / 32 < many && 0 <= k % 32 < 32 && k == 32 * (k / 32) + k % 32,
{
}

/// **The words of one row are right**, where the program has them as the operator's value.
proof fn lemma_row_right(
    (s, v): (ChoiceSeen, Truths),
    (lists, out): (Seq<Seq<Tensor>>, Tensor),
    (w, c, i): (RunStart, int, int),
    closed: nat,
)
    requires
        s.sized() && v.many == s.many && v.most == s.most && closed <= 32 * s.many,
        ChoiceByScores::exact(s.words(), lists) == Some(out),
        counts_closed(s.words(), lists, closed),
        (v.words)(w).ty.element is U32 && (v.words)(w).ty.shape == seq![
            (v.words)(w).ty.shape[0],
            s.many,
        ],
        is_row((v.words)(w), c, i) && row_of((v.words)(w), c, i) == out,
    ensures
        v.right((w, c), i, closed as int),
{
    let (at, x) = ((w, c), (v.words)(w));
    assert(x.ty.shape[1] == s.many);
    assert(out.len() == s.many) by {
        reveal(row_of);
    }
    assert forall|p: int| 0 <= p < v.many implies (#[trigger] at2(x, c, i, p)) is Int && 0 <= at2(
        x,
        c,
        i,
        p,
    )->Int_0 < 0x1_0000_0000 && at2(x, c, i, p)->Int_0 == out[p].floor() && out[p]
        == scored::word_of(truths_in(s, lists, p)) by {
        assert(is_known(x.ty.element, cell(x, c, i, p))) by {
            reveal(is_row);
        }
        assert(out[p] == real_of(cell(x, c, i, p))) by {
            reveal(row_of);
        }
        lemma_word_as_number(s, (lists, out), (at2(x, c, i, p), p));
    }
    assert forall|k: int| 0 <= k < 32 * v.many implies #[trigger] v.takes(at, i, k) == takes_entry(
        s.words(),
        lists,
        k,
    ) by {
        lemma_entry_in_word(k, v.many);
        let (p, e) = (k / 32, k % 32);
        assert(at2(x, c, i, p)->Int_0 == out[p].floor());
        lemma_bit_of_word(truths_in(s, lists, p), e);
    }
    assert forall|k: int| closed <= k < 32 * v.many implies !#[trigger] v.takes(at, i, k) by {
        lemma_entry_in_word(k, v.many);
        let (p, e) = (k / 32, k % 32);
        assert(at2(x, c, i, p)->Int_0 == out[p].floor());
        lemma_no_truth_past_closed(s.words(), lists, closed, out, (p, e));
    }
    assert(v.taken(at, i) =~= entries_taken(s.words(), lists));
    assert(lists_fit_of(s, lists)) by {
        reveal(choice_by_scores_exact);
    }
    lemma_truths_of_a_row(s.words(), lists);
    reveal(Truths::right);
}

/// The lists are of the operator's sizes.
spec fn lists_fit_of(s: ChoiceSeen, lists: Seq<Seq<Tensor>>) -> bool {
    scored::lists_fit(s.words(), lists)
}

// ---------------------------------------------------------------- One unit
/// A row has no more closed entries than the pages that are listed of its request have places.
proof fn lemma_closed_fits(
    (f, n, g): (ModuleValues, EntriesNamed, TablesFound),
    u: Lowered,
    c: int,
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && u.happened(r) && u.item(r, i),
        g.said(u.k.events[0].int_pre, n) && u.k.items.words.len() == 0,
        u.k.items.linear == super::pool::flat::param_sum(g.t.rows),
    ensures
        word_of(g.t.closed.array(), r.m0, r.args, i) <= n.listed * n.page,
{
    lemma_run_asked(u, g, n, r);
    lemma_who_is(n, f, g, u, c, (r, i));
    let q = n.who(f, c)(u.start(r), i);
    assert(g.t.tables().has_row(r.m0, r.args, i, q) && g.t.tables().sound(r.m0, r.args));
    reveal(EntryTables::sound);
}

/// One row of one run.
proof fn lemma_truths_of_run(
    (f, n, g): (ModuleValues, EntriesNamed, TablesFound),
    s: ChoiceSeen,
    u: Lowered,
    (b, c): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && 0 <= c < u.p.chips,
        g.said(u.k.events[0].int_pre, n) && u.k.items.words.len() == 0,
        u.k.items.linear == super::pool::flat::param_sum(g.t.rows),
        has_types(f) && f.has(s.value) && f.ty(s.value) == (Ty {
            element: Element::U32,
            shape: seq![n.rows, s.many],
        }),
        0 <= s.node < b && u.nodes[s.node as int].m == (f.m)(s.value),
        is_choice(u, s.node as int, s, g.t.closed) && n.listed * n.page <= 32 * s.many,
        u.nodes[s.node as int].chip == c || on_every_chip(u, s.node as int),
        u.happened(r) && u.request_known(r, i, b),
    ensures
        s.truths(f).right((u.start(r), c), i, word_of(g.t.closed.array(), r.m0, r.args, i)),
{
    let (j, v, w) = (s.node as int, s.truths(f), u.start(r));
    let closed = word_of(g.t.closed.array(), r.m0, r.args, i);
    lemma_known_before(u, (r, i), (b, j));
    lemma_chosen_of(u, (r, i), (b, j), s, g.t.closed);
    lemma_closed_fits((f, n, g), u, c, (r, i));
    lemma_row_there(u, (r, i), (b, j), c);
    assert((v.words)(w).ty == f.ty(s.value)) by {
        reveal(has_types);
    }
    let took = (given_to(u, (r, i), j), value_of(u, (r, i), j));
    lemma_row_right((s, v), took, (w, c, i), closed as nat);
}

/// **The words stand in one unit**, on a chip that has the choice's rows.
proof fn lemma_truths_stand(
    (f, n, g): (ModuleValues, EntriesNamed, TablesFound),
    s: ChoiceSeen,
    u: Lowered,
    (b, c): (int, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && 0 <= c < u.p.chips,
        g.said(u.k.events[0].int_pre, n) && u.k.items.words.len() == 0,
        u.k.items.linear == super::pool::flat::param_sum(g.t.rows),
        has_types(f) && f.has(s.value) && f.ty(s.value) == (Ty {
            element: Element::U32,
            shape: seq![n.rows, s.many],
        }),
        0 <= s.node < b && u.nodes[s.node as int].m == (f.m)(s.value),
        is_choice(u, s.node as int, s, g.t.closed) && n.listed * n.page <= 32 * s.many,
        u.nodes[s.node as int].chip == c || on_every_chip(u, s.node as int),
    ensures
        truths_stand(u, s.truths(f), g.t.closed, b, c),
{
    let (v, at) = (s.truths(f), g.t.closed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.request_known(r, i, b) implies v.right(
        (u.start(r), c),
        i,
        word_of(at.array(), r.m0, r.args, i),
    ) by {
        lemma_truths_of_run((f, n, g), s, u, (b, c), (r, i));
    }
    reveal(truths_stand);
}

/// **The same by the program's own number of closed blocks**, `closed`, where that value is the
/// whole table: what the statement of the attention asks of its choice (`choice_known`).
pub(crate) proof fn lemma_truths_told(
    (f, n, g): (ModuleValues, EntriesNamed, TablesFound),
    (v, closed): (Truths, HloMeaning),
    u: Lowered,
    (b, c): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && 0 < b,
        g.said(u.k.events[0].int_pre, n) && u.k.items.words.len() == 0,
        u.k.items.linear == super::pool::flat::param_sum(g.t.rows),
        is_array(u, closed, g.t.closed, c, seq![n.rows]),
        truths_stand(u, v, g.t.closed, b, c),
        u.happened(r) && u.request_known(r, i, b),
    ensures
        v.right((u.start(r), c), i, index_at(closed(u.start(r)), c, i)->Int_0),
{
    let t = g.t.tables();
    lemma_known_before(u, (r, i), (b, 0));
    lemma_run_asked(u, g, n, r);
    lemma_who_is(n, f, g, u, c, (r, i));
    let q = n.who(f, c)(u.start(r), i);
    assert(element_bytes(r.m0, t.closed.begins(r.args), t.closed.element, i) is Some) by {
        assert(t.has_row(r.m0, r.args, i, q) && t.sound(r.m0, r.args));
        reveal(EntryTables::sound);
    }
    lemma_word_there(u, (closed, g.t.closed), (c, n.rows, i), r);
    reveal(truths_stand);
}

/// A chip that has the node, or has what every chip has, has the node's row.
proof fn lemma_row_there(u: Lowered, (r, i): (ProgramLaunch, int), (b, j): (int, int), c: int)
    requires
        u.happened(r) && u.request_known(r, i, b) && 0 <= j < b && 0 <= c < u.p.chips,
        u.nodes[j].chip == c || on_every_chip(u, j),
    ensures
        is_row((u.nodes[j].m)(u.start(r)), c, i),
        row_of((u.nodes[j].m)(u.start(r)), c, i) == value_of(u, (r, i), j),
{
    lemma_known_before(u, (r, i), (b, j));
    if u.nodes[j].chip != c {
        assert(u.request_known(r, i, j + 1)) by {
            reveal(Lowered::sources_known);
            reveal(Lowered::request_known);
            assert forall|h: int| #[trigger] rows_with(u.k, u.unit(r), i, h) implies u.item(r, h)
                && u.nodes_known(r, h, j + 1) && none_left_out(
                u.exact(),
                u.ops,
                u.k,
                u.unit(r),
                h,
                j + 1,
            ) by {
                assert(u.nodes_known(r, h, b));
                reveal(none_left_out);
                reveal(Lowered::nodes_known);
            }
        }
        assert(has_row_of(u, r, i, j, c)) by {
            reveal(on_every_chip);
        }
        reveal(has_row_of);
    }
}

// ---------------------------------------------------------------- The check
/// Node `b` is operator `of` with these words, whatever its value is.
spec fn is_node(x: NodesAsked<'_>, b: int, of: ProvedOperator, words: Seq<u64>) -> bool {
    let n = x.asked.contract.body@[b].op as int;
    &&& 0 <= b < x.who.nodes@.len() && n < x.ops@.len() && x.ops@[n].id@ == of.id()
    &&& x.ops@[n].attributes@ == words
}

/// Whether it is.
fn is_this(x: NodesAsked<'_>, b: usize, of: ProvedOperator, words: &[u64]) -> (r: bool)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r ==> is_node(x, b as int, of, words@),
{
    let op = x.asked.contract.body[b].op;
    if op >= x.ops.len() as u64 {
        return false;
    }
    let row = &x.ops[op as usize];
    match known_operator(row.id.as_str()) {
        Some(own) => same_operator(of, own) && same_shape(words, &row.attributes),
        None => false,
    }
}

/// What the operator is to a unit.
proof fn lemma_node_stands(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    (of, words): (ProvedOperator, Seq<u64>),
)
    requires
        x.right() && is_node(x, b, of, words) && x.held().is_unit(u),
    ensures
        0 <= b < u.k.body.len() && of.stands(u.sem.policy, u.k.body[b].op, attr_words(words)),
        u.k.body[b] == read_body_node(x.asked.contract.body@[b]),
{
    reveal(ProvedOperator::stands);
    lemma_unit(x.held(), u);
    lemma_row_stands(x.held(), u, x.asked.contract.body@[b].op as int, of);
}

/// The node that operand `a` of node `b` names, one before it.
fn node_named(x: NodesAsked<'_>, b: usize, a: usize) -> (r: Option<usize>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Some(j) ==> j < b && a < x.asked.contract.body@[b as int].args@.len()
            && read_operand(x.asked.contract.body@[b as int].args@[a as int]) == Operand::Body(
            j as nat,
        ),
{
    proof {
        reveal(read_operand);
    }
    let args = &x.asked.contract.body[b].args;
    if a >= args.len() {
        return None;
    }
    match &args[a] {
        OperandWire::Body(j) if *j < b as u64 => Some(*j as usize),
        _ => None,
    }
}

/// **Whether operand `p` of the choice is the list of part `p`**, with the count of its entries by
/// the table at `at`.
fn check_part_list(
    x: NodesAsked<'_>,
    (j, p): (usize, usize),
    (parts, places): (u64, u64),
    at: &Lies,
) -> (r: Result<(), No>)
    requires
        x.right() && j < x.who.nodes@.len(),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> is_part_list(u, j as int, parts, places, p as int, *at),
{
    proof {
        reveal(read_operand);
        reveal(ProvedOperator::stands);
    }
    let unjoined = "a choice over lists that are not a part's scores and its count";
    let Some(l) = node_named(x, j, p) else {
        return Err(unjoined);
    };
    let two = [1, places, 1];
    if !is_this(x, l, ProvedOperator::Concat, &two) || x.asked.contract.body[l].args.len() != 2 {
        return Err(unjoined);
    }
    let (Some(_scores), Some(k)) = (node_named(x, l, 0), node_named(x, l, 1)) else {
        return Err(unjoined);
    };
    let four = [32, parts, p as u64, places];
    if !is_this(x, k, ProvedOperator::EntriesOfPart, &four) {
        return Err("a list that does not end with the count of its part's entries");
    }
    if x.asked.contract.body[k].args.len() != 1 {
        return Err("a count that is not of one list of entries");
    }
    check_counts_by_table(x, k, at)?;
    proof {
        assert(attr_words(two@) =~= seq![1, places as nat, 1]);
        assert(attr_words(four@) =~= seq![32, parts as nat, p as nat, places as nat]);
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies is_part_list(
            u,
            j as int,
            parts,
            places,
            p as int,
            *at,
        ) by {
            lemma_unit(x.held(), u);
            assert(u.k.body[j as int] == read_body_node(x.asked.contract.body@[j as int]));
            lemma_node_stands(x, u, l as int, (ProvedOperator::Concat, two@));
            lemma_node_stands(x, u, k as int, (ProvedOperator::EntriesOfPart, four@));
            assert(u.k.body[j as int].args[p as int] == Operand::Body(l as nat));
            assert(u.k.body[l as int].args[0] == Operand::Body(_scores as nat));
            assert(u.k.body[l as int].args[1] == Operand::Body(k as nat));
            reveal(is_part_list);
        }
    }
    Ok(())
}

/// The lists of all parts are.
fn check_all_lists(x: NodesAsked<'_>, s: &ChoiceSeen, at: &Lies) -> (r: Result<(), No>)
    requires
        x.right() && s.node < x.who.nodes@.len() && s.sized(),
        is_node(
            x,
            s.node as int,
            ProvedOperator::ChoiceByScores,
            seq![s.parts, s.most, 32, s.places],
        ),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> is_choice(u, s.node as int, *s, *at),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    if x.asked.contract.body[s.node].args.len() as u64 != s.parts {
        return Err("a choice over another number of lists than the index has parts");
    }
    let many = x.asked.contract.body[s.node].args.len();
    let mut p: usize = 0;
    while p < many
        invariant
            x.right() && s.node < x.who.nodes@.len() && p <= many && many == s.parts,
            forall|u: Lowered, q: int|
                #![trigger x.held().is_unit(u), is_part_list(u, s.node as int, s.parts, s.places, q, *at)]
                x.held().is_unit(u) && 0 <= q < p ==> is_part_list(
                    u,
                    s.node as int,
                    s.parts,
                    s.places,
                    q,
                    *at,
                ),
        decreases many - p,
    {
        check_part_list(x, (s.node, p), (s.parts, s.places), at)?;
        p += 1;
    }
    proof {
        let words = seq![s.parts, s.most, 32u64, s.places];
        assert(attr_words(words) =~= s.words());
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies is_choice(
            u,
            s.node as int,
            *s,
            *at,
        ) by {
            lemma_node_stands(x, u, s.node as int, (ProvedOperator::ChoiceByScores, words));
        }
    }
    Ok(())
}

/// How large the choice at node `j` is, by its operator's words and its value's type: a row for
/// each of `rows`, and as many truths as all lists have places.
fn size_of_choice(x: NodesAsked<'_>, j: usize, rows: u64) -> (r: Result<ChoiceSeen, No>)
    requires
        x.right() && j < x.who.nodes@.len(),
    ensures
        r matches Ok(s) ==> {
            let f = x.f.values();
            &&& s.node == j && s.sized() && s.value == x.who.nodes@[j as int].at.value
            &&& x.who.nodes@[j as int].at.of is Itself && x.who.nodes@[j as int].at.bits_of is None
            &&& f.has(s.value) && f.ty(s.value) == (Ty {
                element: Element::U32,
                shape: seq![rows, s.many],
            })
            &&& is_node(
                x,
                j as int,
                ProvedOperator::ChoiceByScores,
                seq![s.parts, s.most, 32, s.places],
            )
        },
{
    let other = "taken entries that are no value of a choice by scores";
    let (op, seen) = (x.asked.contract.body[j].op, &x.who.nodes[j]);
    if op >= x.ops.len() as u64 || !seen.at.is_itself() || seen.at.bits_of.is_some() {
        return Err(other);
    }
    let words = &x.ops[op as usize].attributes;
    if words.len() != 4 {
        return Err(other);
    }
    let (parts, most, places) = (words[0], words[1], words[3]);
    let own = [parts, most, 32, places];
    if !is_this(x, j, ProvedOperator::ChoiceByScores, &own) {
        return Err(other);
    }
    let value = Val(seen.at.value.0);
    let Some(made) = x.steps.ty(value) else {
        return Err("a value that the module has not");
    };
    if made.shape.len() != 2 || made.shape[0] != rows || !matches!(made.element, Element::U32) {
        return Err("truths of other rows than the step's, or in other words than of 32 bits");
    }
    let many = made.shape[1];
    let uneven = "a choice whose lists do not fill whole words of truths";
    let (Some(all), Some(truths)) = (parts.checked_mul(places), many.checked_mul(32)) else {
        return Err(uneven);
    };
    if parts == 0 || places == 0 || places % 32 != 0 || all != truths {
        return Err(uneven);
    }
    proof {
        lemma_has_types(x.steps);
        assert(own@ =~= seq![parts, most, 32, places]);
        assert(x.f.values().ty(value).shape =~= seq![rows, many]);
    }
    Ok(ChoiceSeen { node: j, value, many, most, parts, places })
}

/// What the note of an attention says of the entries that it is told were taken.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TakenNamed {
    /// The words, `[rows, many]`.
    pub words: Val,
    /// Words of a row.
    pub many: u64,
    /// So many entries of a row the text has room for.
    pub most: u64,
}

impl TakenNamed {
    /// The truths that these words are.
    pub(crate) open spec fn truths(self, f: ModuleValues) -> Truths {
        Truths { words: (f.m)(self.words), many: self.many as int, most: self.most as nat }
    }
}

/// **Whether operand `a` of node `b` is a choice of this step whose truths are right**, by the
/// tables `g` of the step's entries, and it is the one that the note names.
///
/// # Errors
/// Truths that a port brings in; a choice of another size, or one that takes another number of
/// entries than the text has room for; lists that are counted by another table than the one of the
/// attention's entries, as that for blocks of another length is.
#[cfg_attr(
    not(verus_keep_ghost),
    allow(dead_code, reason = "the check of the attention's node asks it where the two are joined")
)]
pub(crate) fn check_taken_choice(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    t: &TakenNamed,
    (n, g): (&EntriesNamed, &TablesFound),
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.typed(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        tables_found(x, *n, *g, x.who.nodes@[b as int].chip as int),
    ensures
        r is Ok ==> {
            let f = x.f.values();
            &&& 0 < b && a < x.asked.contract.body@[b as int].args@.len() && f.has(t.words)
            &&& f.ty(t.words) == (Ty { element: Element::U32, shape: seq![n.rows, t.many] })
            &&& forall|u: Lowered, asks: Seq<PortAsked>| #[trigger]
                x.held().given(u, asks, b as int) ==> truths_stand(
                    u,
                    t.truths(f),
                    g.t.closed,
                    b as int,
                    x.who.nodes@[b as int].chip as int,
                )
        },
{
    let Some(j) = node_named(x, b, a) else {
        return Err("taken entries that no earlier node of the step gives");
    };
    let everywhere = is_everywhere(x, j);
    if x.who.nodes[j].chip != x.who.nodes[b].chip && !everywhere {
        return Err("taken entries that another chip has");
    }
    let s = size_of_choice(x, j, n.rows)?;
    if s.value.0 != t.words.0 || s.many != t.many {
        return Err("taken entries of another choice than the one that the text reads");
    }
    if s.most != t.most {
        return Err("a choice that takes another number of entries than the text has room for");
    }
    let (Some(room), Some(truths)) = (n.listed.checked_mul(n.page), s.many.checked_mul(32)) else {
        return Err("more entries of a request than a number counts");
    };
    if room > truths {
        return Err("a choice that has no truth for each entry that a request may have");
    }
    check_all_lists(x, &s, &g.t.closed)?;
    proof {
        let (h, f, c) = (x.held(), x.f.values(), x.who.nodes@[b as int].chip as int);
        lemma_has_types(x.steps);
        assert(s.value == t.words && s.truths(f) == t.truths(f));
        assert forall|u: Lowered, asks: Seq<PortAsked>| #[trigger]
            h.given(u, asks, b as int) implies truths_stand(
            u,
            t.truths(f),
            g.t.closed,
            b as int,
            c,
        ) by {
            reveal(HeldAgainst::given);
            assert(h.is_unit(u));
            lemma_unit(h, u);
            lemma_step_tables_of(x, (*n, *g), (u, b as int));
            assert(u.nodes[j as int].m == (f.m)(s.value));
            lemma_truths_stand((f, *n, *g), s, u, (b as int, c));
        }
    }
    Ok(())
}

} // verus!
