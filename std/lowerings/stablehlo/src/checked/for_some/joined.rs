//! **A join of what all chips have of a value for some items** ([`SomeOperand::Parts`]): each chip
//! makes its part of a row for the items of a list, and the text puts the parts of all chips one
//! behind the other, row by row.
//!
//! Row `k` of the join has row `k` of each chip's part, and each chip has made its own by its own
//! copy of the list. So the parts are of one item only where the list is one on all chips. That is
//! asked of the list, which has to be one argument of the program that every chip has
//! (`check_one_list`). The node is then the contract's join for every item (`check_join_node`), and
//! the text's value has its row for each item that the list names (`check_joined_one`).
//!
//! Every chip has the value, so a node of any chip may go on with it.
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
use super::super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::joined::check_list;
use super::super::origin::Steps;
use super::super::pool::is_on_every_chip;
use super::super::unit::SeenAs;
#[cfg(verus_keep_ghost)]
use super::super::unit::{is_listed_value, node_meaning};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::rows::some_right;
use super::*;
use crate::builder::same_shape;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, wire::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, for_some::*, joins::joins, module::input, operators::*,
    stored::is_argument,
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;

verus! {

// ---------------------------------------------------------------- The list
/// An argument that every chip has is one on all of them, whatever memory a run starts from.
proof fn lemma_one_argument(u: Lowered, r: ProgramLaunch, x: (int, int), ty: Ty)
    requires
        forall|c: int| 0 <= c < u.p.chips ==> #[trigger] is_argument(u.p, x, ty, c),
    ensures
        one_list(input(x.1, ty), u.start(r)),
{
    reveal(world);
    reveal(is_argument);
    reveal(one_list);
    let (w, which) = (u.start(r), input(x.1, ty));
    assert forall|c: int, d: int, k: int|
        #![trigger (which(w).at)(c, seq![k]), (which(w).at)(d, seq![k])]
        0 <= c < w.chips && 0 <= d < w.chips implies (which(w).at)(c, seq![k]) == (which(w).at)(
        d,
        seq![k],
    ) by {
        assert(is_argument(u.p, x, ty, c) && is_argument(u.p, x, ty, d));
    }
}

/// The list is one on all chips in each run of the unit.
#[verifier::opaque]
spec fn one_in_runs(h: HeldAgainst, which: HloMeaning) -> bool {
    forall|u: Lowered, r: ProgramLaunch|
        #![trigger h.is_unit(u), u.start(r)]
        h.is_unit(u) ==> one_list(which, u.start(r))
}

/// Whether the list is one argument of the program, which every chip has.
fn check_one_list(x: NodesAsked<'_>, which: Val) -> (r: Result<(), No>)
    requires
        x.right(),
    ensures
        r is Ok ==> one_in_runs(x.held(), (x.f.values().m)(which)),
{
    let other = "a join for some items by a list that is not one on all chips";
    let Some(t) = x.steps.argument(which, 0) else {
        return Err(other);
    };
    let module = x.steps.whole();
    proof {
        reveal(is_argument);
    }
    if !is_on_every_chip(module, x.steps, which, t) {
        return Err(other);
    }
    proof {
        let (h, p) = (x.held(), module.program());
        let (at, ty) = ((t as int, which.0 as int), p.takes[t as int].array.ty);
        reveal(one_in_runs);
        assert forall|u: Lowered, r: ProgramLaunch|
            #![trigger h.is_unit(u), u.start(r)]
            h.is_unit(u) implies one_list((x.f.values().m)(which), u.start(r)) by {
            assert(u.p == p) by {
                reveal(HeldAgainst::is_unit);
            }
            lemma_one_argument(u, r, at, ty);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- The node
/// What is on the chips in each run is there too where the list is asked to be one.
proof fn lemma_parts_by_one_list(u: Lowered, b: int, x: HloMeaning, which: HloMeaning)
    requires
        parts_on_chips(u, b, x),
        forall|r: ProgramLaunch| #[trigger] u.happened(r) ==> one_list(which, u.start(r)),
    ensures
        parts_on_chips(u, b, where_one_list(x, which)),
{
    reveal(tensors_at);
    let given = where_one_list(x, which);
    reveal(parts_on_chips);
    assert forall|p: int| 0 <= p < u.p.chips implies #[trigger] u.operand_on(
        b,
        p,
        OperandMeaning::Rows(given),
        p,
    ) by {
        assert(u.operand_on(b, p, OperandMeaning::Rows(x), p));
        reveal(Lowered::operand_on);
        reveal(tensor_of);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
                r,
                i,
                b,
            ) implies u.operand_there((r, i), (b, p), OperandMeaning::Rows(given), p) by {
            assert(given(u.start(r)) == x(u.start(r)));
            assert(u.operand_there((r, i), (b, p), OperandMeaning::Rows(x), p));
        }
    }
}

/// **A join for every item of what the chips have** owes nothing, and every chip has it.
proof fn lemma_join_right(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    (n, j): (SomeSeen, usize),
    from: Seq<nat>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && b <= u64::MAX && x.who.nodes@[b].at.of
            == SeenAs::ForSome(n),
        x.held().is_unit(u) && is_listed_value(*x.who, n) && 0 < n.long,
        ({
            let (s, f) = (x.who.some@[n.by as int], x.f.values());
            &&& joins_of(s) == Some(j) && j < n.by && s.of is Concat
            &&& head_right(x.held(), b, s.of, s.words@, n.items)
            &&& has_length(s.of, attr_words(s.words@), n.long as nat)
            &&& one_in_runs(x.held(), (f.m)(s.which))
        }),
        from.len() == x.f.it().chips && x.asked.contract.body@[b].args@.len() == from.len(),
        forall|q: int|
            0 <= q < from.len() ==> {
                let own = x.who.nodes@[from[q] as int];
                &&& x.asked.contract.body@[b].args@[q] == OperandWire::Body(
                    #[trigger] from[q] as u64,
                )
                &&& from[q] < b && own.chip == q && (own.at.of matches SeenAs::ForSome(m) && m.by
                    == j)
            },
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    reveal(read_operand);
    let (h, f, s) = (x.held(), x.f.values(), x.who.some@[n.by as int]);
    let (w, chips, to) = (attr_words(s.words@), u.p.chips as int, rows_of(n.items, n.long as nat));
    let (part, which) = (full_of(x.who.some@, f, j as int), (f.m)(s.which));
    let given = where_one_list(part, which);
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    assert forall|q: int| 0 <= q < from.len() implies {
        &&& u.k.body[b].args[q] == Operand::Body(#[trigger] from[q]) && from[q] < b
        &&& u.nodes[from[q] as int] == NodePlace { chip: q, m: part }
    } by {
        let own = x.who.nodes@[from[q] as int];
        assert(x.asked.contract.body@[b].args@[q] == OperandWire::Body(from[q] as u64));
        assert(node_meaning(f, *x.who, own.at) == part);
    }
    lemma_parts_are_nodes(u, b, part, from);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies one_list(
        which,
        u.start(r),
    ) by {
        reveal(one_in_runs);
    }
    lemma_parts_by_one_list(u, b, part, which);
    lemma_exact_joins::<Concat>(w, chips, given, n.items, n.long as nat);
    assert(u.nodes[b].m == exact_join::<Concat>(w, chips, given, to)) by {
        assert(u.nodes[b].m == node_meaning(f, *x.who, x.who.nodes@[b].at));
        assert(f.chips == chips);
    }
    reveal(head_right);
    assert(stands_for::<Concat>(u.sem.policy, u.k.body[b].op, w));
    lemma_is_operator::<Concat>(u.sem, u.k.body[b].op, w);
    super::super::noted::lemma_has_shape(u, b, n.items as int, to);
    assert(is_join::<Concat>(u, b, w, n.items as int, given)) by {
        reveal(is_join);
    }
    lemma_join_node::<Concat>(u, b, w, n.items as int, given);
    lemma_join_everywhere::<Concat>(u, b, w, n.items as int, given);
}

/// **Whether node `b` is the join of what the chips have of an earlier value of the list**: operand
/// `p` is on chip `p` that value's node, for each chip of the mesh.
pub(crate) fn check_join_node(
    x: NodesAsked<'_>,
    b: usize,
    n: SomeSeen,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].at.of == SeenAs::ForSome(n),
        x.who.nodes@[b as int].note >= x.f.noted().len() && is_listed_value(*x.who, n),
        0 < n.long,
        ({
            let s = x.who.some@[n.by as int];
            &&& head_right(x.held(), b as int, s.of, s.words@, n.items)
            &&& has_length(s.of, attr_words(s.words@), n.long as nat)
        }),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    let s = &x.who.some[n.by];
    let other =
        "a join for some items that does not take every chip's part once and in the chips' order";
    let j = match joined_of(s) {
        Some(j) => j,
        None => return Err(other),
    };
    if j >= n.by {
        return Err("a value that is made of a later one");
    }
    if !matches!(s.of, ProvedOperator::Concat) {
        return Err("all chips' parts, to an operator that is no join");
    }
    let node = &x.asked.contract.body[b];
    if node.args.len() as u64 != x.f.module().chips {
        return Err(other);
    }
    let ghost mut from: Seq<nat> = Seq::empty();
    let mut p: usize = 0;
    while p < node.args.len()
        invariant
            x.right() && b < x.who.nodes@.len() && *node == x.asked.contract.body@[b as int],
            p <= node.args@.len() && from.len() == p,
            forall|q: int|
                0 <= q < p ==> {
                    let own = x.who.nodes@[from[q] as int];
                    &&& node.args@[q] == OperandWire::Body(#[trigger] from[q] as u64)
                    &&& from[q] < b && own.chip == q && (own.at.of matches SeenAs::ForSome(m)
                        && m.by == j)
                },
        decreases node.args@.len() - p,
    {
        let d = match &node.args[p] {
            OperandWire::Body(d) => *d,
            _ => return Err(other),
        };
        if d >= b as u64 {
            return Err("a node that comes later");
        }
        let own = &x.who.nodes[d as usize];
        let by = match &own.at.of {
            SeenAs::ForSome(m) => m.by,
            _ => return Err(other),
        };
        if own.chip != p as u64 || by != j {
            return Err(other);
        }
        proof {
            from = from.push(d as nat);
        }
        p += 1;
    }
    check_one_list(x, s.which)?;
    proof {
        let h = x.held();
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_join_right(x, u, b as int, (n, j), from);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- The value
/// **Whether value `n` of the walk's list is what it says**, by a note over all chips' parts.
pub(crate) fn check_joined_one(
    steps: &Steps<'_>,
    some: &[ForSome],
    n: usize,
    note: &LoweringNote,
) -> (r: Result<(), No>)
    requires
        steps.right() && n < some@.len() && note.holds(steps.values()),
        forall|j: int| 0 <= j < n ==> #[trigger] some_right(some@, steps.values(), j),
    ensures
        r is Ok ==> some_right(some@, steps.values(), n as int),
{
    let (of, words, rows, parts, value) = match note {
        LoweringNote::Joined { of, words, rows, parts, value } => (
            *of,
            words,
            *rows,
            *parts,
            *value,
        ),
        _ => return Err("a note that is not over all chips' parts"),
    };
    proof {
        reveal(LoweringNote::holds);
    }
    let s = &some[n];
    let j = match joined_of(s) {
        Some(j) => j,
        None => return Err("a note over all chips' parts, of a value that is no join"),
    };
    if j >= n {
        return Err("a value that is made of a later one");
    }
    if !matches!(of, ProvedOperator::Concat) || !matches!(s.of, ProvedOperator::Concat) || value.0
        != s.value.0 || !same_shape(words, &s.words) {
        return Err("a note of another value, or of another operator");
    }
    let t = &some[j];
    if t.value.0 != parts.0 || t.which.0 != s.which.0 || t.items != s.items {
        return Err("rows that go by another list");
    }
    match long_of(s.of, &s.words) {
        Some(long) if long == s.long => {},
        _ => return Err("a value for some items of another length"),
    }
    let Some(list) = steps.ty(s.which) else {
        return Err("a value that the module has not");
    };
    if list.shape.len() != 1 || list.shape[0] != rows {
        return Err("a list with another number of entries than the value has rows");
    }
    check_list(steps, words, (parts, value), false)?;
    proof {
        let (f, w, k) = (steps.values(), attr_words(s.words@), rows as int);
        let (own, all) = (f.ty(parts), f.ty(value));
        assert(some_right(some@, f, j as int));
        reveal(some_right);
        lemma_has_types(steps);
        assert(typed_as((f.m)(parts), own) && typed_as((f.m)(value), all)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        assert(words@ == s.words@);
        assert forall|q: int| 1 <= q < w.len() implies #[trigger] w[q] == own.shape[1] by {
            assert(w[q] == w[1]);
        }
        assert(joins::<Concat>(w, f.chips, k, (f.m)(parts), (f.m)(value))) by {
            lemma_list_joins(w, f.chips, k, ((f.m)(parts), (f.m)(value)), own, all);
        }
        lemma_joined_for_some::<Concat>(
            (w, f.chips),
            ((f.m)(parts), full_of(some@, f, j as int)),
            (f.m)(s.which),
            (k, s.items),
            s.long as nat,
            (f.m)(value),
        );
        assert(full_of(some@, f, n as int) == join_of(*s, f, full_of(some@, f, j as int)));
    }
    Ok(())
}

} // verus!
