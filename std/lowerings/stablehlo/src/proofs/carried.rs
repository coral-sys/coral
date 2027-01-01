//! **An operand that is what the row before left** (`Operand::Carry`) is a list of one tensor or of
//! none (`lemma_carry_operand`): where the item goes on, the body node's row of the item before,
//! and at its request's first row in this call the members that the port shows.
//!
//! What the port's members are is asked here by name (`port_starts`), as is where an item goes on
//! (`goes_on_from`): both are facts about the contract's views and terms.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::unit::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
use crate::proofs::compose::Lowered;
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, lists::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Affine;
use vstd::prelude::*;

verus! {

/// **The row of `new` before the item's own, and at its request's first row the list `old`.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn carried(old: ListMeaning, new: HloMeaning, first: FirstRow) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        if first(w, i) < i {
            seq![numbers_of_row(new(w), c, i - 1)]
        } else {
            old(w, c, i)
        }
}

impl Lowered {
    /// The members that port `p` shows an item that is its request's first row are the list `old`
    /// on chip `chip`, each number known as one of type `of`. Of a later row nothing is said: no
    /// operand reads the port there.
    #[verifier::opaque]
    pub open spec fn port_starts(
        self,
        p: int,
        chip: int,
        of: Element,
        old: ListMeaning,
        first: FirstRow,
    ) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && #[trigger] self.item(r, i) && first(self.start(r), i) == i ==> {
                let l = old(self.start(r), chip, i);
                is_list(of, l) && item_inputs(self.sem.codecs, r.m0, r.args, self.k, i)->0[p]
                    == list_of(l)
            }
    }

    /// `cont`, evaluated with port `p`'s pin, is 0 or more just where row `i` is not its request's
    /// first one.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn goes_on_at(
        self,
        (r, i): (ProgramLaunch, int),
        p: nat,
        cont: Affine,
        first: FirstRow,
    ) -> bool {
        let from = first(self.start(r), i);
        &&& 0 <= from <= i
        &&& carry_eval(r.m0, r.args, self.k, p, cont, i) matches Some(n) && (n >= 0 <==> from < i)
    }

    /// The same of each row of each run, whether its inputs are numbers or not: which rows are of
    /// one request may not hang on that (`rows_with`).
    #[verifier::opaque]
    pub open spec fn goes_on_from(self, p: nat, cont: Affine, first: FirstRow) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && 0 <= i < item_count(r.m0, r.args, self.k)
                ==> #[trigger] self.goes_on_at((r, i), p, cont, first)
    }
}

/// The list of one row that is known.
proof fn lemma_list_of_one(w: RunStart, m: HloMeaning, c: int, i: int)
    requires
        is_row(m(w), c, i),
    ensures
        is_list(m(w).ty.element, seq![numbers_of_row(m(w), c, i)]),
        list_of(seq![numbers_of_row(m(w), c, i)]) == seq![row_of(m(w), c, i)],
{
    let l = seq![numbers_of_row(m(w), c, i)];
    assert(is_list(m(w).ty.element, l)) by {
        reveal(is_row);
        reveal(is_list);
    }
    reveal(list_of);
    reveal(row_of);
    assert(list_of(l)[0] =~= row_of(m(w), c, i));
    assert(list_of(l) =~= seq![row_of(m(w), c, i)]);
}

/// What an operand that goes on from the row before is made of, at node `b`.
pub(crate) open spec fn is_carry(u: Lowered, (b, a): (int, int), x: (nat, nat, Affine)) -> bool {
    &&& 0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len()
    &&& u.k.body[b].args[a] == (Operand::Carry { init: x.0, body: x.1, cont: x.2 })
    &&& x.0 < u.k.inputs.len() && x.1 <= b && u.nodes[x.1 as int].chip == u.nodes[b].chip
}

/// A later row of a request takes the value that the unit has of the row before.
proof fn lemma_goes_on(
    u: Lowered,
    (b, a): (int, int),
    x: (nat, nat, Affine),
    first: FirstRow,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_carry(u, (b, a), x),
        u.goes_on_at((r, i), x.0, x.2, first) && first(u.start(r), i) < i,
    ensures
        takes_from(u.k, u.unit(r), i, i - 1),
        ({
            let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
            operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == seq![
                u.unit(r).body_values[(i - 1, x.1 as int)],
            ]
        }),
{
    reveal(takes_from);
    reveal(item_takes_from);
    assert(u.k.body[b].args[a] is Carry);
}

/// The row before is known at the node, as the row is.
proof fn lemma_known_before(u: Lowered, (b, n): (int, int), (r, i): (ProgramLaunch, int))
    requires
        u.sources_known(r, i, b) && takes_from(u.k, u.unit(r), i, i - 1) && 0 <= n <= b,
        u.item(r, i) && b < u.k.body.len() && 0 < i,
    ensures
        u.node_known(r, i - 1, n),
{
    lemma_takes_from_its_request(u.k, u.unit(r), i, i - 1);
    reveal(Lowered::sources_known);
    reveal(Lowered::request_known);
    reveal(Lowered::nodes_known);
}

/// A later row of a request takes what the node has of the row before.
proof fn lemma_takes_the_row_before(
    u: Lowered,
    (b, a): (int, int),
    x: (nat, nat, Affine),
    first: FirstRow,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_carry(u, (b, a), x) && u.item(r, i) && u.sources_known(r, i, b),
        u.goes_on_at((r, i), x.0, x.2, first) && first(u.start(r), i) < i,
    ensures
        ({
            let (node, chip) = (u.nodes[x.1 as int].m, u.nodes[b].chip);
            let l = seq![numbers_of_row(node(u.start(r)), chip, i - 1)];
            let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
            &&& is_list(node(u.start(r)).ty.element, l)
            &&& operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == list_of(l)
        }),
{
    let (w, ev, h) = (u.start(r), u.unit(r), i - 1);
    let (node, chip) = (u.nodes[x.1 as int].m, u.nodes[b].chip);
    lemma_goes_on(u, (b, a), x, first, (r, i));
    lemma_known_before(u, (b, x.1 as int), (r, i));
    lemma_list_of_one(w, node, chip, h);
    assert(ev.body_values[(h, x.1 as int)] == row_of(node(w), chip, h));
}

/// The first row of a request takes what the port shows it.
proof fn lemma_takes_the_port(
    u: Lowered,
    (b, a): (int, int),
    x: (nat, nat, Affine),
    (of, old, first): (Element, ListMeaning, FirstRow),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_carry(u, (b, a), x) && u.happened(r) && u.item(r, i),
        u.port_starts(x.0 as int, u.nodes[b].chip, of, old, first),
        u.goes_on_at((r, i), x.0, x.2, first) && first(u.start(r), i) == i,
    ensures
        ({
            let l = old(u.start(r), u.nodes[b].chip, i);
            let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
            &&& is_list(of, l)
            &&& operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == list_of(l)
        }),
{
    reveal(Lowered::port_starts);
}

/// **An operand that goes on from the row before is that list.** The body node may be the one that
/// reads it: of that one the rows before are known.
pub proof fn lemma_carry_operand(
    u: Lowered,
    b: int,
    a: int,
    x: (nat, nat, Affine),
    of: Element,
    old: ListMeaning,
    first: FirstRow,
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len(),
        u.k.body[b].args[a] == (Operand::Carry { init: x.0, body: x.1, cont: x.2 }),
        x.0 < u.k.inputs.len() && x.1 <= b,
        u.nodes[x.1 as int].chip == u.nodes[b].chip,
        forall|w: RunStart| (#[trigger] (u.nodes[x.1 as int].m)(w)).ty.element == of,
        u.port_starts(x.0 as int, u.nodes[b].chip, of, old, first),
        u.goes_on_from(x.0, x.2, first),
    ensures
        u.operand_is(b, a, OperandMeaning::List(of, carried(old, u.nodes[x.1 as int].m, first))),
{
    reveal(tensors_at);
    let (node, chip) = (u.nodes[x.1 as int].m, u.nodes[b].chip);
    let all = carried(old, node, first);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), OperandMeaning::List(of, all), chip) by {
        let from = first(u.start(r), i);
        assert(u.goes_on_at((r, i), x.0, x.2, first)) by {
            reveal(Lowered::goes_on_from);
        }
        if from < i {
            lemma_takes_the_row_before(u, (b, a), x, first, (r, i));
        } else {
            lemma_takes_the_port(u, (b, a), x, (of, old, first), (r, i));
        }
    }
    reveal(Lowered::operand_is);
}

} // verus!
