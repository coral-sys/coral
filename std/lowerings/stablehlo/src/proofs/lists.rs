//! **An operand that goes on from the call's own values** (`Operand::Extended`) is a list
//! (`lemma_extended_operand`): the port's members, in order, and behind them the body node's rows
//! of the item's request, from its first row in this call up to the item's own.
//!
//! What the port's members are is asked here by name (`port_lists`), as what its count is
//! (`counts_from`): both are facts about the contract's views and terms.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::unit::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
use crate::meaning::RunStart;
use crate::proofs::compose::Lowered;
#[cfg(verus_keep_ghost)]
use crate::proofs::compose::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Affine;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_last_is_reader, lemma_one_apart};
use vstd::prelude::*;

verus! {

/// The first row of item `i`'s request in this call, in run `w`.
pub type FirstRow = spec_fn(RunStart, int) -> int;

/// The numbers of row `i` that chip `c` has of the value.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn numbers_of_row(v: HloValue, c: int, i: int) -> TensorNumbers {
    numbers_at(v.ty.shape[1] as nat, |e: int| cell(v, c, i, e))
}

/// **The list `old`, and behind it the rows of `new` from the request's first one in this call up
/// to the item's own.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn gone_on(old: ListMeaning, new: HloMeaning, first: FirstRow) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        old(w, c, i) + Seq::new(
            (i + 1 - first(w, i)) as nat,
            |x: int| numbers_of_row(new(w), c, first(w, i) + x),
        )
}

impl Lowered {
    /// The members that port `p` shows an item are the list `old` on chip `chip`, each number known
    /// as one of type `of`.
    #[verifier::opaque]
    pub open spec fn port_lists(self, p: int, chip: int, of: Element, old: ListMeaning) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && #[trigger] self.item(r, i) ==> {
                let l = old(self.start(r), chip, i);
                is_list(of, l) && item_inputs(self.sem.codecs, r.m0, r.args, self.k, i)->0[p]
                    == list_of(l)
            }
    }

    /// `count` counts the members of port `p` and the rows of the item's request in this call, from
    /// `first` up to its own.
    #[verifier::opaque]
    pub open spec fn counts_from(self, p: nat, count: Affine, first: FirstRow) -> bool {
        forall|r: ProgramLaunch, i: int|
            self.happened(r) && #[trigger] self.item(r, i) ==> {
                let had = member_count(r.m0, r.args, self.k.inputs[p as int], i);
                let from = first(self.start(r), i);
                0 <= from <= i && carry_eval(r.m0, r.args, self.k, p, count, i) == Some(
                    had + (i + 1 - from),
                )
            }
    }
}

/// The operand that goes on up to the reader: `x` is its port, its body node and its count.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn goes_on_up_to_reader(x: (nat, nat, Affine)) -> Operand {
    Operand::Extended { init: x.0, body: x.1, count: x.2, own: up_to_reader() }
}

/// The tensors of such an operand, place by place: `x` is its port, its body node and its count.
proof fn lemma_vals(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    x: (nat, nat, Affine),
    from: int,
)
    requires
        from <= i,
        carry_eval(entry(ev), ev.args, k, x.0, x.2, i) == Some(
            ins[x.0 as int].len() + (i + 1 - from),
        ),
    ensures
        operand_vals(k, ev, ins, i, goes_on_up_to_reader(x)) == ins[x.0 as int] + Seq::new(
            (i + 1 - from) as nat,
            |j: int| ev.body_values[(from + j, x.1 as int)],
        ),
{
    reveal(extended_vals);
    lemma_last_is_reader(k, ev.args, entry(ev), (x.0, x.2), i);
    let had = ins[x.0 as int];
    let vals = operand_vals(k, ev, ins, i, goes_on_up_to_reader(x));
    let want = had + Seq::new(
        (i + 1 - from) as nat,
        |j: int| ev.body_values[(from + j, x.1 as int)],
    );
    assert forall|j: int| 0 <= j < vals.len() implies vals[j] == want[j] by {
        if had.len() <= j {
            let n = had.len() + (i + 1 - from);
            lemma_one_apart(i, up_to_reader().every, n, had.len() + (j - had.len()));
        }
    }
    assert(vals =~= want);
}

/// Item `i` takes the value of item `h`, which is member `j` of its operand `at`.
pub(crate) proof fn lemma_takes_member(
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    at: (int, int),
    h: int,
    j: int,
)
    requires
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len() && 0 <= h < i,
        k.body[at.0].args[at.1] matches Operand::Extended { init, count, own, .. } && carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) matches Some(n) && carry_eval(entry(ev), ev.args, k, init, own.last, i) matches Some(last)
            && member_count(entry(ev), ev.args, k.inputs[init as int], i) <= j < n && h
            == extended_item(last, own.every, n, j),
    ensures
        item_takes_from(k, ev.args, entry(ev), i, h),
{
    reveal(item_takes_from);
    assert(k.body[at.0].args[at.1] is Extended);
}

/// Item `i` takes a value from each row of its request before its own, from `from` on.
pub(crate) proof fn lemma_takes_rows(
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    at: (int, int),
    x: (nat, nat, Affine),
    from: int,
)
    requires
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
        k.body[at.0].args[at.1] == (goes_on_up_to_reader(x)),
        0 <= from,
        carry_eval(entry(ev), ev.args, k, x.0, x.2, i) == Some(
            member_count(entry(ev), ev.args, k.inputs[x.0 as int], i) + (i + 1 - from),
        ),
    ensures
        forall|h: int| from <= h < i ==> #[trigger] takes_from(k, ev, i, h),
{
    reveal(takes_from);
    assert forall|h: int| from <= h < i implies #[trigger] item_takes_from(
        k,
        ev.args,
        entry(ev),
        i,
        h,
    ) by {
        let had = member_count(entry(ev), ev.args, k.inputs[x.0 as int], i);
        let (n, j) = (had + (i + 1 - from), had + (h - from));
        lemma_last_is_reader(k, ev.args, entry(ev), (x.0, x.2), i);
        lemma_one_apart(i, up_to_reader().every, n, j);
        lemma_takes_member(k, ev, i, at, h, j);
    }
}

/// A list with rows behind it: known if both are, and its tensors are both's.
proof fn lemma_list_gone_on(l: Seq<TensorNumbers>, v: HloValue, c: int, from: int, n: int)
    requires
        is_list(v.ty.element, l) && 0 <= n,
        forall|x: int| from <= x < from + n ==> #[trigger] is_row(v, c, x),
    ensures
        is_list(v.ty.element, l + Seq::new(n as nat, |x: int| numbers_of_row(v, c, from + x))),
        list_of(l + Seq::new(n as nat, |x: int| numbers_of_row(v, c, from + x))) == list_of(l)
            + Seq::new(n as nat, |x: int| row_of(v, c, from + x)),
{
    let new = Seq::new(n as nat, |x: int| numbers_of_row(v, c, from + x));
    let all = l + new;
    assert forall|j: int, e: int| 0 <= j < all.len() && 0 <= e < all[j].len() implies is_known(
        v.ty.element,
        #[trigger] all[j].get(e),
    ) by {
        if j < l.len() {
            assert(all[j] == l[j]);
            assert(is_known(v.ty.element, l[j].get(e))) by {
                reveal(is_list);
            }
        } else {
            let x = from + (j - l.len());
            assert(is_row(v, c, x));
            assert(all[j] == numbers_of_row(v, c, x));
            assert(is_known(v.ty.element, cell(v, c, x, e))) by {
                reveal(is_row);
            }
        }
    }
    assert(is_list(v.ty.element, all)) by {
        reveal(is_list);
    }
    reveal(list_of);
    let want = list_of(l) + Seq::new(n as nat, |x: int| row_of(v, c, from + x));
    assert forall|j: int| 0 <= j < all.len() implies list_of(all)[j] == want[j] by {
        if j >= l.len() {
            assert(list_of(all)[j] =~= want[j]) by {
                reveal(row_of);
            }
        }
    }
    assert(list_of(all) =~= want);
}

/// **An operand that goes on from node `c`'s own values is that list**: the port's members, then
/// the node's rows of the request up to the item's own.
pub proof fn lemma_extended_operand(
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
        u.k.body[b].args[a] == (goes_on_up_to_reader(x)),
        x.0 < u.k.inputs.len() && x.1 < b,
        u.nodes[x.1 as int].chip == u.nodes[b].chip,
        forall|w: RunStart| (#[trigger] (u.nodes[x.1 as int].m)(w)).ty.element == of,
        u.port_lists(x.0 as int, u.nodes[b].chip, of, old),
        u.counts_from(x.0, x.2, first),
    ensures
        u.operand_is(b, a, OperandMeaning::List(of, gone_on(old, u.nodes[x.1 as int].m, first))),
{
    reveal(tensors_at);
    let (node, chip) = (u.nodes[x.1 as int].m, u.nodes[b].chip);
    let all = gone_on(old, node, first);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let ts = tensors_at(OperandMeaning::List(of, all), u.start(r), chip, i);
        ts is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == ts->0
    } by {
        let (w, ev) = (u.start(r), u.unit(r));
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let (from, had) = (first(w, i), old(w, chip, i));
        assert(is_list(of, had) && ins[x.0 as int] == list_of(had)) by {
            reveal(Lowered::port_lists);
        }
        assert(0 <= from <= i && carry_eval(r.m0, r.args, u.k, x.0, x.2, i) == Some(
            member_count(r.m0, r.args, u.k.inputs[x.0 as int], i) + (i + 1 - from),
        )) by {
            reveal(Lowered::counts_from);
        }
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[x.0 as int], i) is Some);
        assert(ins[x.0 as int].len() == member_count(r.m0, r.args, u.k.inputs[x.0 as int], i));
        lemma_vals(u.k, ev, ins, i, x, from);
        lemma_takes_rows(u.k, ev, i, (b, a), x, from);
        assert forall|h: int| from <= h <= i implies #[trigger] is_row(node(w), chip, h)
            && ev.body_values[(h, x.1 as int)] == row_of(node(w), chip, h) by {
            if h < i {
                assert(takes_from(u.k, ev, i, h));
                lemma_takes_from_its_request(u.k, ev, i, h);
                assert(u.nodes_known(r, h, b)) by {
                    reveal(Lowered::sources_known);
                    reveal(Lowered::request_known);
                }
            }
            assert(u.node_known(r, h, x.1 as int)) by {
                reveal(Lowered::nodes_known);
            }
        }
        let n = i + 1 - from;
        lemma_list_gone_on(had, node(w), chip, from, n);
        let stored = |j: int| ev.body_values[(from + j, x.1 as int)];
        let shown = |j: int| row_of(node(w), chip, from + j);
        assert forall|j: int| 0 <= j < n implies #[trigger] stored(j) == shown(j) by {
            assert(is_row(node(w), chip, from + j));
        }
        assert(Seq::new(n as nat, stored) =~= Seq::new(n as nat, shown));
    }
    reveal(Lowered::operand_is);
}

} // verus!
