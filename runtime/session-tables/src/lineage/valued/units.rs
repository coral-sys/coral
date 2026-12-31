//! **One unit holds one value** (`units_apart`): no two entries of the list have one kind and one
//! unit, so what `steps_by_unit` says of the unit of an entry is that entry's step.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// No two entries of the list are at one unit of one kind.
#[verifier::opaque]
pub(in crate::lineage) open spec fn units_apart(list: Seq<ValueHolder>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < list.len() ==> !((#[trigger] list[i]).kind == (#[trigger] list[j]).kind
            && list[i].unit == list[j].unit)
}

/// In an empty list no two entries are at one unit.
pub(in crate::lineage) proof fn lemma_apart_none()
    ensures
        units_apart(Seq::empty()),
{
    reveal(units_apart);
}

/// No two entries are at one unit after an entry is added at a unit that no other entry has.
pub(super) proof fn lemma_apart_push(list: Seq<ValueHolder>, x: ValueHolder)
    requires
        units_apart(list),
        forall|i: int|
            0 <= i < list.len() ==> !((#[trigger] list[i]).kind == x.kind && list[i].unit
                == x.unit),
    ensures
        units_apart(list.push(x)),
{
    reveal(units_apart);
}

/// **The unit of an entry holds what the entry's step left there.**
pub(super) proof fn lemma_unit_at(list: Seq<ValueHolder>, i: int)
    requires
        units_apart(list) && 0 <= i < list.len(),
    ensures
        steps_by_unit(list).contains_key((list[i].kind as nat, list[i].unit as nat))
            && steps_by_unit(list)[(list[i].kind as nat, list[i].unit as nat)] == StepId(
            list[i].step as nat,
        ),
    decreases list.len(),
{
    if i < list.len() - 1 {
        let rest = list.drop_last();
        assert(units_apart(rest)) by {
            reveal(units_apart);
            assert forall|a: int, b: int| 0 <= a < b < rest.len() implies !((
            #[trigger] rest[a]).kind == (#[trigger] rest[b]).kind && rest[a].unit
                == rest[b].unit) by {
                assert(rest[a] == list[a] && rest[b] == list[b]);
            }
        }
        lemma_unit_at(rest, i);
        assert(rest[i] == list[i]);
        reveal(units_apart);
        assert(!(list[i].kind == list[list.len() - 1].kind && list[i].unit == list[list.len()
            - 1].unit));
    }
}

/// `left` is what is left of the first `n` entries of `list` without those at unit `unit` of kind
/// `kind`.
pub(super) open spec fn cleared(
    list: Seq<ValueHolder>,
    left: Seq<ValueHolder>,
    n: int,
    kind: usize,
    unit: u32,
) -> bool {
    &&& units_apart(left) && steps_by_unit(left) == steps_by_unit(list.take(n)).remove(
        (kind as nat, unit as nat),
    )
    &&& forall|x: int|
        0 <= x < left.len() ==> list.take(n).contains(#[trigger] left[x]) && !(left[x].kind == kind
            && left[x].unit == unit)
}

/// Before any entry was looked at, nothing is left.
pub(super) proof fn lemma_cleared_none(list: Seq<ValueHolder>, kind: usize, unit: u32)
    ensures
        cleared(list, Seq::empty(), 0, kind, unit),
{
    lemma_apart_none();
    assert(steps_by_unit(list.take(0)) =~= Map::<(nat, nat), StepId>::empty());
    assert(steps_by_unit(Seq::<ValueHolder>::empty()) =~= steps_by_unit(list.take(0)).remove(
        (kind as nat, unit as nat),
    ));
}

/// One more entry was looked at: it is left, or it was at the unit.
pub(super) proof fn lemma_cleared_next(
    list: Seq<ValueHolder>,
    left: Seq<ValueHolder>,
    n: int,
    kind: usize,
    unit: u32,
)
    requires
        units_apart(list) && 0 <= n < list.len() && cleared(list, left, n, kind, unit),
    ensures
        cleared(
            list,
            if list[n].kind != kind || list[n].unit != unit {
                left.push(list[n])
            } else {
                left
            },
            n + 1,
            kind,
            unit,
        ),
{
    let (v, a, b) = (list[n], list.take(n), list.take(n + 1));
    assert(b.drop_last() =~= a && b.last() == v);
    assert(b[n] == v);
    assert forall|y: ValueHolder| #[trigger] a.contains(y) implies b.contains(y) by {
        let i = choose|i: int| 0 <= i < a.len() && a[i] == y;
        assert(b[i] == y);
    }
    let gone = (kind as nat, unit as nat);
    if v.kind != kind || v.unit != unit {
        assert forall|x: int| 0 <= x < left.len() implies !((#[trigger] left[x]).kind == v.kind
            && left[x].unit == v.unit) by {
            assert(a.contains(left[x]));
            let i = choose|i: int| 0 <= i < a.len() && a[i] == left[x];
            assert(list[i] == left[x]);
            reveal(units_apart);
        }
        lemma_apart_push(left, v);
        assert(left.push(v).drop_last() =~= left);
        assert(steps_by_unit(left.push(v)) =~= steps_by_unit(b).remove(gone));
    } else {
        assert(steps_by_unit(left) =~= steps_by_unit(b).remove(gone));
    }
}

/// **What is left when all entries were looked at** is right as the list was, and each entry of it
/// was there before.
pub(super) proof fn lemma_cleared_all(
    list: Seq<ValueHolder>,
    left: Seq<ValueHolder>,
    kind: usize,
    unit: u32,
    t: LineageLog,
)
    requires
        valued_right(list, t) && cleared(list, left, list.len() as int, kind, unit),
    ensures
        valued_right(left, t) && steps_by_unit(left) == steps_by_unit(list).remove(
            (kind as nat, unit as nat),
        ),
        forall|x: int|
            0 <= x < left.len() ==> list.contains(#[trigger] left[x]) && !(left[x].kind == kind
                && left[x].unit == unit),
{
    assert(list.take(list.len() as int) =~= list);
    reveal(valued_right);
    assert forall|x: int| 0 <= x < left.len() implies holder_in(
        t.steps,
        (#[trigger] left[x]).kind as nat,
        left[x].number as nat,
    ) == Some(StepId(left[x].step as nat)) by {
        assert(list.contains(left[x]));
        let y = choose|y: int| 0 <= y < list.len() && list[y] == left[x];
        assert(holder_in(t.steps, list[y].kind as nat, list[y].number as nat) == Some(
            StepId(list[y].step as nat),
        ));
    }
}

/// The steps that a list says its units hold are its entries' steps.
proof fn lemma_steps_below(list: Seq<ValueHolder>, n: nat)
    requires
        forall|i: int| 0 <= i < list.len() ==> (#[trigger] list[i]).step < n,
    ensures
        forall|at: (nat, nat)| #[trigger]
            steps_by_unit(list).contains_key(at) ==> steps_by_unit(list)[at].0 < n,
    decreases list.len(),
{
    if list.len() > 0 {
        let rest = list.drop_last();
        assert forall|i: int| 0 <= i < rest.len() implies (#[trigger] rest[i]).step < n by {
            assert(rest[i] == list[i]);
        }
        lemma_steps_below(rest, n);
        let x = list.last();
        assert(list[list.len() - 1] == x && x.step < n);
        assert forall|at: (nat, nat)| #[trigger]
            steps_by_unit(list).contains_key(at) implies steps_by_unit(list)[at].0 < n by {
            if at != (x.kind as nat, x.unit as nat) {
                assert(steps_by_unit(rest).contains_key(at) && steps_by_unit(list)[at]
                    == steps_by_unit(rest)[at]);
            }
        }
    }
}

impl Lineage {
    /// **Each value that a unit holds is held by a step of the run.**
    pub proof fn lemma_units_there(&self)
        requires
            self.inv(),
        ensures
            forall|at: (nat, nat)| #[trigger]
                self.step_in_unit().contains_key(at) ==> self.step_in_unit()[at].0
                    < self.step_graph().steps.len(),
    {
        let (list, t) = (self.valued@, self.known_requests@);
        record::lemma_record_len(self.slots@, t, self.step_graph@, self.schema);
        assert forall|i: int| 0 <= i < list.len() implies (#[trigger] list[i]).step
            < self.step_graph@.steps.len() by {
            reveal(valued_right);
            lemma_holder(t.steps, list[i].kind as nat, list[i].number as nat);
        }
        lemma_steps_below(list, self.step_graph@.steps.len());
    }
}

} // verus!
