//! **The values of a record's leaves, for lookup by step and node.** The check of a record of one
//! request looks one up for every staged word, so a search from the start of the list would cost
//! the square of the prompt's length. The code that makes the list goes request by request and step
//! by step, so the step numbers of such a list never go down. [`ValueList::new`] checks whether
//! that is so, once for each record. Then a lookup starts at the first value of its step. In any
//! other list it starts at the front and finds the same value.
use super::leaves::LeafValue;
#[cfg(verus_keep_ghost)]
use {
    super::leaves::{find_value, value_id, value_tensor, values_env},
    coral_spec::model::eval::Outcome,
    coral_spec::model::graph::{StepId, ValueId},
};
use coral_graph_ir::data::NodeIdData;
use vstd::prelude::*;

verus! {

/// The step numbers along `vs` never go down.
// verus-lint: allow(no-new-open-spec): what the list's maker (`push_leaves`) shows of it
#[verifier::opaque]
pub open spec fn steps_rise(vs: Seq<LeafValue>) -> bool {
    forall|i: int, j: int|
        0 <= i <= j < vs.len() ==> (#[trigger] vs[i]).step <= (#[trigger] vs[j]).step
}

/// The values, and whether their step numbers never go down.
pub struct ValueList<'a> {
    values: &'a [LeafValue],
    rising: bool,
}

impl<'a> ValueList<'a> {
    /// The values.
    pub closed spec fn all(self) -> Seq<LeafValue> {
        self.values@
    }

    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        self.rising ==> steps_rise(self.values@)
    }

    /// Makes the list of `values`, in the order that they have.
    pub fn new(values: &'a [LeafValue]) -> (r: Self)
        ensures
            r.all() == values@,
    {
        let mut i: usize = 1;
        while i < values.len()
            invariant
                1 <= i,
                forall|a: int, b: int|
                    0 <= a <= b < i && b < values@.len() ==> (#[trigger] values@[a]).step <= (
                    #[trigger] values@[b]).step,
            decreases values@.len() - i,
        {
            #[cfg(test)]
            reads::add();
            if values[i].step < values[i - 1].step {
                return ValueList { values, rising: false };
            }
            i += 1;
        }
        proof {
            reveal(steps_rise);
        }
        ValueList { values, rising: true }
    }

    /// Where a search for a value of step `step` may start: every value before it is of a lower
    /// step.
    fn start_of(&self, step: usize) -> (from: usize)
        ensures
            from <= self.all().len(),
            forall|j: int| 0 <= j < from ==> (#[trigger] self.all()[j]).step < step,
    {
        proof {
            use_type_invariant(self);
        }
        if !self.rising {
            return 0;
        }
        let (mut lo, mut hi) = (0, self.values.len());
        while lo < hi
            invariant
                lo <= hi <= self.values@.len(),
                steps_rise(self.values@),
                forall|j: int| 0 <= j < lo ==> (#[trigger] self.values@[j]).step < step,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            #[cfg(test)]
            reads::add();
            proof {
                reveal(steps_rise);
            }
            if self.values[mid].step < step {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// **The first value of step `step` at node `node`**, which is what the environment made from
    /// the list gives there.
    pub fn find(&self, step: usize, node: &NodeIdData) -> (r: Option<&'a LeafValue>)
        ensures
            r is Some <==> values_env(self.all()).contains_key(
                ValueId { step: StepId(step as nat), node: node.den() },
            ),
            r matches Some(v) ==> values_env(self.all())[(ValueId {
                step: StepId(step as nat),
                node: node.den(),
            })] == Outcome::Ok(value_tensor(*v)),
    {
        let mut from = 0;
        self.find_from(step, node, &mut from)
    }

    /// `find` for a sequence of steps. `from` is the place after the value that was found last, 0
    /// at the first search. If that value is of a lower step, the search goes on from there. With
    /// any other `from` it finds the same value, by a search of its own.
    pub fn find_from(&self, step: usize, node: &NodeIdData, from: &mut usize) -> (r: Option<
        &'a LeafValue,
    >)
        ensures
            r is Some <==> values_env(self.all()).contains_key(
                ValueId { step: StepId(step as nat), node: node.den() },
            ),
            r matches Some(v) ==> values_env(self.all())[(ValueId {
                step: StepId(step as nat),
                node: node.den(),
            })] == Outcome::Ok(value_tensor(*v)),
            r matches Some(v) ==> 0 < *final(from) <= self.all().len() && self.all()[*final(from)
                - 1] == *v,
    {
        let ghost id = ValueId { step: StepId(step as nat), node: node.den() };
        let vs = self.values;
        let last = *from;
        proof {
            use_type_invariant(self);
            reveal(steps_rise);
        }
        let mut i = if self.rising && 0 < last && last <= vs.len() && vs[last - 1].step < step {
            last
        } else {
            self.start_of(step)
        };
        proof {
            lemma_skip(vs@, id, i as int);
        }
        while i < vs.len()
            invariant
                i <= vs@.len(),
                vs@ == self.all(),
                id == (ValueId { step: StepId(step as nat), node: node.den() }),
                find_value(vs@, id, 0) == find_value(vs@, id, i as int),
            decreases vs@.len() - i,
        {
            let v = &vs[i];
            #[cfg(test)]
            reads::add();
            if v.step == step && v.node.base.0 == node.base.0 && v.node.sub == node.sub {
                assert(v.node.base == node.base);
                assert(value_id(vs@[i as int]) == id);
                *from = i + 1;
                return Some(v);
            }
            assert(v.node.den() == node.den() ==> v.node.base.0 == node.base.0 && v.node.sub
                == node.sub);
            assert(value_id(vs@[i as int]) != id);
            i += 1;
        }
        None
    }
}

/// If the values before place `n` are of lower steps, they do not change what a search for `id`
/// finds.
proof fn lemma_skip(vs: Seq<LeafValue>, id: ValueId, n: int)
    requires
        0 <= n <= vs.len(),
        forall|j: int| 0 <= j < n ==> (#[trigger] vs[j]).step < id.step.0,
    ensures
        find_value(vs, id, 0) == find_value(vs, id, n),
    decreases n,
{
    if n > 0 {
        lemma_skip(vs, id, n - 1);
        assert(value_id(vs[n - 1]) != id);
    }
}

} // verus!
/// Counts how many values of a list this thread has compared, in test builds only: it measures the
/// cost of a check without a clock.
#[cfg(test)]
pub(super) mod reads {
    use std::cell::Cell;

    thread_local!(static READS: Cell<usize> = const { Cell::new(0) });

    /// Counts one more comparison.
    pub(crate) fn add() {
        READS.with(|n| n.set(n.get() + 1));
    }

    /// How many comparisons `f` makes.
    pub(crate) fn of(f: impl FnOnce()) -> usize {
        let before = READS.with(Cell::get);
        f();
        READS.with(Cell::get) - before
    }
}

#[cfg(test)]
mod tests {
    use super::{LeafValue, ValueList};
    use crate::staged_facts::elems::Elems;
    use coral_graph_ir::data::NodeIdData;
    use coral_graph_ir::ids::NodeIx;

    fn node(base: u64) -> NodeIdData {
        NodeIdData {
            base: NodeIx(base),
            sub: 0,
        }
    }

    /// One value for each `(step, node)`, whose element is its place in the list.
    fn list(ids: &[(usize, u64)]) -> Vec<LeafValue> {
        let of = |(at, &(step, base)): (usize, &(usize, u64))| LeafValue {
            step,
            node: node(base),
            elems: Elems::one(at as i64),
        };
        ids.iter().enumerate().map(of).collect()
    }

    /// Every lookup gives the first value of the list with its step and node, or none.
    fn finds_the_first(ids: &[(usize, u64)]) {
        let values = list(ids);
        let l = ValueList::new(&values);
        for step in 0..12 {
            for base in 0..4 {
                let want = ids
                    .iter()
                    .position(|id| *id == (step, base))
                    .map(|at| at as i64);
                assert_eq!(
                    l.find(step, &node(base)).map(|v| v.elems.to_vec()[0]),
                    want,
                    "step {step} node {base} of {ids:?}"
                );
            }
        }
    }

    #[test]
    fn a_list_in_the_order_of_its_steps() {
        let ids = [
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 2),
            (9, 1),
            (9, 0),
            (10, 0),
        ];
        assert!(ValueList::new(&list(&ids)).rising);
        finds_the_first(&ids);
        finds_the_first(&ids[..1]);
        finds_the_first(&[]);
    }

    /// Searches that carry the place along find the same as searches of their own, in whatever
    /// order the steps are asked for. So does a search from a place that no search left.
    fn carried_finds_the_same(ids: &[(usize, u64)], steps: &[usize]) {
        let values = list(ids);
        let l = ValueList::new(&values);
        for base in 0..3 {
            let mut from = 0;
            for &step in steps {
                let (own, carried) = (
                    l.find(step, &node(base)),
                    l.find_from(step, &node(base), &mut from),
                );
                let at = |v: Option<&LeafValue>| v.map(|v| v.elems.to_vec()[0]);
                assert_eq!(
                    at(carried),
                    at(own),
                    "step {step} node {base} of {ids:?}, asked for {steps:?}"
                );
                for mut other in 0..=ids.len() + 1 {
                    assert_eq!(
                        at(l.find_from(step, &node(base), &mut other)),
                        at(own),
                        "step {step} from elsewhere"
                    );
                }
            }
        }
    }

    #[test]
    fn a_carried_place_changes_no_answer() {
        let rising = [
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 2),
            (4, 0),
            (9, 1),
            (9, 0),
            (10, 0),
        ];
        let unordered = [
            (3, 0),
            (9, 0),
            (4, 0),
            (3, 1),
            (9, 1),
            (4, 1),
            (3, 0),
            (4, 2),
        ];
        // In order, each twice, backwards, back and forth, and steps that no value has.
        let asked: [&[usize]; 5] = [
            &[3, 4, 9, 10],
            &[3, 3, 4, 4, 9, 9],
            &[10, 9, 4, 3],
            &[4, 10, 3, 9, 4, 4],
            &[1, 5, 3, 12, 9],
        ];
        for steps in asked {
            carried_finds_the_same(&rising, steps);
            carried_finds_the_same(&unordered, steps);
        }
        carried_finds_the_same(&[], &[3, 4]);
    }

    #[test]
    fn a_value_listed_twice_is_the_first() {
        finds_the_first(&[(3, 0), (4, 0), (4, 1), (4, 0), (4, 1), (5, 0)]);
    }

    #[test]
    fn a_list_out_of_order_is_searched_from_the_front() {
        // Input rows first, then the other leaves: a search that skipped lower steps by halves
        // would miss some.
        let ids = [(3, 0), (4, 0), (9, 0), (3, 1), (4, 1), (9, 1), (3, 0)];
        assert!(!ValueList::new(&list(&ids)).rising);
        finds_the_first(&ids);
    }
}
