//! **The exit facts of a plan, found by the node whose value they store.** The checks across plans
//! ask, for each entry fact of each plan, which exit fact of each other plan lies in the same cells
//! (`kept_stated::same_cells`). Two such facts store one node, so only the exit facts of that node
//! have to be looked at, also for the answer that there is none.
#[cfg(verus_keep_ghost)]
use crate::kept_stated::same_cells;
use coral_collections::nested_lists::NestedLists;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::listed::lemma_listed_more;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::ids::NodeIx;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The exit facts' places, in as many lists as there are facts, one at least: a fact is in the list
/// of its node's number modulo theirs.
pub struct ExitsByNode {
    lists: NestedLists<usize>,
}

/// The list of node `n` among `m`.
spec fn list_of(n: NodeIx, m: int) -> int {
    n.0 as int % m
}

impl ExitsByNode {
    /// The first `n` of the facts `xs` that store a value are listed.
    closed spec fn first_listed(self, xs: Seq<AssertData>, n: int) -> bool {
        &&& self.lists@.len() > 0
        &&& forall|y: int|
            0 <= y < n && #[trigger] xs[y] is Stores ==> self.lists@[list_of(
                xs[y]->Stores_target.node.base,
                self.lists@.len() as int,
            )].contains(y as usize)
    }

    /// Every one of the facts `xs` that stores a value is listed.
    pub closed spec fn lists_all(self, xs: Seq<AssertData>) -> bool {
        self.first_listed(xs, xs.len() as int)
    }

    /// Lists the facts `xs`.
    pub fn of(xs: &[AssertData], steps: &mut u64) -> (r: ExitsByNode)
        ensures
            r.lists_all(xs@),
    {
        let n = xs.len();
        let m = if n == 0 {
            1
        } else {
            n
        };
        let mut r = ExitsByNode { lists: NestedLists::with_lists(m) };
        let mut y: usize = 0;
        while y < xs.len()
            invariant
                y <= xs@.len() && 0 < m == r.lists@.len(),
                r.first_listed(xs@, y as int),
            decreases xs@.len() - y,
        {
            count(steps, 1);
            if let AssertData::Stores { target, .. } = &xs[y] {
                let k = (target.node.base.0 % m as u64) as usize;
                let ghost was = r.lists;
                let put = r.lists.push(k, y);
                proof {
                    assert(put is Ok);
                    lemma_listed_more(was, r.lists, k as int, y);
                }
            }
            y += 1;
        }
        r
    }

    /// Where the exit facts `xs` that may lie in the cells of `a` are.
    pub fn near(&self, a: &AssertData, Ghost(xs): Ghost<Seq<AssertData>>) -> (r: &[usize])
        requires
            self.lists_all(xs),
        ensures
            forall|y: int|
                0 <= y < xs.len() && same_cells(a.den(), #[trigger] xs[y].den()) ==> r@.contains(
                    y as usize,
                ),
    {
        proof {
            reveal(AssertData::den);
        }
        let m = self.lists.lists();
        if let AssertData::Stores { target, .. } = a {
            if let Some(r) = self.lists.list((target.node.base.0 % m as u64) as usize) {
                proof {
                    assert forall|y: int|
                        0 <= y < xs.len() && same_cells(
                            a.den(),
                            #[trigger] xs[y].den(),
                        ) implies r@.contains(y as usize) by {
                        assert(xs[y] is Stores);
                        assert(xs[y]->Stores_target.node.den() == target.node.den());
                    }
                }
                return r;
            }
        }
        &[]
    }
}

} // verus!
