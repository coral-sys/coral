//! **What a port or an output asks for, and that its view has exactly that**: one statement for
//! every view of a unit, whatever its coordinates are called.
//!
//! A port asks for each item, each of its members and each element of the member's value; an output
//! asks for the same of the items that store it. The view gives points. The statement
//! (`PointsWanted::exact`) says that the points and what is asked for are one to one. It is a fact
//! about a memory: the coordinates after the element are fixed by the view's guards, and the guards
//! load index words. So it is asked wherever the facts of the unit's first event hold
//! (`PointsWanted::always`), and of nothing else: no table, page, block or request is named.
//!
//! What each clause is for, by what a wrong plan or a wrong contract could do without it:
//!
//! 1. `reached`: a guard takes away a point that the member count promises. The kernel would read,
//!    or store, fewer elements than the graph's value has.
//! 2. `one_point`: one element at two points. Without `T[s + 1] > t` a token `t` is at a point of
//!    its own request and at one of the next request's too, so its element could be read from
//!    another request's page.
//! 3. `asked_for`: a point that nobody asked for. An output would store for an item that does not
//!    store it, or for a member that it does not have; the count of a port and its view would speak
//!    of different members.
//! 4. `known`: a member count or a live term without a value. The core reads such a count as 0 and
//!    takes such an item for one that stores nothing: the clauses above would be true of nothing.
//!    The item count is the caller's to know: an item count without a value has no items here
//!    (`counts_kept` in `unit` says that it loads no word).
//! 5. `loaded`: a cell whose place hangs on a word that nobody wrote. **No proof draws on this
//!    clause.** Where a value lies by a view and the reference has one, each word of its place has
//!    a value (`view_scalar`), and the value rules show that a port's value lies there. It is asked
//!    for what it catches before them: a contract that says nothing of a table which only its
//!    port's view loads. DeepSeek-V4's attention over compressed pages is of this kind: its first
//!    event copies the page table into a list, and the later ones read the pages by that list. With
//!    the table's facts taken away and without this clause `verify_plan` accepts such a plan.
//!
//! That a view has an address at every point of its box, guards or not, is
//! `coral_plan_analysis::evaluates`' to say: an output is asked for that, and it needs the buffers'
//! base addresses, of which no fact speaks.
//!
//! An honest view needs the facts: that a list of starts never falls and reaches the last token
//! (each token has a request, and one), that a length is at least the tokens of the step (a count
//! of 0 or more), that a place lies on a page the request lists (the page is in the box).
//!
//! **Whose row a point reads** is not said here. The statement gives one point for an element, so
//! one value for each coordinate; the cell's offset and the port's name are terms of that one
//! point. Two others judge it, each for its half:
//! - *The cell and the name disagree*: a value rule asks that what was stored in this very cell has
//!   this very name (`coral-plan-dataflow`).
//! - *Both speak of another request*, one point for each element all the same: the members of an
//!   item have to be the steps that the graph's window names (`members_exact`, a part of
//!   `invocation_names_ok`, which each step's record is checked for).
//!
//! **That the facts have a source** is not said either: where no memory satisfies them the
//! statement is true of every view. The check of each fact's source refuses such facts
//! (`reaching_defs_ok`).
//!
//! That two elements of an output share no byte is the overlap rule's, not this one's.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::paged_read::one_point;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// What a port or an output asks its view for.
pub ghost struct PointsWanted {
    /// The view.
    pub view: View,
    /// The item count.
    pub items: Affine,
    /// The member count of an item.
    pub members: Affine,
    /// The terms that say which items store it: none for a port.
    pub live: Seq<Affine>,
    /// The coordinate that memory fixes from the item, for the count and the live terms.
    pub pin: PinRef,
    /// The elements of a member.
    pub len: int,
    /// The words that the cells load, each as a term.
    pub loads: Seq<Affine>,
}

impl PointsWanted {
    /// Item `i` is there.
    // verus-lint: allow(no-new-open-spec): one inequality
    pub open spec fn item(self, m: Mem, args: Args, i: int) -> bool {
        eval_affine(m, args, Seq::empty(), self.items) matches Some(n) && 0 <= i < n
    }

    /// The members of item `i`.
    // verus-lint: allow(no-new-open-spec): one evaluation
    pub open spec fn count(self, m: Mem, args: Args, i: int) -> Option<int> {
        pin_eval(m, args, self.pin, seq![i], self.members)
    }

    /// Item `i` stores its values: a port has no live term, so there it is every item.
    #[verifier::opaque]
    pub open spec fn stores(self, m: Mem, args: Args, i: int) -> bool {
        forall|l: int|
            #![trigger self.live[l]]
            0 <= l < self.live.len() ==> (pin_eval(
                m,
                args,
                self.pin,
                seq![i],
                self.live[l],
            ) matches Some(x) && x >= 0)
    }

    /// Element `e` of member `j` of item `i` is asked for.
    // verus-lint: allow(no-new-open-spec): the element that each clause speaks of
    pub open spec fn element(self, m: Mem, args: Args, i: int, j: int, e: int) -> bool {
        &&& self.item(m, args, i) && self.stores(m, args, i)
        &&& self.count(m, args, i) matches Some(c) && 0 <= j < c
        &&& 0 <= e < self.len
    }

    /// Each element that is asked for has a point.
    #[verifier::opaque]
    pub open spec fn reached(self, m: Mem, args: Args) -> bool {
        forall|i: int, j: int, e: int|
            self.element(m, args, i, j, e) ==> #[trigger] has_point(m, args, self.view, i, j, e)
    }

    /// Each point is of an element that is asked for.
    #[verifier::opaque]
    pub open spec fn asked_for(self, m: Mem, args: Args) -> bool {
        forall|pt: Point| #[trigger]
            point_ok(m, args, self.view, pt) ==> pt.len() >= 3 && self.element(
                m,
                args,
                pt[0],
                pt[1],
                pt[2],
            )
    }

    /// Each item has a count of 0 or more, and each of its live terms a value.
    #[verifier::opaque]
    pub open spec fn known(self, m: Mem, args: Args) -> bool {
        forall|i: int| #[trigger]
            self.item(m, args, i) ==> {
                &&& self.count(m, args, i) matches Some(c) && c >= 0
                &&& forall|l: int|
                    0 <= l < self.live.len() ==> pin_eval(
                        m,
                        args,
                        self.pin,
                        seq![i],
                        #[trigger] self.live[l],
                    ) is Some
            }
    }

    /// Each word that a point loads has a value there.
    #[verifier::opaque]
    pub open spec fn loaded(self, m: Mem, args: Args) -> bool {
        forall|pt: Point, l: int|
            #![trigger point_ok(m, args, self.view, pt), self.loads[l]]
            point_ok(m, args, self.view, pt) && 0 <= l < self.loads.len() ==> eval_affine(
                m,
                args,
                pt,
                self.loads[l],
            ) is Some
    }

    /// **The points of the view and what is asked for are one to one**, at one memory.
    // verus-lint: allow(no-new-open-spec): the clauses, each opaque
    pub open spec fn exact(self, m: Mem, args: Args) -> bool {
        &&& self.reached(m, args) && one_point(m, args, self.view)
        &&& self.asked_for(m, args) && self.known(m, args) && self.loaded(m, args)
    }

    /// **The statement**: so it is in every memory where the facts `pre` hold, at every argument in
    /// the ranges `ps`.
    #[verifier::opaque]
    pub open spec fn always(self, ps: Seq<Ivl>, pre: Seq<AssertData>) -> bool {
        forall|m: Mem, args: Args| #[trigger]
            params_in(args, ps) && #[trigger] ints_hold(asserts_den(pre), m, args) ==> self.exact(
                m,
                args,
            )
    }
}

// ---------------------------------------------------------------- The data
/// What a port or an output asks for, as the plan has it: `find_points` finds the points, and
/// `PointsKept` asks it once for each question.
pub struct PointsWantedData<'a> {
    /// The view.
    pub view: &'a ViewData,
    /// The item count.
    pub items: &'a AffineData,
    /// The member count of an item.
    pub members: &'a AffineData,
    /// The terms that say which items store it: none for a port.
    pub live: &'a Vec<AffineData>,
    /// The pinned coordinate.
    pub pin: &'a Option<PinData>,
    /// The words that the cells load, each as a term.
    pub loads: &'a Vec<AffineData>,
    /// The elements of a member.
    pub len: u64,
}

impl PointsWantedData<'_> {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data
    pub open spec fn den(self) -> PointsWanted {
        PointsWanted {
            view: self.view.den(),
            items: self.items.den(),
            members: self.members.den(),
            live: affines_den(self.live@),
            pin: opt_pin(*self.pin),
            loads: affines_den(self.loads@),
            len: self.len as int,
        }
    }
}

} // verus!
