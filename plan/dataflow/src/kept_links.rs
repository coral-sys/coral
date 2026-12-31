//! **The name links that hold at a plan's end, each asked once** (`EndLinks`). Every read of a
//! cache at one plan's units needs the same few links, and `own_name_end::link_at_end_x` looks for
//! the unit that gives one from the last unit back. So its answers are kept with the plan's index,
//! behind a lock that nobody waits for. A kept yes is right by the lock's own predicate; a kept no
//! only repeats what the look said.
#[cfg(verus_keep_ghost)]
use crate::reach_values::links_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::reaching_defs_int_ok;
use crate::reach_values::NameLinkData;
use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_linears};
use coral_collections::try_lock::TryLock;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linears_eq};
use vstd::prelude::*;
use vstd::rwlock::RwLockPredicate;

verus! {

/// Each link with a yes holds at the end of plan `q`.
pub struct HoldAtEnd {
    /// The deployment.
    pub d: Ghost<DeploymentData>,
    /// The plan.
    pub q: Ghost<int>,
}

impl RwLockPredicate<Vec<(NameLinkData, bool)>> for HoldAtEnd {
    // verus-lint: allow(no-new-open-spec): what the lock says of each answer
    open spec fn inv(self, kept: Vec<(NameLinkData, bool)>) -> bool {
        forall|i: int|
            0 <= i < kept@.len() && (#[trigger] kept@[i]).1 ==> holds_at_end(
                self.d@,
                self.q@,
                kept@[i].0,
            )
    }
}

/// Link `l` holds at the end of plan `q`.
// verus-lint: allow(no-new-open-spec): one name for `links_ok` at the unit count
pub open spec fn holds_at_end(d: DeploymentData, q: int, l: NameLinkData) -> bool {
    reaching_defs_int_ok(d.den()) ==> links_ok(
        d.den(),
        q as nat,
        d.plans@[q].units@.len() as int,
        l.den(),
    )
}

/// The answers so far about the end of one plan, to three questions: whether a unit shows the link
/// in the tables that it names, by the row's own position or as one that reads each row alone, and
/// whether one does in others that hold the same words (`own_name_tables`).
pub struct EndLinks {
    kept: TryLock<Vec<(NameLinkData, bool)>, HoldAtEnd>,
    alone: TryLock<Vec<(NameLinkData, bool)>, HoldAtEnd>,
    in_tables: TryLock<Vec<(NameLinkData, bool)>, HoldAtEnd>,
}

/// The question that was asked of a link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinkAsked {
    /// In the tables that the link names.
    Named,
    /// In the tables that it names, by a unit that reads each row alone (`values_alone`).
    Alone,
    /// In others that hold the same words.
    InOthers,
}

/// The two are one link.
fn same_link(a: &NameLinkData, b: &NameLinkData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    let position = affine_eq(&a.to.1, &b.to.1);
    position && linears_eq(&a.bounds, &b.bounds) && affines_eq(&a.guards, &b.guards) && affine_eq(
        &a.from.0,
        &b.from.0,
    ) && affine_eq(&a.from.1, &b.from.1) && affine_eq(&a.to.0, &b.to.0)
}

/// The same link once more.
fn copy_link(l: &NameLinkData) -> (r: NameLinkData)
    ensures
        r.den() == l.den(),
{
    NameLinkData {
        bounds: copy_linears(&l.bounds),
        guards: copy_affines(&l.guards),
        from: (copy_affine(&l.from.0), copy_affine(&l.from.1)),
        to: (copy_affine(&l.to.0), copy_affine(&l.to.1)),
    }
}

impl EndLinks {
    /// These answers are about the end of plan `q` of `d`.
    pub closed spec fn of(self, d: DeploymentData, q: int) -> bool {
        &&& self.kept.pred().d@ == d && self.kept.pred().q@ == q
        &&& self.alone.pred().d@ == d && self.alone.pred().q@ == q
        &&& self.in_tables.pred().d@ == d && self.in_tables.pred().q@ == q
    }

    /// The answers to one of the questions.
    fn answers(
        &self,
        asked: LinkAsked,
        Ghost(d): Ghost<DeploymentData>,
        Ghost(q): Ghost<int>,
    ) -> (r: &TryLock<Vec<(NameLinkData, bool)>, HoldAtEnd>)
        requires
            self.of(d, q),
        ensures
            r.pred().d@ == d && r.pred().q@ == q,
    {
        match asked {
            LinkAsked::Named => &self.kept,
            LinkAsked::Alone => &self.alone,
            LinkAsked::InOthers => &self.in_tables,
        }
    }

    /// No question yet.
    pub fn new(Ghost(d): Ghost<DeploymentData>, Ghost(q): Ghost<int>) -> (r: EndLinks)
        ensures
            r.of(d, q),
    {
        EndLinks {
            kept: TryLock::new(Vec::new(), Ghost(HoldAtEnd { d: Ghost(d), q: Ghost(q) })),
            alone: TryLock::new(Vec::new(), Ghost(HoldAtEnd { d: Ghost(d), q: Ghost(q) })),
            in_tables: TryLock::new(Vec::new(), Ghost(HoldAtEnd { d: Ghost(d), q: Ghost(q) })),
        }
    }

    /// What was said of link `l`, if it was asked so.
    pub fn told(
        &self,
        asked: LinkAsked,
        Ghost(d): Ghost<DeploymentData>,
        Ghost(q): Ghost<int>,
        l: &NameLinkData,
        steps: &mut u64,
    ) -> (r: Option<bool>)
        requires
            self.of(d, q),
        ensures
            r == Some(true) ==> holds_at_end(d, q, *l),
    {
        let lock = self.answers(asked, Ghost(d), Ghost(q));
        let (kept, place) = lock.try_take()?;
        let mut r = None;
        let mut i: usize = 0;
        while i < kept.len()
            invariant
                lock.pred().d@ == d && lock.pred().q@ == q,
                lock.pred().inv(kept),
                r == Some(true) ==> holds_at_end(d, q, *l),
            decreases kept@.len() - i,
        {
            *steps = steps.saturating_add(1);
            if same_link(&kept[i].0, l) {
                r = Some(kept[i].1);
                break;
            }
            i += 1;
        }
        place.put(kept);
        r
    }

    /// Keeps the answer `yes` about link `l`.
    pub fn keep(
        &self,
        asked: LinkAsked,
        Ghost(d): Ghost<DeploymentData>,
        Ghost(q): Ghost<int>,
        l: &NameLinkData,
        yes: bool,
    )
        requires
            self.of(d, q),
            yes ==> holds_at_end(d, q, *l),
    {
        let lock = self.answers(asked, Ghost(d), Ghost(q));
        if let Some((mut kept, place)) = lock.try_take() {
            kept.push((copy_link(l), yes));
            place.put(kept);
        }
    }
}

} // verus!
