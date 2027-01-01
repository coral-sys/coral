//! **What `RangeContents::settle` asks of the step that was sent** ([`was_sent`]), in the words of
//! `launch/send.rs`, and what is left once a launch was undone (`lemma_undone`).
#[cfg(verus_keep_ghost)]
use super::super::super::programs::*;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::deals::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::kept::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::ranges::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::send::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::spans::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::taking::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::source::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::{Launched, Made, Source};
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::Span;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::RangeView;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::own::view::OwnerView;
use crate::own::{SentStep, StepRequest};
use super::super::RangeContents;
use vstd::prelude::*;

verus! {

/// **A step as it was sent.**
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(in crate::seam::memory) ghost struct StepWas {
    /// The owner when the launch began.
    pub before: OwnerView,
    /// The owner that was asked for the step.
    pub owner: OwnerView,
    /// What it was asked.
    pub request: StepRequest,
    /// What it answered.
    pub sent: SentStep,
    /// The addresses that the launch points to.
    pub at: Seq<u64>,
}

/// An argument that the program takes for good came from an array that lies over just the range
/// `span`, or from zeros that were made for this range.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn is_placed(
    map: RangeView,
    made: Seq<Made>,
    source: Source,
    span: Span,
) -> bool {
    match source {
        Source::Laid(id) => map.is_whole(span.at as int, span.len as int, id),
        Source::Cut(..) => false,
        Source::Zeros(k) => k < made.len() && made[k as int].span == span && made[k as int].donated,
    }
}

/// **What the program takes for good lies on its argument's range, or was made for it**, and zeros
/// that it takes for good are those of such an argument.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn sources_placed(
    wire: ProgramWire,
    map: RangeView,
    made: Seq<Made>,
    arguments: Seq<Span>,
    sources: Seq<Source>,
) -> bool {
    &&& forall|i: int|
        0 <= i < sources.len() && wire.takes@[i].donated ==> is_placed(
            map,
            made,
            #[trigger] sources[i],
            arguments[i],
        )
    &&& forall|k: int|
        0 <= k < made.len() && (#[trigger] made[k]).donated ==> exists|i: int|
            0 <= i < sources.len() && wire.takes@[i].donated && #[trigger] sources[i]
                == Source::Zeros(k as usize)
}

/// **The memory `c` is the one that the step `was` was sent from**, before anything of the step is
/// written down in it, and the owner is `o2` now.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn was_sent(
    c: RangeContents,
    program: Loaded,
    launch: Launched,
    made: Seq<Made>,
    was: StepWas,
    o2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    let (arguments, results) = (launch.arguments@, launch.results@);
    let p = Prepared {
        c,
        m: c.mem(),
        dev: c.told().dev,
        made,
        arguments,
        sources: launch.sources@,
    };
    &&& sent_from(p, program, was, o2, file_did)
    &&& program_fits(program, program.data(), was.owner)
    &&& arguments_right(program.wire, was.at, c.map@, arguments)
    &&& results_right(program.wire, was.at, c.map@, arguments, results)
    &&& sources_placed(program.wire, c.map@, made, arguments, launch.sources@)
    &&& all_end(arguments) && all_end(results)
}

/// All values that a launch made.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn made_listed(made: Seq<Made>) -> ISet<DeviceValue> {
    ISet::new(
        |x: DeviceValue|
            exists|k: int|
                0 <= k < made.len() && listed((#[trigger] made[k]).array.values@).contains(x),
    )
}

impl RangeContents {
    /// **The memory stays right for the owner** when values are given up that it does not name.
    pub(in crate::seam::memory) proof fn lemma_gave_apart(
        &self,
        o: OwnerView,
        o2: OwnerView,
        dev: DeviceId,
        gone: ISet<DeviceValue>,
    )
        requires
            self.wf(o, dev),
            gave_up(o, o2, gone),
            gone.disjoint(named(self.laid@)),
        ensures
            self.wf(o2, dev),
    {
        assert forall|x: DeviceValue| #[trigger] self.names(x) implies o2.values.contains_key(x)
            && o2.values[x] == o.values[x] by {
            self.lemma_named(o, dev, x);
            assert(named(self.laid@).contains(x)) by {
                reveal(named);
            }
            assert(!gone.contains(x));
            reveal(gave_up);
            assert(o2.values.contains_key(x));
        }
        assert(o2.chips == o.chips) by {
            reveal(gave_up);
        }
        self.lemma_owner_went_on(o, o2, dev);
    }

    /// **A launch that was undone left the memory right for the owner**: what was given up is none
    /// of the memory's. The memory itself is not asked, so it is as it was.
    pub(in crate::seam::memory) proof fn lemma_undone(
        &self,
        o: OwnerView,
        o2: OwnerView,
        m: Mem,
        dev: DeviceId,
        made: Seq<Made>,
    )
        requires
            prepared(o, *self, m, dev, made),
            gave_up(o, o2, made_listed(made)),
        ensures
            self.wf(o2, dev),
            self.mem() == m,
    {
        reveal(prepared);
        assert(made_listed(made).disjoint(named(self.laid@))) by {
            reveal(made_listed);
            reveal(made_apart);
        }
        self.lemma_gave_apart(o, o2, dev, made_listed(made));
    }

    /// Memories that say the same are right for the same owner.
    pub(in crate::seam::memory) proof fn lemma_same_memory(
        &self,
        m2: &RangeContents,
        o: OwnerView,
        dev: DeviceId,
    )
        requires
            self.wf(o, dev),
            m2.same_but_table(self),
            m2.laid@ == self.laid@,
        ensures
            m2.wf(o, dev),
    {
        reveal(RangeContents::wf);
    }
}

/// What the last call of the driver took and gave.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn ran_last(o: OwnerView) -> RanLists {
    match o.calls.last() {
        CallMade::RanFile { ran, .. } => ran,
        _ => arbitrary(),
    }
}

/// **What the last call gave, over the ranges of the launch's results.** It is what the launch's
/// note has (`note_of`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn gives_of(
    program: Loaded,
    dev: DeviceId,
    results: Seq<Span>,
    o: OwnerView,
) -> Seq<LaidBytes> {
    let p = program.data();
    results_of(p.gives, p.chips, all_on(dev, results), ran_last(o).gives)
}

} // verus!
