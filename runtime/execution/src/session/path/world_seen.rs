//! **The world that a session's trace names is the one that its devices hold** (`lemma_world`): the
//! session's logs, graphs, memory, host work and joins, read off its sides, are what a look at
//! every row gives (`Sides::look`). `PathParts::look_world` does this for a path's own sides.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::PathParts;
#[cfg(verus_keep_ghost)]
use super::{groups::gpu_ids_of, joins::joins_of};
#[cfg(verus_keep_ghost)]
use crate::session::producer::{captures_of, given_of, lemma_given_and_captured};
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::{lemma_one_world, of_gpu, of_host, world_is};
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::session::SubmissionRecords;
use vstd::prelude::*;

verus! {

/// The world of the sides `s`, in the form that the release claim uses.
pub closed spec fn world_of<B: Backend>(s: Sides<B>) -> SubmissionRecords {
    SubmissionRecords {
        sid: s.sid(),
        logs: s.logs(),
        captured: captures_of(&s),
        given: given_of(&s),
        ran: s.ran(),
        device_handles: gpu_ids_of(s.devices()),
        joins: joins_of(s.devices()),
    }
}

/// The fields of `world_of`, for a proof outside the path: a session's trace has the same.
pub proof fn lemma_world_fields<B: Backend>(s: Sides<B>)
    ensures
        ({
            let w = world_of(s);
            &&& w.sid == s.sid() && w.logs == s.logs() && w.ran == s.ran()
            &&& w.captured == captures_of(&s) && w.given == given_of(&s)
            &&& w.device_handles == gpu_ids_of(s.devices()) && w.joins == joins_of(s.devices())
        }),
{
}

/// **`world_of` is what the handles and the hosts hold, field by field, and nothing else.**
pub proof fn lemma_world<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
    ensures
        world_is(world_of(s), s.sid(), s.devices(), s.hosts()),
{
    let (ds, hs) = (s.devices(), s.hosts());
    reveal(world_is);
    reveal(of_gpu);
    reveal(of_host);
    s.lemma_logs_are_logs(s.logs());
    reveal(Sides::logs_are);
    lemma_given_and_captured(&s);
    assert(gpu_ids_of(ds) =~= ds.map_values(|b: B| b.view().device.0 as u64));
    assert(joins_of(ds) =~= ds.map_values(|b: B| b.view().joins));
    assert forall|x: DeviceId| #[trigger] s.logs().contains_key(x) implies of_gpu(ds, x) || of_host(
        hs,
        x,
    ) by {
        if exists|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x {
            let d = choose|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x;
            assert(ds[d].view().device == x);
        } else {
            let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == x;
            assert(hs[j].host() == x);
        }
    }
    s.lemma_ran_lens();
    s.lemma_owners_apart();
    assert forall|j: int, n: int| 0 <= j < hs.len() implies (#[trigger] s.ran().contains_key(
        (hs[j].host(), n),
    ) <==> 0 <= n < hs[j].ran().len()) && (0 <= n < hs[j].ran().len() ==> s.ran()[(hs[j].host(), n)]
        == hs[j].ran()[n]) by {
        assert(hs[j].ran().len() == hs[j].log().len());
        if 0 <= n < hs[j].ran().len() {
            s.lemma_ran_at(j, n);
        }
        if s.ran().contains_key((hs[j].host(), n)) {
            let i = s.lemma_ran_only((hs[j].host(), n));
            assert(hs[i].host() == hs[j].host());
        }
    }
    assert forall|j: int, n: int|
        0 <= j < hs.len() && 0 <= n < hs[j].ran().len() implies #[trigger] s.ran()[(
        hs[j].host(),
        n,
    )] == hs[j].ran()[n] by {
        assert(s.ran().contains_key((hs[j].host(), n)));
    }
    assert forall|k: (DeviceId, int)| #[trigger] s.ran().contains_key(k) implies of_host(
        hs,
        k.0,
    ) by {
        let i = s.lemma_ran_only(k);
        assert(hs[i].host() == k.0);
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **Looks at every row that this path has**: the seen world is the path's own. It asks each
    /// handle for its records (`records()`) and changes nothing.
    pub fn look_world(&self) -> (r: Tracked<DeviceRecordsSeen>)
        requires
            self.view().sides.inv(),
        ensures
            DeviceRecordsSeen::says(&r@) == world_of(self.view().sides),
    {
        let sides = self.look_sides();
        let r = sides.look();
        proof {
            lemma_world(*sides);
            lemma_one_world(
                DeviceRecordsSeen::says(&r@),
                world_of(*sides),
                sides.sid(),
                sides.devices(),
                sides.hosts(),
            );
        }
        r
    }
}

} // verus!
