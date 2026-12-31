//! **Frees the load's staging slots once the load was waited for**
//! ([`PathParts::release_load_staging`]). The load plan has a slot for every part of a weight that
//! a GPU receives, all of them pinned: as many bytes of host memory as the weights have. A slot is
//! reused by its length, and few later records need one of the same length, so without this call
//! the slots would stay pinned and unused for as long as the server runs.
//!
//! Every slot that a later record may take stays (`take::retire::none_takes`). For the path, the
//! call is like a wait that found nothing: no log changes, nothing is in flight, and only free
//! slots go.
#[cfg(verus_keep_ghost)]
use super::stands::lemma_quiet_logs;
use super::*;
use crate::session::path::take::retire::none_takes;
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::host_cache_slots::lemma_kept_some,
    crate::session::path::prepare::{lemma_plan_ready, plan_ready, plans_ready},
    crate::session::path::table_slots::sizes_are,
    crate::session::path::take::retire::{
        lemma_retire_staging_slot, load_alone, staging_slot_removed,
    },
    crate::session::path::submit::noted::lemma_table_open,
    crate::session::path::take::takes_asked,
    crate::session::path::view::is_load_record,
    coral_runtime_runner::runner::record::between::{
        lemma_evidence_set, lemma_slots_len, lemma_slots_set, lemma_stage_own,
    },
    coral_runtime_runner::runner::record::last_use::fills_seen::lemma_last_set,
    coral_runtime_runner::runner::sides::run_log,
    coral_runtime_plugin::plugin::backend::same_handle,
};

verus! {

/// **The path while slots are being freed**: with the sides `s` and the free slots `free`, and
/// otherwise as in `p`, where nothing is in flight and no outbox waits.
#[verifier::opaque]
spec fn goes_well<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
) -> bool {
    &&& quiet(p.sides, s) && s.inv() && s.live() && stands(p, d, s, free)
    &&& still(PathView { free, ..p }, over_path(p, p.sides)) && free.len() == p.free.len()
    &&& forall|x: int| 0 <= x < free.len() ==> (#[trigger] free[x]).kept@ == p.free[x].kept@
}

/// What the path keeps about its logs still holds without staging slot `n` of device `x`.
proof fn lemma_stands_less<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    x: usize,
    y: TransferSlots<B>,
    n: int,
)
    requires
        stands(p, d, s, free) && s.inv(),
        x < free.len() && staging_slot_removed(free[x as int], y, n),
    ensures
        stands(p, d, s, free.update(x as int, y)),
{
    let (l, e) = ((p.lists.0, p.lists.1), x as int);
    reveal(stands);
    assert forall|j: int| 0 <= j < y.stage@.len() implies free[e].stage@.contains(
        #[trigger] y.stage@[j],
    ) by {
        assert(y.stage@[j] == free[e].stage@[if j < n {
            j
        } else {
            j + 1
        }]);
    }
    assert forall|j: int| 0 <= j < y.reads@.len() implies free[e].reads@.contains(
        #[trigger] y.reads@[j],
    ) by {
        assert(y.reads@[j] == free[e].reads@[j]);
    }
    lemma_slots_set(s, free, e, y, p.next);
    lemma_evidence_set(s, free, e, y, l.0, l.1);
    lemma_last_set(s, l, free, x, y);
    lemma_slots_len(s, free, p.next);
    lemma_kept_some(s, l, (free, free.update(e, y)), p.in_flight, p.next);
}

/// Staging slot `n` of device `x` belongs to that handle.
proof fn lemma_whose<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    x: int,
    n: int,
)
    requires
        goes_well(p, d, s, free) && 0 <= x < free.len() && 0 <= n < free[x].stage@.len(),
    ensures
        s.inv() && s.live() && free.len() == s.devices().len(),
        B::slot(&free[x].stage@[n].slot).on == (
            s.sid(),
            s.devices()[x].view().device,
            s.devices()[x].view().number,
        ),
{
    reveal(goes_well);
    reveal(stands);
    lemma_stage_own(s, free, p.next, x, n);
    lemma_slots_len(s, free, p.next);
}

/// **Freeing one slot keeps `goes_well`.** `y`: device `x`'s lists without its staging slot `n`,
/// which no later submission takes; `s.1`: the sides after its memory was freed.
proof fn lemma_goes_on<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    free: Seq<TransferSlots<B>>,
    x: usize,
    y: TransferSlots<B>,
    n: int,
)
    requires
        goes_well(p, d, s.0, free) && !is_load_record(p.opened.1.raw.den(), p.next as int),
        x < free.len() && staging_slot_removed(free[x as int], y, n),
        load_alone(
            over_path(p, p.sides).count_inputs,
            B::slot(&free[x as int].stage@[n].slot).range.len() as int,
        ),
        s.1.inv() && s.1.live() && x < s.0.devices().len() == s.1.devices().len(),
        s.1.arena() == s.0.arena() && s.1.sid() == s.0.sid() && s.1.hosts() == s.0.hosts(),
        forall|e: int|
            0 <= e < s.0.devices().len() && e != x ==> #[trigger] s.1.devices()[e]
                == s.0.devices()[e],
        same_handle(s.0.devices()[x as int].view(), s.1.devices()[x as int].view()),
        run_log(s.1.devices()[x as int].view()) == run_log(s.0.devices()[x as int].view()),
    ensures
        goes_well(p, d, s.1, free.update(x as int, y)),
{
    let now = free.update(x as int, y);
    let o = over_path(p, p.sides);
    reveal(goes_well);
    lemma_stands_less(p, d, s.0, free, x, y, n);
    lemma_quiet_logs(p, d, s.0, s.1, now, x);
    lemma_quiet_trans(p.sides, s.0, s.1);
    assert(still(PathView { free: now, ..p }, o)) by {
        reveal(still);
        lemma_retire_staging_slot(
            o.count_inputs,
            o.devs,
            free,
            (x as int, y, n),
            (p.busy, o.given, o.made),
            (p.in_flight, p.landed),
            (p.depth, p.next),
        );
    }
}

/// **After all of them were freed**, the path is as a wait that found nothing would leave it, apart
/// from its free slots.
proof fn lemma_load_staging_all_freed<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.sides.live(),
        goes_well(p0, d, p1.sides, p1.free) && p1 == (PathView {
            sides: p1.sides,
            free: p1.free,
            ..p0
        }),
    ensures
        wait_or_read_applied(p0, p1, d, None) && path_state(p1, d) && p1.sides.live(),
{
    let s = p1.sides;
    reveal(goes_well);
    lemma_state(p0, d);
    lemma_parts_open(p0, d);
    assert(grew(p0.sides, s) && s.hosts() == p0.sides.hosts()) by {
        reveal(quiet);
    }
    assert(stands(p1, d, s, p1.free) && listed(p1.host, s, p1.lists, d)) by {
        reveal(stands);
    }
    assert(wait_or_read_applied(p0, p1, d, None)) by {
        reveal(wait_or_read_applied);
    }
    assert(landed_right(s, p1.lists, p1.landed, first_waiting(p1.in_flight, p1.next))) by {
        reveal(landed_right);
        reveal(stands);
    }
    assert(still(p1, over_path(p1, p0.sides))) by {
        reveal(still);
    }
    lemma_parts_close(p1, d, p0.sides);
    lemma_seen_same(p0, s, d);
    lemma_lists_stay(p0, p1, d, None);
    lemma_state_back(p0, p1, d, None);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **Frees the staging slots that only the load took**: every free slot of a length that no
    /// other plan and no block table uses. It is for a live path whose load was submitted and
    /// waited for, and on which nothing else was submitted. It guarantees what a wait that found
    /// nothing guarantees. Each slot is freed after a wait for its GPU (`Backend::free_slot`),
    /// which has nothing left to do.
    pub fn release_load_staging(&mut self)
        requires
            old(self).inv() && old(self)@.sides.live(),
            old(self)@.next > 0 && old(self)@.in_flight.len() == 0 && old(self)@.landed.len() == 0,
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            wait_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                false,
                Ok(None),
            ),
    {
        let ghost me = *self;
        let ghost (p0, d) = (self@, self.startup.served().d());
        let load = self.load_plan();
        proof {
            me.lemma_view_slots();
            me.lemma_view();
            lemma_state(p0, d);
            lemma_parts_open(p0, d);
            lemma_quiet_same(self.sides);
            reveal(table_kept);
            assert(goes_well(p0, d, self.sides, self.free@)) by {
                reveal(goes_well);
                reveal(still);
                assert(PathView { free: self.free@, ..p0 } == p0);
            }
        }
        let ghost of = (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes());
        let sizes = match &self.table {
            Some(t) => {
                proof {
                    lemma_table_open(p0, *t);
                }
                t.sizes()
            },
            None => {
                proof {
                    assert(false);
                }
                return;
            },
        };
        proof {
            assert(sizes_are(sizes@, of.2)) by {
                reveal(sizes_are);
            }
            assert(self.takes@.len() == of.0.plans@.len()) by {
                reveal(plans_ready);
            }
            assert forall|q: int| 0 <= q < self.takes@.len() implies takes_asked(
                (of.0, q),
                (#[trigger] self.takes@[q]).takes@,
            ) by {
                lemma_plan_ready(p0, self.takes@, q);
                reveal(plan_ready);
            }
        }
        let gpus = self.free.len();
        let mut x: usize = 0;
        while x < gpus
            invariant
                x <= gpus == self.free@.len(),
                *self == (PathParts { sides: self.sides, free: self.free, ..me }),
                p0 == me@ && of == (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes()) && of.1
                    == load,
                goes_well(p0, d, self.sides, self.free@) && !is_load_record(
                    p0.opened.1.raw.den(),
                    p0.next as int,
                ),
                self.takes@.len() == of.0.plans@.len() && sizes_are(sizes@, of.2),
                forall|q: int|
                    0 <= q < self.takes@.len() ==> takes_asked(
                        (of.0, q),
                        (#[trigger] self.takes@[q]).takes@,
                    ),
            decreases gpus - x,
        {
            let mut n = self.free[x].stage.len();
            while n > 0
                invariant
                    x < gpus == self.free@.len() && n <= self.free@[x as int].stage@.len(),
                    *self == (PathParts { sides: self.sides, free: self.free, ..me }),
                    p0 == me@ && of == (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes()) && of.1
                        == load,
                    goes_well(p0, d, self.sides, self.free@) && !is_load_record(
                        p0.opened.1.raw.den(),
                        p0.next as int,
                    ),
                    self.takes@.len() == of.0.plans@.len() && sizes_are(sizes@, of.2),
                    forall|q: int|
                        0 <= q < self.takes@.len() ==> takes_asked(
                            (of.0, q),
                            (#[trigger] self.takes@[q]).takes@,
                        ),
                decreases n,
            {
                n -= 1;
                let len = B::slot_range(&self.free[x].stage[n].slot).length();
                if none_takes(self.takes.as_slice(), load, sizes.as_slice(), len, Ghost(of)) {
                    let ghost (s0, free0) = (self.sides, self.free@);
                    proof {
                        lemma_whose(p0, d, s0, free0, x as int, n as int);
                    }
                    let mut to = self.free.remove(x);
                    let gone = to.stage.remove(n);
                    let ghost y = to;
                    self.free.insert(x, to);
                    self.sides.free_slot(x, gone.slot);
                    proof {
                        assert(self.free@ =~= free0.update(x as int, y));
                        assert(self.sides.live());
                        lemma_goes_on(p0, d, (s0, self.sides), free0, x, y, n as int);
                    }
                }
            }
            x += 1;
        }
        proof {
            me.lemma_view_back(&*self);
            self.lemma_view_slots();
            let p1 = self@;
            assert(p1.landed =~= p0.landed);
            assert(p1 == (PathView { sides: p1.sides, free: p1.free, ..p0 }));
            lemma_load_staging_all_freed(p0, p1, d);
            lemma_no_wait(p0, p1, d, false, me.table);
            assert(p1.free.len() == p0.free.len() && forall|e: int|
                0 <= e < p0.free.len() ==> (#[trigger] p1.free[e]).kept@ == p0.free[e].kept@) by {
                reveal(goes_well);
            }
            lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, p0, p1);
            me.lemma_still_ready(&*self);
        }
    }
}

} // verus!
