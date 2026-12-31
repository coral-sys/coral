//! The integer pass's write lists: per unit, the tiles of every buffer its events write. A write
//! view is listed when it stays in the buffers it names by the event's integer facts and its own
//! guards (`inside::view_fits_pre`), so an event may write at a place that a word names. A list
//! holds whole buffers: that two items never store to one place is for the outputs' rule.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::tiles::*;
use crate::inside::*;
use crate::order::*;
use coral_plan_ir::place::*;
use crate::int_pass::*;
use crate::reach_sound::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The tiles a fact reads
/// The tile list may only grow.
proof fn lemma_listed_grows(fr: FrameData, ts: Seq<usize>, us: Seq<usize>, b: int)
    requires
        run_listed(fr, ts, b),
        ts.is_prefix_of(us),
    ensures
        run_listed(fr, us, b),
{  /* reveals */
    reveal(has);
    reveal(run_listed);
    assert forall|k: int|
        fr.buffers@[b].first <= k < fr.buffers@[b].first + fr.buffers@[b].count implies has(
        us,
        #[trigger] tile_no(fr, b, k),
    ) by {
        assert(has(ts, tile_no(fr, b, k)));
        let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i] == tile_no(fr, b, k);
        assert(us[i] == ts[i]);
    }
}

/// The tiling inputs `list_run` needs.
spec fn tiling_ok(fr: FrameData, bs: Seq<usize>, nt: usize) -> bool {
    &&& bs.len() == fr.allocs@.len()
    &&& nt == first_tile_index(fr.allocs@, fr.allocs@.len())
    &&& forall|a: int|
        0 <= a < bs.len() ==> #[trigger] bs[a] == first_tile_index(fr.allocs@, a as nat)
}

/// Every number in `ts` is a tile.
spec fn below_nt(ts: Seq<usize>, nt: usize) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> #[trigger] ts[i] < nt
}

proof fn lemma_view_ok_grows(
    f: FrameData,
    pre: Seq<AssertData>,
    s: Seq<usize>,
    t: Seq<usize>,
    v: ViewData,
)
    requires
        write_view_ok(f, pre, s, v),
        s.is_prefix_of(t),
    ensures
        write_view_ok(f, pre, t, v),
{  /* reveals */
    reveal(cells_listed);
    reveal(has);
    reveal(run_listed);
    assert forall|k: int| 0 <= k < v.write_units@.len() implies run_listed(
        f,
        t,
        (#[trigger] v.write_units@[k]).buffer.0 as int,
    ) by {
        lemma_listed_grows(f, s, t, v.write_units@[k].buffer.0 as int);
    }
}

/// Why an event's writes are not listed, when a write unit's offset loads a word.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WRITE_AT_WORD: &'static str =
    "an event writes at a place that a word names, and no fact or guard keeps the word in range";

/// Add every write view of event `e` to `wl`; `false` if a view may leave the buffers it names.
fn list_event_writes(
    fr: &FrameData,
    bs: &Vec<usize>,
    nt: usize,
    e: &EventData,
    wl: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiling_ok(*fr, bs@, nt),
        below_nt(old(wl)@, nt),
    ensures
        below_nt(final(wl)@, nt),
        old(wl)@.is_prefix_of(final(wl)@),
        ok ==> event_writes_ok(*fr, *e, final(wl)@),
{  /* reveals */
    proof {
        reveal(cells_listed);
        reveal(has);
        reveal(run_listed);
    }  /* reveals */
    proof {
        reveal(event_writes_ok);
    }
    let ghost w0 = wl@;
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            tiling_ok(*fr, bs@, nt),
            below_nt(wl@, nt),
            w0 == old(wl)@,
            w0.is_prefix_of(wl@),
            k <= e.writes@.len(),
            forall|k2: int|
                0 <= k2 < k ==> #[trigger] write_view_ok(*fr, e.int_pre@, wl@, e.writes@[k2]),
        decreases e.writes@.len() - k,
    {  /* reveals */
        proof {
            reveal(cells_listed);
            reveal(has);
            reveal(run_listed);
        }  /* reveals */
        proof {
            reveal(event_writes_ok);
        }
        let v = &e.writes[k];
        let ghost w1 = wl@;
        let fits = check_view_fits_given_facts(fr, v, &e.int_pre, steps);
        if fits {
            let mut c: usize = 0;
            while c < v.write_units.len()
                invariant
                    tiling_ok(*fr, bs@, nt),
                    below_nt(wl@, nt),
                    w0 == old(wl)@,
                    w0.is_prefix_of(w1),
                    w1.is_prefix_of(wl@),
                    c <= v.write_units@.len(),
                    forall|c2: int|
                        0 <= c2 < c ==> run_listed(
                            *fr,
                            wl@,
                            (#[trigger] v.write_units@[c2]).buffer.0 as int,
                        ),
                decreases v.write_units@.len() - c,
            {  /* reveals */
                proof {
                    reveal(cells_listed);
                    reveal(has);
                    reveal(run_listed);
                }  /* reveals */
                proof {
                    reveal(event_writes_ok);
                }
                let b = v.write_units[c].buffer.0;
                if b >= fr.buffers.len() as u64 || !buffer_ok(fr, b as usize) {
                    proof {
                        assert forall|i: int| 0 <= i < w0.len() implies w0[i] == wl@[i] by {
                            assert(w1[i] == w0[i]);
                        }
                    }
                    return false;
                }
                let ghost w2 = wl@;
                list_run(fr, bs, nt, b as usize, wl, steps);
                proof {
                    assert forall|c2: int| 0 <= c2 < c + 1 implies run_listed(
                        *fr,
                        wl@,
                        (#[trigger] v.write_units@[c2]).buffer.0 as int,
                    ) by {
                        if c2 < c {
                            lemma_listed_grows(*fr, w2, wl@, v.write_units@[c2].buffer.0 as int);
                        }
                    }
                    assert(w1.is_prefix_of(wl@)) by {
                        assert forall|i: int| 0 <= i < w1.len() implies w1[i] == wl@[i] by {
                            assert(w2[i] == w1[i]);
                        }
                    }
                }
                c += 1;
            }
            proof {
                assert(write_view_ok(*fr, e.int_pre@, wl@, *v));
            }
        } else {
            proof {
                assert forall|i: int| 0 <= i < w0.len() implies w0[i] == wl@[i] by {}
            }
            return false;
        }
        proof {
            assert forall|k2: int| 0 <= k2 < k + 1 implies #[trigger] write_view_ok(
                *fr,
                e.int_pre@,
                wl@,
                e.writes@[k2],
            ) by {
                if k2 < k {
                    lemma_view_ok_grows(*fr, e.int_pre@, w1, wl@, e.writes@[k2]);
                }
            }
            assert(w0.is_prefix_of(wl@)) by {
                assert forall|i: int| 0 <= i < w0.len() implies w0[i] == wl@[i] by {
                    assert(w1[i] == w0[i]);
                }
            }
        }
        k += 1;
    }
    true
}

/// Every unit's write list covers every write view of every event of its contract.
#[verifier::opaque]
pub open spec fn units_written(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>) -> bool {
    &&& a.len() == p.units@.len()
    &&& forall|u: int| 0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < ks.len()
    &&& forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j < ks[p.units@[u].contract.0 as int].events@.len()
            ==> #[trigger] event_writes_ok(
            p.frame,
            ks[p.units@[u].contract.0 as int].events@[j],
            a[u].writes@,
        )
}

/// Some write view of `e` loads a word in a write unit's offset. For the refusal's cause only; no
/// proof reads it.
fn writes_at_word(e: &EventData) -> (r: bool) {
    let mut k: usize = 0;
    while k < e.writes.len()
        decreases e.writes@.len() - k,
    {
        let v = &e.writes[k];
        let mut c: usize = 0;
        while c < v.write_units.len()
            decreases v.write_units@.len() - c,
        {
            if !v.write_units[c].offset.words.is_empty() {
                return true;
            }
            c += 1;
        }
        k += 1;
    }
    false
}

/// **The int pass's write lists of a whole plan**, one `Access` per unit (reads unused by the
/// pass).
pub fn collect_unit_writes(p: &PlanData, ks: &Vec<ContractData>, steps: &mut u64) -> (r: Result<
    Vec<Access>,
    Refusal,
>)
    requires
        forall|u: int| 0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < ks@.len(),
    ensures
        r matches Ok(a) ==> units_written(*p, ks@, a@),
{  /* reveals */
    proof {
        reveal(event_writes_ok);
        reveal(units_written);
    }
    let fr = &p.frame;
    let (bs, nt) = match tile_bases(fr) {
        Some(x) => x,
        None => {
            // verus-lint: allow(refusal-causes-asserted): the total tile count overflows usize, which no plan held in memory reaches
            return Err(reach_refusal("the frame's tiles cannot be numbered", None, Vec::new()));
        },
    };
    let mut a: Vec<Access> = Vec::new();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            *fr == p.frame,
            tiling_ok(*fr, bs@, nt),
            u <= p.units@.len(),
            a@.len() == u,
            forall|u2: int|
                0 <= u2 < p.units@.len() ==> (#[trigger] p.units@[u2]).contract.0 < ks@.len(),
            forall|u2: int, j: int|
                0 <= u2 < u && 0 <= j < ks@[p.units@[u2].contract.0 as int].events@.len()
                    ==> #[trigger] event_writes_ok(
                    p.frame,
                    ks@[p.units@[u2].contract.0 as int].events@[j],
                    a@[u2].writes@,
                ),
        decreases p.units@.len() - u,
    {  /* reveals */
        proof {
            reveal(event_writes_ok);
            reveal(units_written);
        }
        let c = p.units[u].contract.0;
        let nk = ks.len();
        proof {
            assert(p.units@[u as int].contract.0 < ks@.len());
        }
        assert(c < nk as u64);
        let k = &ks[c as usize];
        let mut wl: Vec<usize> = Vec::new();
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                *fr == p.frame,
                tiling_ok(*fr, bs@, nt),
                *k == ks@[c as int],
                below_nt(wl@, nt),
                j <= k.events@.len(),
                forall|j2: int|
                    0 <= j2 < j ==> #[trigger] event_writes_ok(p.frame, k.events@[j2], wl@),
            decreases k.events@.len() - j,
        {  /* reveals */
            proof {
                reveal(event_writes_ok);
                reveal(units_written);
            }
            let ghost w1 = wl@;
            proof {
                assert forall|j2: int| 0 <= j2 < j implies #[trigger] event_writes_ok(
                    p.frame,
                    k.events@[j2],
                    w1,
                ) by {}
            }
            if !list_event_writes(fr, &bs, nt, &k.events[j], &mut wl, steps) {
                if writes_at_word(&k.events[j]) {
                    return Err(
                        reach_refusal(
                            CAUSE_WRITE_AT_WORD,
                            Some(UnitIx(u as u64)),
                            refusal_number(j),
                        ),
                    );
                }
                return Err(
                    reach_refusal(
                        "an event writes a view outside the frame's buffers",
                        Some(UnitIx(u as u64)),
                        refusal_number(j),
                    ),
                );
            }
            proof {
                assert forall|j2: int| 0 <= j2 < j + 1 implies #[trigger] event_writes_ok(
                    p.frame,
                    k.events@[j2],
                    wl@,
                ) by {
                    if j2 < j {
                        assert forall|kk: int|
                            0 <= kk < k.events@[j2].writes@.len() implies #[trigger] write_view_ok(
                            p.frame,
                            k.events@[j2].int_pre@,
                            wl@,
                            k.events@[j2].writes@[kk],
                        ) by {
                            assert(event_writes_ok(p.frame, k.events@[j2], w1));
                            assert(write_view_ok(
                                p.frame,
                                k.events@[j2].int_pre@,
                                w1,
                                k.events@[j2].writes@[kk],
                            ));
                            lemma_view_ok_grows(
                                p.frame,
                                k.events@[j2].int_pre@,
                                w1,
                                wl@,
                                k.events@[j2].writes@[kk],
                            );
                        }
                    }
                }
            }
            j += 1;
        }
        a.push(Access { reads: Vec::new(), writes: wl });
        proof {
            assert(a@[u as int].writes@ == wl@);
        }
        u += 1;
    }
    Ok(a)
}

} // verus!
