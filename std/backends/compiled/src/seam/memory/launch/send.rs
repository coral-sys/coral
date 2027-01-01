//! **One launch, from its ranges to the owner's step** (`send`): each argument's source is found,
//! and the owner is asked for one step on just these arrays ([`was_sent`]).
use super::super::super::programs::Loaded;
use super::super::super::stopped::{in_time, told, CallStopped};
use super::super::names::{name_of, RangeAsker};
#[cfg(verus_keep_ghost)]
use super::super::settle::sent::{is_placed, sources_placed};
#[cfg(verus_keep_ghost)]
use super::super::settle::sent::StepWas;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::{flats_right, lemma_flat};
use super::super::{RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::fresh::{calls_grew, lemma_calls_grew, lemma_quiet_grew};
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::ranges::{all_of, is_of, lemma_all_of};
#[cfg(verus_keep_ghost)]
use super::request::*;
#[cfg(verus_keep_ghost)]
use super::source::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::taking::*;
use super::{Made, Source};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::line::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::{DeviceOwner, SentStep};
#[cfg(verus_keep_ghost)]
use crate::own::{did, StepRequest};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::RangeView;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
use coral_spec::execution::memory::{DeviceId, Mem};
use coral_backend_compiled_ranges::Owned;
use vstd::prelude::*;

verus! {

/// **A launch that was sent**, with all that was found for it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(in crate::seam::memory) ghost struct Prepared {
    /// The memory when the step was sent.
    pub c: RangeContents,
    /// What it had when the launch began, and has still.
    pub m: Mem,
    /// Its device.
    pub dev: DeviceId,
    /// The zeros that were made.
    pub made: Seq<Made>,
    /// The range of each argument.
    pub arguments: Seq<Span>,
    /// Where each argument came from.
    pub sources: Seq<Source>,
}

impl Prepared {
    /// Each of the first `n` sources has arrays that hold what the memory has on the range of its
    /// argument.
    #[verifier::opaque]
    pub(in crate::seam::memory) open spec fn found(
        self,
        o: OwnerView,
        wire: ProgramWire,
        n: int,
    ) -> bool {
        forall|i: int|
            0 <= i < n ==> source_right(
                o,
                self.c.laid@,
                self.made,
                wire.takes@[i].array,
                wanted(self.m, self.dev, #[trigger] self.arguments[i]),
                self.sources[i],
            )
    }

    /// The request `r` asks for the program on just these arrays, and for each result where the
    /// program says.
    #[verifier::opaque]
    pub(in crate::seam::memory) open spec fn asked(
        self,
        r: StepRequest,
        program: Loaded,
        chips: int,
    ) -> bool {
        let all = all_arrays(self.c.laid@, self.made, self.sources);
        &&& r.program == program.id && r.chips@.len() == chips
        &&& forall|c: int|
            0 <= c < chips ==> (#[trigger] r.chips@[c]).takes@ == super::deals::picked(
                all,
                c,
                self.sources.len() as int,
            ) && r.chips@[c].gives@ == goes_on(
                program.wire.gives@,
                all,
                chips,
                c,
                program.wire.gives@.len() as int,
            )
    }
}

/// **What was sent** (`was`): from the owner `was.owner`, which has the values that were found, the
/// driver ran the request `was.request`, and the owner is `v2`. The launch's addresses in `was` are
/// not asked here.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn sent_from(
    p: Prepared,
    program: Loaded,
    was: StepWas,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    let v1 = was.owner;
    &&& went_on_but_values(was.before, v1, file_did) && prepared(v1, p.c, p.m, p.dev, p.made)
    &&& p.sources.len() == program.wire.takes@.len() && p.found(
        v1,
        program.wire,
        p.sources.len() as int,
    )
    &&& p.asked(was.request, program, v1.chips) && step_ran(v1, v2, was.request, was.sent, file_did)
}

/// **The step was sent**: from some owner, by some request, as `sent_from` says.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn is_sent(
    p: Prepared,
    program: Loaded,
    v: OwnerView,
    v2: OwnerView,
    sent: SentStep,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    exists|was: StepWas| #[trigger]
        sent_from(p, program, was, v2, file_did) && was.before == v && was.sent == sent
}

/// The step itself shows it.
proof fn lemma_is_sent(
    p: Prepared,
    program: Loaded,
    was: StepWas,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        sent_from(p, program, was, v2, file_did),
    ensures
        is_sent(p, program, was.before, v2, was.sent, file_did),
{
    reveal(is_sent);
}

/// The owner went on but for its values, and once more.
proof fn lemma_but_values_joins<D: ProgramDriver>(
    a: DeviceOwner<D>,
    b: DeviceOwner<D>,
    c: DeviceOwner<D>,
)
    requires
        went_on_but_values(a.view(), b.view(), did::<D>()),
        went_on_but_values(b.view(), c.view(), did::<D>()),
    ensures
        went_on_but_values(a.view(), c.view(), did::<D>()),
        calls_grew(a, c),
{
    lemma_quiet_joins(a.view().calls, b.view().calls, c.view().calls, did::<D>());
    lemma_quiet_grew(a, c);
}

/// What was found stays found by one more step of the preparing.
proof fn lemma_found_stays(
    p: Prepared,
    p2: Prepared,
    o: OwnerView,
    o2: OwnerView,
    wire: ProgramWire,
    n: int,
)
    requires
        p.found(o, wire, n),
        n <= p.sources.len(),
        p2.m == p.m && p2.dev == p.dev && p2.arguments == p.arguments,
        p2.sources.len() >= n,
        forall|i: int| 0 <= i < n ==> #[trigger] p2.sources[i] == p.sources[i],
        values_stay(o, o2),
        sources_stay(p.c.laid@, p.made, p2.c.laid@, p2.made),
    ensures
        p2.found(o2, wire, n),
{
    lemma_source_stays(o, o2, p.c.laid@, p.made, p2.c.laid@, p2.made);
    reveal(Prepared::found);
    assert forall|i: int| 0 <= i < n implies source_right(
        o2,
        p2.c.laid@,
        p2.made,
        wire.takes@[i].array,
        wanted(p2.m, p2.dev, #[trigger] p2.arguments[i]),
        p2.sources[i],
    ) by {
        assert(source_right(
            o,
            p.c.laid@,
            p.made,
            wire.takes@[i].array,
            wanted(p.m, p.dev, p.arguments[i]),
            p.sources[i],
        ));
        assert(p2.sources[i] == p.sources[i]);
    }
}

/// The arrays that were found name the chips in their order.
proof fn lemma_found_rise(p: Prepared, o: OwnerView, wire: ProgramWire)
    requires
        p.found(o, wire, p.sources.len() as int),
    ensures
        chips_rise(all_arrays(p.c.laid@, p.made, p.sources)),
{
    let all = all_arrays(p.c.laid@, p.made, p.sources);
    reveal(chips_rise);
    assert forall|i: int, j: int, k: int|
        0 <= i < all.len() && 0 <= j < k < all[i].values.len() implies (
    #[trigger] all[i].values[j]).0 < (#[trigger] all[i].values[k]).0 by {
        reveal(Prepared::found);
        reveal(source_right);
        let _ = p.arguments[i];
        reveal(values_hold);
    }
}

/// Each source that was found names some arrays.
proof fn lemma_found_there(p: Prepared, o: OwnerView, wire: ProgramWire)
    requires
        p.found(o, wire, p.sources.len() as int),
    ensures
        forall|i: int|
            0 <= i < p.sources.len() ==> arrays_from(
                p.c.laid@,
                p.made,
                #[trigger] p.sources[i],
            ) is Some,
{
    reveal(Prepared::found);
    reveal(source_right);
    assert forall|i: int| 0 <= i < p.sources.len() implies arrays_from(
        p.c.laid@,
        p.made,
        #[trigger] p.sources[i],
    ) is Some by {
        let _ = p.arguments[i];
    }
}

/// One more source, by what was made for it.
proof fn lemma_placed_more(
    wire: ProgramWire,
    map: RangeView,
    made: Seq<Made>,
    made2: Seq<Made>,
    arguments: Seq<Span>,
    sources: Seq<Source>,
    s: Source,
)
    requires
        sources_placed(wire, map, made, arguments, sources),
        made2.len() <= usize::MAX,
        is_for(
            map,
            made,
            made2,
            wire.takes@[sources.len() as int],
            arguments[sources.len() as int],
            s,
        ),
    ensures
        sources_placed(wire, map, made2, arguments, sources.push(s)),
{
    reveal(sources_placed);
    let (n, all) = (sources.len() as int, sources.push(s));
    assert forall|k: int| 0 <= k < made.len() implies made2[k] == #[trigger] made[k] by {
        if made2 != made {
            assert(made2.drop_last()[k] == made2[k]);
        }
    }
    assert forall|i: int| 0 <= i < all.len() && wire.takes@[i].donated implies is_placed(
        map,
        made2,
        #[trigger] all[i],
        arguments[i],
    ) by {
        if i < n {
            assert(all[i] == sources[i]);
            assert(is_placed(map, made, sources[i], arguments[i]));
        }
    }
    assert forall|k: int| 0 <= k < made2.len() && (#[trigger] made2[k]).donated implies exists|
        i: int,
    |
        0 <= i < all.len() && wire.takes@[i].donated && #[trigger] all[i] == Source::Zeros(
            k as usize,
        ) by {
        if k < made.len() {
            assert(made[k].donated);
            let i = choose|i: int|
                0 <= i < sources.len() && wire.takes@[i].donated && #[trigger] sources[i]
                    == Source::Zeros(k as usize);
            assert(all[i] == Source::Zeros(k as usize));
        } else {
            assert(all[n] == Source::Zeros(k as usize));
        }
    }
}

impl RangeContents {
    /// **The source of argument `i`**: by what a launch before noted of the array that lies there,
    /// as nearly always; else it is looked up, or made. `of`: whose the range is, if one look-up of
    /// this launch said it.
    fn one_source<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        (program, notes, i): (&Loaded, Option<usize>, usize),
        (span, of): (Span, Option<Owned>),
        made: &mut Vec<Made>,
    ) -> (r: Result<Source, CallStopped>)
        requires
            old(owner).wf(),
            i < program.wire.takes@.len() && flats_right(program.flats@, program.wire.takes@),
            is_whole(program.wire.takes@[i as int].array.place),
            size_of(kind_of(program.wire.takes@[i as int].array)) == span.len,
            0 < span.len,
            span.at + span.len <= u64::MAX,
            of matches Some(own) ==> is_of(old(self).map@, span, own),
            prepared(
                old(owner).view(),
                *old(self),
                old(self).mem(),
                old(self).told().dev,
                old(made)@,
            ),
        ensures
            final(owner).wf(),
            final(self).told() == old(self).told() && final(self).map@ == old(self).map@,
            r matches Ok(s) ==> source_right(
                final(owner).view(),
                final(self).laid@,
                final(made)@,
                program.wire.takes@[i as int].array,
                wanted(old(self).mem(), old(self).told().dev, span),
                s,
            ),
            r matches Ok(s) ==> is_for(
                old(self).map@,
                old(made)@,
                final(made)@,
                program.wire.takes@[i as int],
                span,
                s,
            ),
            (r matches Err(why) ==> !why.lost_it()) ==> step_kept(
                *old(owner),
                *old(self),
                old(made)@,
                *final(owner),
                *final(self),
                final(made)@,
            ),
            calls_grew(*old(owner), *final(owner)),
    {
        proof {
            lemma_flat(program.flats@, program.wire.takes@, i as int);
            lemma_step_none(*owner, *self, made@);
            reveal(prepared);
        }
        let ghost takes = program.wire.takes@[i as int];
        let by = (i, program.flats.as_slice());
        let seen = self.by_note(notes, by, (span, of), Ghost(owner.view()), Ghost(takes));
        if let Some(one) = seen {
            return Ok(one);
        }
        let of = self.whose_still(span, of, false, Ghost(self.map@));
        let takes = &program.wire.takes[i];
        if let Some(why) = self.no_source(takes, span, of)? {
            let asks = RangeAsker::Argument(name_of(program), i);
            return Err(self.refusal(why, asks, span));
        }
        self.source(owner, takes, span, of, made)
    }

    /// **Finds the source of each argument and sends the step.** A refusal comes only before the
    /// driver ran anything.
    pub(super) fn send<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        program: &Loaded,
        arguments: &[Span],
        found: Vec<Option<Owned>>,
        made: &mut Vec<Made>,
    ) -> (r: Result<(SentStep, Vec<Source>), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            ported(program.wire) && flats_right(program.flats@, program.wire.takes@),
            program.wire.mesh == old(owner).view().chips,
            arguments@.len() == program.wire.takes@.len(),
            forall|i: int|
                0 <= i < arguments@.len() ==> 0 < (#[trigger] arguments@[i]).len && arguments@[i].at
                    + arguments@[i].len <= u64::MAX && size_of(
                    kind_of(program.wire.takes@[i].array),
                ) == arguments@[i].len,
            all_of(old(self).map@, arguments@, found@),
            old(made)@.len() == 0,
        ensures
            final(owner).wf(),
            final(self).told().dev == old(self).told().dev,
            r matches Ok(gave) ==> is_sent(
                Prepared {
                    c: *final(self),
                    m: old(self).mem(),
                    dev: old(self).told().dev,
                    made: final(made)@,
                    arguments: arguments@,
                    sources: gave.1@,
                },
                *program,
                old(owner).view(),
                final(owner).view(),
                gave.0,
                did::<D>(),
            ),
            r matches Ok(gave) ==> sources_placed(
                program.wire,
                final(self).map@,
                final(made)@,
                arguments@,
                gave.1@,
            ),
            final(self).map@.allocations == old(self).map@.allocations,
            r matches Err(why) ==> !why.lost_it() ==> final(owner).wf() && prepared(
                final(owner).view(),
                *final(self),
                old(self).mem(),
                old(self).told().dev,
                final(made)@,
            ) && went_on_but_values(old(owner).view(), final(owner).view(), did::<D>()),
            calls_grew(*old(owner), *final(owner)),
    {
        let ghost (o, m, dev, wire) = (*owner, self.mem(), self.told().dev, program.wire);
        proof {
            lemma_quiet_none(o.view().calls, did::<D>());
            lemma_quiet_grew(o, o);
            reveal(ported);
            assert(prepared(o.view(), *self, m, dev, made@)) by {
                reveal(prepared);
                reveal(made_apart);
            }
        }
        proof {
            lemma_all_of(self.map@, arguments@, found@, 0);
        }
        // Whether the map may have changed since `found`.
        let mut moved = false;
        let takes = &program.wire.takes;
        let mut i: usize = 0;
        while i < takes.len()
            invariant
                takes@ == wire.takes@,
                arguments@.len() == takes@.len(),
                forall|i: int|
                    0 <= i < arguments@.len() ==> 0 < (#[trigger] arguments@[i]).len
                        && arguments@[i].at + arguments@[i].len <= u64::MAX,
                o == *old(owner),
                m == old(self).mem() && dev == old(self).told().dev,
                owner.wf() && prepared(owner.view(), *self, m, dev, made@),
                self.told().dev == dev && made@.len() == 0,
                found@.len() == arguments@.len(),
                !moved ==> self.map@ == old(self).map@,
                self.map@.allocations == old(self).map@.allocations,
                went_on_but_values(o.view(), owner.view(), did::<D>()),
                calls_grew(o, *owner),
            decreases takes@.len() - i,
        {
            // What one array has is together.
            if !takes[i].donated && found[i].is_none() {
                moved = true;
                let ghost o1 = *owner;
                proof {
                    reveal(prepared);
                }
                let brought = self.bring_together(owner, arguments[i]);
                proof {
                    lemma_calls_grew(o, o1, *owner);
                    if brought is Ok {
                        lemma_but_values_joins(o, o1, *owner);
                        reveal(made_apart);
                    }
                }
                brought?;
            }
            i += 1;
        }
        // Nothing is laid from here on, so what one argument found is there until the launch is
        // sent.
        let mut sources: Vec<Source> = Vec::with_capacity(takes.len());
        let notes = self.laid.notes_of(program.id);
        let mut i: usize = 0;
        proof {
            reveal(Prepared::found);
            reveal(sources_placed);
        }
        while i < takes.len()
            invariant
                i <= takes@.len(),
                takes@ == wire.takes@,
                wire == program.wire,
                ported(wire) && flats_right(program.flats@, wire.takes@),
                arguments@.len() == takes@.len(),
                forall|i: int|
                    0 <= i < arguments@.len() ==> 0 < (#[trigger] arguments@[i]).len
                        && arguments@[i].at + arguments@[i].len <= u64::MAX && size_of(
                        kind_of(wire.takes@[i].array),
                    ) == arguments@[i].len,
                o == *old(owner),
                m == old(self).mem() && dev == old(self).told().dev,
                owner.wf() && prepared(owner.view(), *self, m, dev, made@),
                self.told().dev == dev,
                found@.len() == arguments@.len(),
                !moved ==> self.map@ == old(self).map@,
                all_of(old(self).map@, arguments@, found@),
                self.map@.allocations == old(self).map@.allocations,
                sources_placed(wire, self.map@, made@, arguments@, sources@),
                went_on_but_values(o.view(), owner.view(), did::<D>()),
                calls_grew(o, *owner),
                sources@.len() == i,
                (Prepared {
                    c: *self,
                    m,
                    dev,
                    made: made@,
                    arguments: arguments@,
                    sources: sources@,
                }).found(owner.view(), wire, i as int),
            decreases takes@.len() - i,
        {
            let ghost (o1, c1, had) = (*owner, *self, made@);
            let ghost p1 = Prepared {
                c: *self,
                m,
                dev,
                made: made@,
                arguments: arguments@,
                sources: sources@,
            };
            proof {
                reveal(prepared);
                reveal(ported);
                assert(is_whole(wire.takes@[i as int].array.place));
            }
            proof {
                lemma_all_of(old(self).map@, arguments@, found@, i as int);
            }
            let still = if moved {
                None
            } else {
                found[i]
            };
            let one = self.one_source(owner, (program, notes, i), (arguments[i], still), made);
            let ghost said = one;
            proof {
                lemma_calls_grew(o, o1, *owner);
                if !(said is Err && said->Err_0.lost_it()) {
                    lemma_but_values_joins(o, o1, *owner);
                }
            }
            let one = one?;
            let ghost before = sources@;
            sources.push(one);
            proof {
                let p2 = Prepared {
                    c: *self,
                    m,
                    dev,
                    made: made@,
                    arguments: arguments@,
                    sources: sources@,
                };
                assert forall|k: int| 0 <= k < i implies #[trigger] p2.sources[k]
                    == p1.sources[k] by {}
                assert(made.len() <= usize::MAX);
                lemma_placed_more(wire, self.map@, had, made@, arguments@, before, one);
                lemma_found_stays(p1, p2, o1.view(), owner.view(), wire, i as int);
                reveal(Prepared::found);
            }
            i += 1;
        }
        let ghost (o1, c1) = (*owner, *self);
        let ghost p = Prepared {
            c: *self,
            m,
            dev,
            made: made@,
            arguments: arguments@,
            sources: sources@,
        };
        proof {
            assert(c1.mem() == m) by {
                reveal(prepared);
            }
        }
        // Only a launch that nothing speaks against waits for one that runs.
        let answer = owner.make_room();
        let ghost said = answer;
        let ghost o2 = *owner;
        proof {
            lemma_asked_only(o, o1, o2, c1, made@, said is Ok || said->Err_0 is Refused);
        }
        in_time(told(answer)?)?;
        proof {
            lemma_found_stays(p, p, o1.view(), o2.view(), wire, sources@.len() as int);
            lemma_found_rise(p, o2.view(), wire);
            lemma_found_there(p, o2.view(), wire);
        }
        let chips = owner.chips();
        let request = self.request(chips, (program, notes), sources.as_slice(), made.as_slice())?;
        let answer = owner.submit(&request);
        let ghost said = answer;
        proof {
            match said {
                Ok(sent) => {
                    reveal(Prepared::asked);
                    reveal(sent_from);
                    let was = StepWas {
                        before: o.view(),
                        owner: o2.view(),
                        request,
                        sent,
                        at: Seq::empty(),
                    };
                    assert(sent_from(p, *program, was, owner.view(), did::<D>()));
                    lemma_ran_grew(o2, *owner, request, sent);
                    lemma_calls_grew(o, o2, *owner);
                },
                Err(why) => {
                    lemma_asked_only(o, o2, *owner, c1, made@, why is Refused);
                },
            }
        }
        let sent = told(answer)?;
        proof {
            let last = Prepared {
                c: *self,
                m: old(self).mem(),
                dev: old(self).told().dev,
                made: made@,
                arguments: arguments@,
                sources: sources@,
            };
            assert(last == p);
            let was = StepWas {
                before: o.view(),
                owner: o2.view(),
                request,
                sent,
                at: Seq::empty(),
            };
            lemma_is_sent(last, *program, was, owner.view(), did::<D>());
        }
        Ok((sent, sources))
    }
}

/// **A call of the owner's that changed no value**, or that was not done: with `kept`, all that was
/// prepared is as it was; without it only the driver's list is told.
proof fn lemma_asked_only<D: ProgramDriver>(
    o: DeviceOwner<D>,
    o1: DeviceOwner<D>,
    o2: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
    kept: bool,
)
    requires
        went_on_but_values(o.view(), o1.view(), did::<D>()),
        prepared(o1.view(), c, c.mem(), c.told().dev, made),
        o2.wf(),
        kept ==> went_on(o1.view(), o2.view(), did::<D>()),
        !kept ==> calls_grew(o1, o2),
    ensures
        calls_grew(o, o2),
        kept ==> {
            &&& prepared(o2.view(), c, c.mem(), c.told().dev, made)
            &&& went_on_but_values(o.view(), o2.view(), did::<D>())
            &&& values_stay(o1.view(), o2.view())
            &&& sources_stay(c.laid@, made, c.laid@, made)
        },
{
    lemma_quiet_grew(o, o1);
    if kept {
        lemma_step_refused(o1, c, made, o2);
        lemma_but_values_joins(o, o1, o2);
    } else {
        lemma_calls_grew(o, o1, o2);
    }
}

/// A step that ran adds to the driver's list.
proof fn lemma_ran_grew<D: ProgramDriver>(
    o: DeviceOwner<D>,
    o2: DeviceOwner<D>,
    r: StepRequest,
    sent: SentStep,
)
    requires
        step_ran(o.view(), o2.view(), r, sent, did::<D>()),
    ensures
        calls_grew(o, o2),
{
    reveal(step_ran);
    reveal(quiet);
    let (a, b) = (o.view().calls, o2.view().calls);
    assert(a.is_prefix_of(b.drop_last()));
    assert(a =~= b.subrange(0, a.len() as int)) by {
        assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
            assert(b.drop_last()[i] == a[i]);
        }
    }
}

} // verus!
