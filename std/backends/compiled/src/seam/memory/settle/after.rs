//! **What a launch that the device took leaves on the ranges** ([`RangeContents::settle`]), and how
//! a launch that it did not take is undone ([`RangeContents::undo`]).
//!
//! The step gives an array that it took for good its new bytes at once, so the memory is not right
//! for the owner any more until `settle` has written that down. A fault in here ends the device.
use super::super::super::programs::Loaded;
use super::super::super::stopped::CallStopped;
use super::super::super::words;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
use super::super::launch::{has_some, is_fresh, Launched, Made, Source};
use super::super::names::name_of;
use super::super::{copy_of, lost, Laid, LaidArray, Leaving, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::counted::*;
use super::free;
#[cfg(verus_keep_ghost)]
use super::layings::*;
#[cfg(verus_keep_ghost)]
use super::results::*;
#[cfg(verus_keep_ghost)]
use super::sent::*;
#[cfg(verus_keep_ghost)]
use super::to_lay::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::did;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::{DeviceOwner, DeviceValue, Watch};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::mem_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
use coral_backend_compiled_ranges::LaidId;
use coral_collections::nested_lists::NestedLists;
use coral_backend_compiled_model::laid::Laid as LaidBytes;
use coral_plan_schema::program::{ProgramArrayWire, ProgramGivesWire};
use vstd::prelude::*;

verus! {

/// **An array that is to be laid**, or one that is only given up (`lies` is false).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(super) ghost struct Laying {
    /// Its range.
    pub span: Span,
    /// What its program says that it is.
    pub wire: ProgramArrayWire,
    /// Its values.
    pub values: Seq<(usize, DeviceValue)>,
    /// The array as the memory gets it.
    pub over: LaidBytes,
    /// Whether it is laid.
    pub lies: bool,
}

/// The new arrays of each result, in the order of the results. `fresh` has them chip by chip, and
/// for each chip in the order of the results.
fn by_result(gives: &[ProgramGivesWire], chips: usize, fresh: &[DeviceValue]) -> (r: Result<
    NestedLists<(usize, DeviceValue)>,
    CallStopped,
>)
    requires
        forall|g: int| 0 <= g < gives@.len() ==> is_whole((#[trigger] gives@[g]).array.place),
    ensures
        r matches Ok(values) ==> values@.len() == gives@.len() && news_fit(
            gives@,
            chips as int,
            fresh@,
            chips as int,
            0,
        ) && forall|g: int|
            0 <= g < gives@.len() ==> #[trigger] values@[g] == new_list(
                gives@,
                chips as int,
                fresh@,
                g,
                chips as int,
            ),
        r matches Err(why) ==> why.lost_it(),
{
    let ghost (all, mesh) = (gives@, chips as int);
    let mut values: NestedLists<(usize, DeviceValue)> = NestedLists::with_lists(gives.len());
    let mut next: usize = 0;
    let mut chip: usize = 0;
    proof {
        reveal(news_fit);
    }
    while chip < chips
        invariant
            chip <= chips,
            all == gives@ && mesh == chips,
            forall|g: int| 0 <= g < gives@.len() ==> is_whole((#[trigger] gives@[g]).array.place),
            values@.len() == all.len(),
            next == counted(all, mesh, chip as int, 0),
            news_fit(all, mesh, fresh@, chip as int, 0),
            forall|g: int|
                0 <= g < all.len() ==> #[trigger] values@[g] == new_list(
                    all,
                    mesh,
                    fresh@,
                    g,
                    chip as int,
                ),
        decreases chips - chip,
    {
        let mut i: usize = 0;
        while i < gives.len()
            invariant
                i <= all.len(),
                chip < chips,
                all == gives@ && mesh == chips,
                forall|g: int|
                    0 <= g < gives@.len() ==> is_whole((#[trigger] gives@[g]).array.place),
                values@.len() == all.len(),
                next == counted(all, mesh, chip as int, i as int),
                news_fit(all, mesh, fresh@, chip as int, i as int),
                forall|g: int|
                    0 <= g < all.len() ==> #[trigger] values@[g] == new_list(
                        all,
                        mesh,
                        fresh@,
                        g,
                        if g < i {
                            chip + 1
                        } else {
                            chip as int
                        },
                    ),
            decreases all.len() - i,
        {
            let ghost before = values@;
            assert(is_whole(gives@[i as int].array.place));
            if is_fresh(&gives[i]) && has_some(&gives[i].array, chip) {
                assert(is_new_on(all, mesh, chip as int, i as int));
                if next >= fresh.len() || values.push(i, (chip, fresh[next])).is_err() {
                    return Err(CallStopped::lost(words::LOST_ARRAY));
                }
                next += 1;
            } else {
                assert(!is_new_on(all, mesh, chip as int, i as int));
            }
            proof {
                lemma_news_fit(all, mesh, fresh@, chip as int, i as int);
                assert forall|g: int| 0 <= g < all.len() implies #[trigger] values@[g] == new_list(
                    all,
                    mesh,
                    fresh@,
                    g,
                    if g < i + 1 {
                        chip + 1
                    } else {
                        chip as int
                    },
                ) by {
                    let _ = before[g];
                }
            }
            i += 1;
        }
        proof {
            assert(news_fit(all, mesh, fresh@, chip + 1, 0)) by {
                reveal(news_fit);
            }
        }
        chip += 1;
    }
    Ok(values)
}

impl RangeContents {
    /// **Writes down what an execution did that the device took.** `fresh` are the new arrays, chip
    /// by chip, and for each chip in the order of the results.
    ///
    /// The memory after it is the one before with every result laid over its range, and it is right
    /// for the owner as the step left it. Of the owner only values change.
    ///
    /// **An array that came back in place needs no call here**: its entry keeps its number and its
    /// values, and the owner has the new bytes in just those. That each such argument was one whole
    /// array on its range, or zeros made for it, `was_sent` says (`sources_placed`).
    pub(in crate::seam::memory) fn settle<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        program: &Loaded,
        launch: &Launched,
        made: Vec<Made>,
        fresh: &[DeviceValue],
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            exists|was: StepWas| #[trigger]
                was_sent(*old(self), *program, *launch, made@, was, old(owner).view(), did::<D>())
                    && fresh@ == was.sent.made@,
        ensures
            final(owner).wf(),
            r is Ok ==> {
                let dev = old(self).told().dev;
                &&& final(self).wf(final(owner).view(), dev)
                &&& final(self).mem() == mem_of(
                    old(self).told().laid + gives_of(
                        *program,
                        dev,
                        launch.results@,
                        old(owner).view(),
                    ),
                )
                &&& final(owner).view() == (OwnerView {
                    values: final(owner).view().values,
                    ..old(owner).view()
                })
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        let ghost (m0, o0) = (*self, owner.view());
        proof {
            lemma_gave_none(o0, ISet::empty());
        }
        // A device without chips takes no launch.
        let chips = owner.chips();
        if chips == 0 {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        proof {
            assert(made@.len() == made.len());
        }
        let ghost w = lemma_settling(*self, *program, *launch, made@, o0, fresh@, did::<D>());
        proof {
            w.lemma_shape();
            assert forall|g: int| 0 <= g < program.wire.gives@.len() implies is_whole(
                (#[trigger] program.wire.gives@[g]).array.place,
            ) by {
                reveal(ported);
                assert(on_one_chip(program.wire.gives@[g].array.place, program.wire.mesh as int));
            }
        }
        let gives = &program.wire.gives;
        let values = by_result(gives.as_slice(), chips, fresh)?;
        let ghost (s, m) = (w.layings(), made@.len() as int);
        proof {
            w.lemma_news_there();
            w.lemma_all_ready();
            w.lemma_begins();
        }
        self.told = Ghost(ToldRanges { laid: w.came(), ..self.told@ });
        proof {
            assert(self.told() == (ToldRanges { laid: w.came(), ..m0.told() }));
            w.lemma_came_right(&*self);
        }
        self.lay_zeros(owner, made, Ghost(s))?;
        let ghost m1 = *self;
        self.note_long(launch)?;
        proof {
            m1.lemma_same_memory(&*self, owner.view(), w.dev());
            w.lemma_ends();
            assert forall|g: int| 0 <= g < values@.len() implies #[trigger] values@[g] == s[s.len()
                - values@.len() + g].values by {
                assert(s[m + g] == w.new_laying(g));
            }
        }
        self.lay_new(owner, program, launch.results.as_slice(), values, Ghost(s), Ghost(w.came()))?;
        proof {
            w.lemma_memory_after();
        }
        Ok(())
    }

    /// Lays each new result over its range, behind the zeros. `values` has the new arrays of each.
    fn lay_new<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        program: &Loaded,
        results: &[Span],
        values: NestedLists<(usize, DeviceValue)>,
        Ghost(s): Ghost<Seq<Laying>>,
        Ghost(base): Ghost<Seq<LaidBytes>>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            results@.len() == program.wire.gives@.len(),
            values@.len() == program.wire.gives@.len(),
            ends_with(s, program.wire.gives@, results@),
            forall|g: int|
                0 <= g < values@.len() ==> #[trigger] values@[g] == s[s.len() - values@.len()
                    + g].values,
            all_ready(
                old(owner).view(),
                old(self).told().dev,
                named(old(self).laid@),
                s,
                s.len() - values@.len(),
            ),
            old(self).mem() == mem_of(base + laid_of(s, s.len() - values@.len())),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).mem() == mem_of(base + laid_of(s, s.len() as int))
                &&& final(owner).view() == (OwnerView {
                    values: final(owner).view().values,
                    ..old(owner).view()
                })
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        let gives = &program.wire.gives;
        let mut values = values;
        let ghost (m0, o0, dev) = (*self, owner.view(), self.told().dev);
        let ghost m = s.len() - gives@.len();
        proof {
            lemma_gave_none(o0, ISet::empty());
            reveal(ends_with);
        }
        let mut i: usize = 0;
        while i < gives.len()
            invariant
                i <= gives@.len(),
                m0 == *old(self) && o0 == old(owner).view(),
                dev == m0.told().dev && m == s.len() - gives@.len() && 0 <= m,
                gives@ == program.wire.gives@,
                results@.len() == gives@.len(),
                ends_with(s, gives@, results@),
                owner.wf(),
                self.wf(owner.view(), dev),
                self.told().dev == dev,
                self.map@.allocations == m0.map@.allocations,
                owner.view() == (OwnerView { values: owner.view().values, ..o0 }),
                o0.calls.is_prefix_of(o0.calls),
                all_ready(owner.view(), dev, named(self.laid@), s, m + i),
                self.mem() == mem_of(base + laid_of(s, m + i)),
                values@.len() == gives@.len(),
                forall|g: int| i <= g < gives@.len() ==> #[trigger] values@[g] == s[m + g].values,
            decreases gives@.len() - i,
        {
            let ghost (o1, k, laid1, t1) = (owner.view(), m + i, self.laid@, self.told());
            assert(s[k].span == results@[i as int] && s[k].wire == gives@[i as int].array
                && s[k].lies == (gives@[i as int].into is Fresh) && k < s.len()) by {
                reveal(ends_with);
            }
            if is_fresh(&gives[i]) {
                let own = lost(values.swap_list(i, Vec::new()))?;
                let wire = copy_of(&gives[i].array);
                let array = LaidArray { wire, values: own, by: Some(name_of(program)) };
                let ghost it = Laid::Array(array);
                proof {
                    assert(kind_of(wire) == kind_of(gives@[i as int].array));
                    lemma_next_may_lie(o1, dev, laid1, s, k, array);
                }
                self.lay(owner, results[i], Laid::Array(array))?;
                proof {
                    lemma_laid_next(
                        AtOnce { owner: o1, names: named(laid1) },
                        AtOnce { owner: owner.view(), names: named(self.laid@) },
                        dev,
                        s,
                        k,
                        base,
                        t1.laid,
                    );
                }
            } else {
                proof {
                    lemma_gave_none(o1, named(laid1).union(listed(s[k].values)));
                    lemma_ready_on(o1, o1, dev, named(laid1), named(laid1), s, k);
                }
            }
            i += 1;
        }
        proof {
            assert(m + i == s.len());
        }
        Ok(())
    }

    /// Lays the zeros that the program took for good, and gives the others up. They are the first
    /// of the list `s`.
    fn lay_zeros<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        made: Vec<Made>,
        Ghost(s): Ghost<Seq<Laying>>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            begins_with(s, made@),
            all_ready(old(owner).view(), old(self).told().dev, named(old(self).laid@), s, 0),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                let dev = old(self).told().dev;
                &&& final(self).wf(final(owner).view(), dev)
                &&& final(self).mem() == mem_of(
                    old(self).told().laid + laid_of(s, made@.len() as int),
                )
                &&& all_ready(
                    final(owner).view(),
                    dev,
                    named(final(self).laid@),
                    s,
                    made@.len() as int,
                )
                &&& final(owner).view() == (OwnerView {
                    values: final(owner).view().values,
                    ..old(owner).view()
                })
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        let ghost (m0, o0, dev, all) = (*self, owner.view(), self.told().dev, made@);
        let ghost base = m0.told().laid;
        let mut made = made;
        let ghost mut i: int = 0;
        proof {
            lemma_gave_none(o0, ISet::empty());
            assert(all.skip(0) =~= all);
            assert(base + laid_of(s, 0) =~= base);
        }
        while !made.is_empty()
            invariant
                m0 == *old(self) && o0 == old(owner).view(),
                dev == m0.told().dev && base == m0.told().laid,
                0 <= i <= all.len(),
                made@ == all.skip(i),
                begins_with(s, all),
                owner.wf(),
                self.wf(owner.view(), dev),
                self.told().dev == dev,
                self.map@.allocations == m0.map@.allocations,
                owner.view() == (OwnerView { values: owner.view().values, ..o0 }),
                o0.calls.is_prefix_of(o0.calls),
                all_ready(owner.view(), dev, named(self.laid@), s, i),
                self.mem() == mem_of(base + laid_of(s, i)),
            decreases made@.len(),
        {
            let ghost (o1, laid1, t1) = (owner.view(), self.laid@, self.told());
            let zeros = made.remove(0);
            proof {
                assert(zeros == all[i]);
                assert(made@ =~= all.skip(i + 1));
                assert(i < s.len() && s[i].span == zeros.span && s[i].wire == zeros.array.wire
                    && s[i].values == zeros.array.values@ && s[i].lies == zeros.donated) by {
                    reveal(begins_with);
                }
            }
            if zeros.donated {
                proof {
                    lemma_next_may_lie(o1, dev, laid1, s, i, zeros.array);
                }
                self.lay(owner, zeros.span, Laid::Array(zeros.array))?;
                proof {
                    lemma_laid_next(
                        AtOnce { owner: o1, names: named(laid1) },
                        AtOnce { owner: owner.view(), names: named(self.laid@) },
                        dev,
                        s,
                        i,
                        base,
                        t1.laid,
                    );
                }
            } else {
                free(owner, &zeros.array.values)?;
                proof {
                    let own = listed(s[i].values);
                    assert(own.disjoint(named(laid1))) by {
                        reveal(all_ready);
                    }
                    self.lemma_gave_apart(o1, owner.view(), dev, own);
                    let gone = named(laid1).union(own);
                    lemma_gave_none(o1, gone);
                    lemma_gave_more(o1, o1, owner.view(), gone, own);
                    lemma_ready_on(o1, owner.view(), dev, named(laid1), named(laid1), s, i);
                    reveal(gave_up);
                }
            }
            proof {
                i = i + 1;
            }
        }
        proof {
            assert(i == all.len());
        }
        Ok(())
    }

    /// **Gives up all that a launch made which the device did not take.** The memory names none of
    /// it (`lemma_undone`).
    pub(in crate::seam::memory) fn undo<D: ProgramDriver, W: Watch>(
        owner: &mut DeviceOwner<D, W>,
        made: &[Made],
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
        ensures
            final(owner).wf(),
            r is Ok ==> gave_up(old(owner).view(), final(owner).view(), made_listed(made@)),
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
    {
        let ghost (o0, all) = (owner.view(), made_listed(made@));
        let mut i: usize = 0;
        proof {
            lemma_gave_none(o0, all);
        }
        while i < made.len()
            invariant
                i <= made@.len(),
                o0 == old(owner).view() && all == made_listed(made@),
                owner.wf(),
                gave_up(o0, owner.view(), all),
                owner.view().calls == o0.calls && o0.calls.is_prefix_of(o0.calls),
            decreases made@.len() - i,
        {
            let ghost before = owner.view();
            free(owner, &made[i].array.values)?;
            proof {
                let own = listed(made@[i as int].array.values@);
                assert(own.subset_of(all)) by {
                    reveal(made_listed);
                }
                lemma_gave_more(o0, before, owner.view(), all, own);
            }
            i += 1;
        }
        Ok(())
    }

    /// Notes each long copy of the host's that this launch took whole.
    fn note_long(&mut self, launch: &Launched) -> (r: Result<(), CallStopped>)
        requires
            launch.arguments@.len() == launch.sources@.len(),
        ensures
            r matches Err(why) ==> why.lost_it(),
            final(self).laid@ == old(self).laid@,
            final(self).same_but_table(old(self)),
    {
        let mut i: usize = 0;
        while i < launch.sources.len()
            invariant
                launch.arguments@.len() == launch.sources@.len(),
                self.laid@ == old(self).laid@,
                self.same_but_table(old(self)),
            decreases launch.sources@.len() - i,
        {
            if let Source::Cut(copy, at) = launch.sources[i] {
                self.may_leave(copy, at, launch.arguments[i])?;
            }
            i += 1;
        }
        Ok(())
    }

    /// Notes a copy of the host's that this launch took, if it took all of it, the copy is long,
    /// and no packed launch needs its bytes for another array.
    fn may_leave(&mut self, copy: LaidId, at: usize, span: Span) -> (r: Result<(), CallStopped>)
        ensures
            r matches Err(why) ==> why.lost_it(),
            final(self).laid@ == old(self).laid@,
            final(self).same_but_table(old(self)),
    {
        if span.len < self.early.keeps || !self.is_whole(span, copy) {
            return Ok(());
        }
        let Some(Laid::Host { cuts, .. }) = self.laid.get(&copy.0) else {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        };
        if at >= cuts.len() || cuts[at].values.is_empty() {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        if !self.early.one_way(span, &cuts[at].wire) {
            return Ok(());
        }
        let sent = cuts[at].values[0].1;
        self.leaving.push(Leaving { copy, span, sent });
        Ok(())
    }
}

} // verus!
