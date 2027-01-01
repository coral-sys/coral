//! **What lies on the ranges once the device took a launch**, and how one thing is laid over
//! another. Every fault here ends the device: a launch's arrays are the device's by then.
use super::super::lies;
use super::super::words;
use super::super::stopped::{told_after, CallStopped};
#[cfg(verus_keep_ghost)]
use super::copy_moves::*;
#[cfg(verus_keep_ghost)]
use super::cut_moves::*;
#[cfg(verus_keep_ghost)]
use super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::moves::*;
#[cfg(verus_keep_ghost)]
use super::view::*;
use super::{lost, ChipValues, CutArray, Laid, LaidArray, Leaving, RangeContents, Span};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::kind_of;
#[cfg(verus_keep_ghost)]
use crate::own::view::{quiet, OwnerView};
use crate::own::{DeviceOwner, DeviceValue, Watch};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::size_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::mem_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::{in_parts, lives, part_of, Owned, RangeView};
use coral_backend_compiled_ranges::LaidId;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::LaidOver;
use vstd::prelude::*;

mod after;
mod back;
mod counted;
pub(super) mod layings;
mod results;
pub(super) mod sent;
mod to_lay;

verus! {

/// Each of these arrays is on its chip, by the end of its own copy.
#[verifier::opaque]
spec fn all_arrived<D: ProgramDriver, W: Watch>(
    owner: DeviceOwner<D, W>,
    values: Seq<(usize, DeviceValue)>,
) -> bool {
    forall|k: int| 0 <= k < values.len() ==> owner.own_arrived((#[trigger] values[k]).1)
}

/// Gives one array up. Whatever comes of it, the driver's calls go on from those before.
fn free_one<D: ProgramDriver, W: Watch>(owner: &mut DeviceOwner<D, W>, value: DeviceValue) -> (r:
    Result<(), CallStopped>)
    requires
        old(owner).wf(),
    ensures
        final(owner).wf(),
        r is Ok ==> final(owner).view() == (OwnerView {
            values: old(owner).view().values.remove(value),
            ..old(owner).view()
        }),
        r matches Err(why) ==> why.lost_it(),
        old(owner).view().calls.is_prefix_of(final(owner).view().calls),
{
    let gave = owner.free(value);
    proof {
        reveal(quiet);
        lemma_gave_none(old(owner).view(), ISet::empty());
    }
    told_after(gave)
}

/// Gives the arrays of a value up.
pub(super) fn free<D: ProgramDriver, W: Watch>(
    owner: &mut DeviceOwner<D, W>,
    values: &ChipValues,
) -> (r: Result<(), CallStopped>)
    requires
        old(owner).wf(),
    ensures
        final(owner).wf(),
        r is Ok ==> gave_up(old(owner).view(), final(owner).view(), listed(values@)) && none_left(
            final(owner).view(),
            listed(values@),
        ),
        r matches Err(why) ==> why.lost_it(),
        old(owner).view().calls.is_prefix_of(final(owner).view().calls),
{
    let ghost o = owner.view();
    let ghost all = listed(values@);
    let mut i: usize = 0;
    proof {
        lemma_gave_none(o, all);
    }
    while i < values.len()
        invariant
            i <= values@.len(),
            all == listed(values@),
            owner.wf(),
            gave_up(o, owner.view(), all),
            o == old(owner).view(),
            owner.view().calls == o.calls && o.calls.is_prefix_of(o.calls),
            forall|k: int|
                0 <= k < i ==> !owner.view().values.contains_key((#[trigger] values@[k]).1),
        decreases values@.len() - i,
    {
        let ghost before = owner.view();
        free_one(owner, values[i].1)?;
        proof {
            let x = values@[i as int].1;
            assert(all.contains(x)) by {
                reveal(listed);
            }
            assert(gave_up(before, owner.view(), all)) by {
                reveal(gave_up);
            }
            lemma_gave_more(o, before, owner.view(), all, all);
        }
        i += 1;
    }
    proof {
        reveal(none_left);
        reveal(listed);
    }
    Ok(())
}

fn free_cuts<D: ProgramDriver, W: Watch>(owner: &mut DeviceOwner<D, W>, cuts: &[CutArray]) -> (r:
    Result<(), CallStopped>)
    requires
        old(owner).wf(),
    ensures
        final(owner).wf(),
        r is Ok ==> gave_up(old(owner).view(), final(owner).view(), cuts_listed(cuts@)),
        r matches Err(why) ==> why.lost_it(),
        old(owner).view().calls.is_prefix_of(final(owner).view().calls),
{
    let ghost o = owner.view();
    let ghost all = cuts_listed(cuts@);
    let mut i: usize = 0;
    proof {
        lemma_gave_none(o, all);
    }
    while i < cuts.len()
        invariant
            i <= cuts@.len(),
            all == cuts_listed(cuts@),
            owner.wf(),
            gave_up(o, owner.view(), all),
            o == old(owner).view(),
            owner.view().calls == o.calls && o.calls.is_prefix_of(o.calls),
        decreases cuts@.len() - i,
    {
        let ghost before = owner.view();
        free(owner, &cuts[i].values)?;
        proof {
            let own = listed(cuts@[i as int].values@);
            assert(own.subset_of(all)) by {
                reveal(cuts_listed);
            }
            lemma_gave_more(o, before, owner.view(), all, own);
        }
        i += 1;
    }
    Ok(())
}

impl RangeContents {
    /// Lays something over a range, and gives back to the device what has no byte left by it.
    pub(super) fn lay<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        span: Span,
        it: Laid,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            span.len > 0 && span.at + span.len <= u64::MAX,
            may_lie(old(owner).view(), old(self).laid@, old(self).told().dev, span, it),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                let dev = old(self).told().dev;
                let a = over_span(old(owner).view(), dev, span, it);
                &&& final(self).wf(final(owner).view(), dev)
                &&& final(self).mem() == mem_of(old(self).told().laid.push(a))
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
                &&& named(final(self).laid@).subset_of(
                    named(old(self).laid@).union(entry_lists(it)),
                )
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        let ghost (o0, laid0, dev) = (owner.view(), self.laid@, self.told().dev);
        self.forget_cuts(owner, span)?;
        let ghost (o1, laid1, t) = (owner.view(), self.laid@, self.told());
        proof {
            assert(named(laid1).subset_of(named(laid0))) by {
                reveal(fewer_cuts);
            }
            lemma_may_lie_still(o0, o1, laid0, laid1, dev, span, it);
            reveal(RangeContents::wf);
        }
        let id = self.number()?;
        let gone = match self.map.lay(span.at, span.len, id) {
            Ok(gone) => gone,
            Err(_) => return Err(CallStopped::lost(words::LOST_ARRAY)),
        };
        let ghost a = over_span(o1, dev, span, it);
        let ghost of = Owned { id, at: span.at, len: span.len };
        let ghost t2 = t.with(view_laid(t.map, of), a, Some(id));
        let ghost full = laid1.insert(id.0, it);
        self.told = Ghost(t2);
        proof {
            assert(self.told() == t2);
            lemma_gave_none(o0, named(laid0));
            lemma_gave_more(o0, o0, o1, named(laid0), named(laid0));
            lemma_may_be_laid(o1, t, laid1, dev, span, it, of);
        }
        if !self.laid.add(id.0, it) {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        let mut i: usize = 0;
        assert(gone@.take(0) =~= Seq::<LaidId>::empty());
        while i < gone.len()
            invariant
                i <= gone@.len(),
                gone@.no_duplicates(),
                owner.wf(),
                self.told() == t2 && self.next == id.0 && self.map@ == t2.map,
                t2.map.allocations == old(self).map@.allocations,
                t2.dev == old(self).told().dev,
                tells(t2) && list_right(t2),
                entries_hold(owner.view(), t2, self.laid@),
                values_once(self.laid@),
                numbers_right(t, laid1),
                full == laid1.insert(id.0, it) && !laid1.contains_key(id.0),
                forall|x: LaidId| #[trigger] gone@.contains(x) ==> lives(t.map.of, x),
                forall|n: u64| #[trigger]
                    self.laid@.contains_key(n) <==> full.contains_key(n) && !gone@.take(
                        i as int,
                    ).contains(LaidId(n)),
                forall|n: u64| #[trigger] self.laid@.contains_key(n) ==> self.laid@[n] == full[n],
                gave_up(o0, owner.view(), named(laid0)),
                o0 == old(owner).view(),
                owner.view().calls == o0.calls && o0.calls.is_prefix_of(o0.calls),
                named(laid1).subset_of(named(laid0)),
            decreases gone@.len() - i,
        {
            let ghost (before, table, n) = (owner.view(), self.laid@, gone@[i as int].0);
            proof {
                assert(gone@.contains(gone@[i as int]));
                lemma_gone_is_there(t, laid1, gone@, i as int);
                assert(gone@.take(i + 1) =~= gone@.take(i as int).push(gone@[i as int]));
            }
            match lost(self.laid.remove(&gone[i].0))? {
                Laid::Array(array) => free(owner, &array.values)?,
                Laid::Host { cuts, .. } => free_cuts(owner, cuts.as_slice())?,
            }
            proof {
                assert(gave_up(before, owner.view(), entry_lists(table[n])));
                lemma_gave_entry(before, owner.view(), table, n);
                lemma_entry_goes(before, owner.view(), t2, table, n);
                assert(entry_lists(table[n]).subset_of(named(laid0))) by {
                    assert forall|x: DeviceValue| entry_lists(laid1[n]).contains(x) implies named(
                        laid1,
                    ).contains(x) by {
                        lemma_named_by_entry(laid1, n, x);
                    }
                }
                lemma_gave_more(o0, before, owner.view(), named(laid0), entry_lists(table[n]));
                assert forall|m: u64| #[trigger]
                    self.laid@.contains_key(m) <==> full.contains_key(m) && !gone@.take(
                        i + 1,
                    ).contains(LaidId(m)) by {
                    lemma_one_more_gone(gone@, i as int, LaidId(m));
                }
            }
            i += 1;
        }
        proof {
            assert(gone@.take(i as int) =~= gone@);
            lemma_numbers_laid(t, laid1, self.laid@, of, gone@);
            reveal(RangeContents::wf);
            reveal(memory_right);
            lemma_named_after(laid1, self.laid@, id.0, it);
        }
        Ok(())
    }

    /// Whether `id` is a copy of the host's.
    pub(super) fn is_copy(&self, id: LaidId) -> (r: bool)
        ensures
            r == (self.laid@.contains_key(id.0) && self.laid@[id.0] is Host),
    {
        matches!(self.laid.get(&id.0), Some(Laid::Host { .. }))
    }

    /// Gives up every array that was cut out of the host's bytes of `span`: they are about to
    /// change.
    pub(super) fn forget_cuts<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        span: Span,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            span.at + span.len <= u64::MAX,
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& fewer_cuts(old(self).laid@, final(self).laid@)
                &&& cuts_beside(final(self).map@, final(self).laid@, span)
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).same_but_table(old(self)),
    {
        let ghost (o0, m0, dev) = (owner.view(), *self, self.told().dev);
        let pieces = self.map.pieces(span.at, span.len);
        let mut i: usize = 0;
        proof {
            lemma_gave_none(o0, named(m0.laid@));
            lemma_same_cuts(m0.laid@);
        }
        while i < pieces.len()
            invariant
                i <= pieces@.len(),
                span.at + span.len <= u64::MAX,
                dev == m0.told().dev,
                owner.wf() && self.wf(owner.view(), dev),
                m0 == *old(self),
                self.same_but_table(&m0),
                fewer_cuts(m0.laid@, self.laid@),
                gave_up(o0, owner.view(), named(m0.laid@)),
                o0 == old(owner).view(),
                owner.view().calls == o0.calls && o0.calls.is_prefix_of(o0.calls),
                forall|k: int|
                    0 <= k < pieces@.len() ==> part_of(
                        m0.map@.of,
                        span.at as int,
                        span.at + span.len,
                        #[trigger] pieces@[k],
                    ),
                forall|x: int| #[trigger]
                    m0.map@.of.contains_key(x) && span.at <= x < span.at + span.len ==> in_parts(
                        pieces@,
                        x,
                    ),
                forall|k: int|
                    0 <= k < i ==> copy_beside(
                        self.laid@,
                        (#[trigger] pieces@[k]).over.id.0,
                        pieces@[k].at - pieces@[k].over.offset,
                        span,
                    ),
            decreases pieces@.len() - i,
        {
            let over = pieces[i].over;
            let ghost (before, table) = (owner.view(), self.laid@);
            let ghost at = pieces@[i as int].at as int;
            proof {
                assert(self.map@.of == m0.map@.of);
                lemma_piece_owner(
                    self.map@.of,
                    span.at as int,
                    span.at + span.len,
                    pieces@[i as int],
                );
                self.map.lemma_byte(at);
            }
            if self.is_copy(over.id) {
                self.forget_of(owner, over.id, pieces[i].at - over.offset, span, Ghost(at))?;
                proof {
                    lemma_fewer_twice(m0.laid@, table, self.laid@);
                    lemma_gave_more(o0, before, owner.view(), named(m0.laid@), named(table));
                    assert forall|k: int| 0 <= k < i implies copy_beside(
                        self.laid@,
                        (#[trigger] pieces@[k]).over.id.0,
                        pieces@[k].at - pieces@[k].over.offset,
                        span,
                    ) by {
                        lemma_beside_still(
                            table,
                            self.laid@,
                            pieces@[k].over.id.0,
                            pieces@[k].at - pieces@[k].over.offset,
                            span,
                        );
                    }
                }
            } else {
                proof {
                    reveal(copy_beside);
                }
            }
            i += 1;
        }
        proof {
            lemma_all_beside(self.map@, self.laid@, pieces@, span);
        }
        Ok(())
    }

    /// Gives up the cuts of one copy that share a byte with `span`. The copy's first byte lies at
    /// `begins`; `at` is a byte that is its own.
    fn forget_of<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        id: LaidId,
        begins: u64,
        span: Span,
        at: Ghost<int>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            span.at + span.len <= u64::MAX,
            old(self).map@.of.contains_key(at@),
            old(self).map@.of[at@].id == id && old(self).map@.of[at@].at == begins,
            begins + old(self).map@.of[at@].len <= u64::MAX,
            old(self).laid@.contains_key(id.0) && old(self).laid@[id.0] is Host,
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& fewer_cuts(old(self).laid@, final(self).laid@)
                &&& copy_beside(final(self).laid@, id.0, begins as int, span)
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).same_but_table(old(self)),
    {
        let ghost (o0, laid0, t, n) = (owner.view(), self.laid@, self.told(), id.0);
        let ghost place = self.lemma_at_number(owner.view(), t.dev, id);
        proof {
            self.lemma_parts(owner.view(), t.dev);
            reveal(RangeContents::wf);
            lemma_told_at(t, place, at@);
            lemma_gave_none(o0, named(laid0));
            lemma_same_cuts(laid0);
        }
        let mut copy = self.take_copy(id)?;
        let ghost less = self.laid@;
        let mut c: usize = 0;
        proof {
            assert(less.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts }) =~= laid0);
        }
        while c < copy.cuts.len()
            invariant
                c <= copy.cuts@.len(),
                self.laid@ == less && self.laid.had_copy(n) && self.same_but_table(old(self)),
                old(self).told() == t && n == id.0,
                owner.wf(),
                span.at + span.len <= u64::MAX,
                0 <= place < t.laid.len() && t.ids[place] == Some(id),
                t.laid[place].at.base == begins && begins + t.laid[place].at.len <= u64::MAX,
                memory_right(
                    owner.view(),
                    t,
                    less.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts }),
                ),
                fewer_cuts(
                    laid0,
                    less.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts }),
                ),
                gave_up(o0, owner.view(), named(laid0)),
                o0 == old(owner).view(),
                owner.view().calls == o0.calls && o0.calls.is_prefix_of(o0.calls),
                forall|k: int|
                    0 <= k < c ==> is_beside(#[trigger] copy.cuts@[k], begins as int, span),
            decreases copy.cuts@.len() - c,
        {
            let ghost table = less.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts });
            proof {
                lemma_cut_inside(owner.view(), t, table, id, place, c as int);
            }
            let len = lost(lies::bytes(&copy.cuts[c].wire))?;
            let of = Span { at: begins + copy.cuts[c].from, len };
            if of.meets(span) {
                let ghost (before, had) = (owner.view(), copy.cuts);
                let gone = copy.cuts.remove(c);
                free(owner, &gone.values)?;
                proof {
                    let next = less.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts });
                    assert(table.insert(n, Laid::Host { bytes: copy.bytes, cuts: copy.cuts })
                        =~= next);
                    lemma_cut_goes(
                        before,
                        owner.view(),
                        t,
                        table,
                        CutOut { id, bytes: copy.bytes, had, now: copy.cuts, at: c as int },
                    );
                    lemma_fewer_twice(laid0, table, next);
                    lemma_gave_more(o0, before, owner.view(), named(laid0), listed(gone.values@));
                }
            } else {
                c += 1;
            }
        }
        self.put_back(id, copy);
        proof {
            reveal(RangeContents::wf);
            reveal(copy_beside);
        }
        Ok(())
    }

    /// **Lays the chips' array in place of each long copy** whose array came to the chips: a call
    /// that took it has ended without an error, and every call before it. An upload since then has
    /// its own array to wait for.
    ///
    /// The driver is asked nothing, and the memory stays as it is: the chips have the copy's bytes.
    /// The owner is another in its values alone: it gave up those of the copy that went.
    pub(in crate::seam) fn let_go<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).mem() == old(self).mem()
                &&& final(owner).view() == (OwnerView {
                    values: final(owner).view().values,
                    ..old(owner).view()
                })
                &&& forall|x: DeviceValue| #[trigger]
                    final(self).names(x) ==> old(self).names(x)
                        && final(owner).view().values.contains_key(x)
                        && final(owner).view().values[x] == old(owner).view().values[x]
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).told().map.allocations == old(self).told().map.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        let ghost (o0, m0, dev) = (owner.view(), *self, self.told().dev);
        let mut all = Vec::new();
        core::mem::swap(&mut self.leaving, &mut all);
        let mut i: usize = 0;
        proof {
            lemma_gave_none(o0, named(m0.laid@));
            reveal(RangeContents::wf);
        }
        while i < all.len()
            invariant
                i <= all@.len(),
                owner.wf() && self.wf(owner.view(), dev),
                dev == m0.told().dev && self.told().dev == dev && self.mem() == m0.mem(),
                gave_up(o0, owner.view(), named(m0.laid@)),
                named(self.laid@).subset_of(named(m0.laid@)),
                o0 == old(owner).view(),
                owner.view().calls == o0.calls && o0.calls.is_prefix_of(o0.calls),
                m0 == *old(self),
                self.map@.allocations == m0.map@.allocations,
            decreases all@.len() - i,
        {
            let ghost (before, had) = (owner.view(), named(self.laid@));
            self.let_one_go(owner, all[i])?;
            proof {
                lemma_gave_more(o0, before, owner.view(), named(m0.laid@), had);
            }
            i += 1;
        }
        proof {
            assert forall|x: DeviceValue| #[trigger] self.names(x) implies m0.names(x)
                && owner.view().values.contains_key(x) && owner.view().values[x]
                == o0.values[x] by {
                self.lemma_named(owner.view(), dev, x);
                assert(named(self.laid@).contains(x)) by {
                    reveal(named);
                }
                assert(named(m0.laid@).contains(x));
                reveal(named);
                reveal(gave_up);
            }
            reveal(gave_up);
        }
        Ok(())
    }

    /// **The chips' arrays take the place of the host's bytes, which go with this. It may be asked
    /// only when each of the arrays has arrived**, by the driver's own word for the end of its own
    /// copy. What a step has shown is no such word.
    fn lay_in_place_of_the_host<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        span: Span,
        array: LaidArray,
    ) -> (r: Result<(), CallStopped>)
        requires
            all_arrived(*old(owner), array.values@),
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            span.len > 0 && span.at + span.len <= u64::MAX,
            may_lie(
                old(owner).view(),
                old(self).laid@,
                old(self).told().dev,
                span,
                Laid::Array(array),
            ),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                let dev = old(self).told().dev;
                let a = over_span(old(owner).view(), dev, span, Laid::Array(array));
                &&& final(self).wf(final(owner).view(), dev)
                &&& final(self).mem() == mem_of(old(self).told().laid.push(a))
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
                &&& named(final(self).laid@).subset_of(
                    named(old(self).laid@).union(entry_lists(Laid::Array(array))),
                )
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        self.lay(owner, span, Laid::Array(array))
    }

    /// One long copy: it goes, or it stays and is noted again, or an upload has changed it and
    /// nothing is to be done.
    ///
    /// Where the chips' arrays take the place of the host's bytes, each of them has arrived:
    /// [`lay_in_place_of_the_host`](Self::lay_in_place_of_the_host) asks for it.
    pub(super) fn let_one_go<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        leaving: Leaving,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).mem() == old(self).mem()
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
                &&& named(final(self).laid@).subset_of(named(old(self).laid@))
            },
            r matches Err(why) ==> why.lost_it(),
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        proof {
            lemma_gave_none(owner.view(), named(self.laid@));
        }
        let Some(at) = self.cut_of(&leaving) else {
            return Ok(());
        };
        if !self.all_came(owner, leaving.copy, at)? {
            self.leaving.push(leaving);
            proof {
                reveal(RangeContents::wf);
            }
            return Ok(());
        }
        let id = leaving.copy;
        let ghost (o, laid0, t) = (owner.view(), self.laid@, self.told());
        let ghost place = self.lemma_at_number(o, t.dev, id);
        proof {
            self.lemma_parts(o, t.dev);
            reveal(RangeContents::wf);
            reveal(RangeView::is_whole);
            assert(self.map@.of.contains_key(leaving.span.at as int));
            self.map.lemma_byte(leaving.span.at as int);
        }
        let mut copy = self.take_copy(leaving.copy)?;
        let ghost had = copy.cuts;
        let cut = copy.cuts.remove(at);
        let ghost out = CutOut { id, bytes: copy.bytes, had, now: copy.cuts, at: at as int };
        let ghost now = laid0.insert(id.0, Laid::Host { bytes: copy.bytes, cuts: copy.cuts });
        proof {
            assert(self.laid@.insert(id.0, Laid::Host { bytes: copy.bytes, cuts: copy.cuts })
                =~= now);
            lemma_gave_none(o, listed(had@[at as int].values@));
            lemma_cut_goes(o, o, t, laid0, out);
        }
        self.put_back(leaving.copy, copy);
        let array = LaidArray { wire: cut.wire, values: cut.values, by: None };
        proof {
            assert(self.wf(o, t.dev)) by {
                reveal(RangeContents::wf);
            }
            lemma_copy_may_lie(o, t, laid0, leaving.span, place, out, array);
        }
        self.lay_in_place_of_the_host(owner, leaving.span, array)?;
        proof {
            lemma_had_already(t.laid, t.laid[place]);
            assert(named(now).subset_of(named(laid0))) by {
                reveal(fewer_cuts);
            }
            lemma_gave_none(o, named(laid0));
            lemma_gave_more(o, o, owner.view(), named(laid0), named(now));
        }
        Ok(())
    }

    /// Whether the array of every chip among those of cut `at` of a copy is known to be there. One
    /// chip's says nothing of another's.
    fn all_came<D: ProgramDriver, W: Watch>(
        &self,
        owner: &DeviceOwner<D, W>,
        id: LaidId,
        at: usize,
    ) -> (r: Result<bool, CallStopped>)
        requires
            owner.wf(),
        ensures
            r matches Err(why) ==> why.lost_it(),
            r matches Ok(true) ==> {
                &&& self.laid@.contains_key(id.0) && self.laid@[id.0] is Host
                &&& at < self.laid@[id.0]->cuts@.len()
                &&& all_arrived(*owner, self.laid@[id.0]->cuts@[at as int].values@)
            },
    {
        let Some(Laid::Host { cuts, .. }) = self.laid.get(&id.0) else {
            return Ok(false);
        };
        if at >= cuts.len() {
            return Ok(false);
        }
        let values = &cuts[at].values;
        let mut k: usize = 0;
        while k < values.len()
            invariant
                owner.wf(),
                k <= values@.len(),
                forall|j: int| 0 <= j < k ==> owner.own_arrived((#[trigger] values@[j]).1),
            decreases values@.len() - k,
        {
            if !told_after(owner.came(values[k].1))? {
                return Ok(false);
            }
            k += 1;
        }
        proof {
            reveal(all_arrived);
        }
        Ok(true)
    }

    /// The place of the array that was sent of a copy, if the copy still has all of its range and
    /// that array.
    pub(super) fn cut_of(&self, leaving: &Leaving) -> (r: Option<usize>)
        ensures
            r matches Some(at) ==> {
                let id = leaving.copy;
                &&& self.map@.is_whole(leaving.span.at as int, leaving.span.len as int, id)
                &&& self.laid@.contains_key(id.0) && self.laid@[id.0] is Host
                &&& at < self.laid@[id.0]->cuts@.len()
                &&& self.laid@[id.0]->cuts@[at as int].values@.len() > 0
                &&& self.laid@[id.0]->cuts@[at as int].from == 0
                &&& size_of(kind_of(self.laid@[id.0]->cuts@[at as int].wire)) == leaving.span.len
            },
    {
        if !self.is_whole(leaving.span, leaving.copy) {
            return None;
        }
        let cuts = match self.laid.get(&leaving.copy.0) {
            Some(Laid::Host { cuts, .. }) => cuts,
            _ => return None,
        };
        let mut at: usize = 0;
        while at < cuts.len()
            invariant
                at <= cuts@.len(),
                self.map@.is_whole(leaving.span.at as int, leaving.span.len as int, leaving.copy),
                self.laid@.contains_key(leaving.copy.0) && self.laid@[leaving.copy.0] is Host,
                *cuts == self.laid@[leaving.copy.0]->cuts,
            decreases cuts@.len() - at,
        {
            // All of the copy, and not another cut whose value has the name of one that was given
            // up.
            let mut len = 0;
            if let Some(own) = lies::bytes(&cuts[at].wire) {
                len = own;
            }
            if !cuts[at].values.is_empty() && cuts[at].values[0].1 == leaving.sent && cuts[at].from
                == 0 && len == leaving.span.len && len > 0 {
                return Some(at);
            }
            at += 1;
        }
        None
    }
}

} // verus!
