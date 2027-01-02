//! **A read of its own scratch that a contract names**: `written_inside![at l: ..]` and
//! `changes_nothing![at l: ..]`. A launch may read there what no launch before it is stated to
//! write; the name says why no result hangs on what stood there, and the author reads that in the
//! kernel's source. Nothing is named for a contract: `both(..)` and a scratch buffer alone name no
//! read, and [`Builder::finish`] refuses a read that is not told and a name that is not needed
//! (`coral_plan_devices::declared::reads_told`, which a start asks too).
use crate::boxes::ViewOf;
use crate::buffer::Buf;
use crate::contract::{views_of, Builder, IntoViews};
use crate::ids::LaunchRef;
use crate::legal::range_of;
use crate::marks::why_all_at;
#[cfg(verus_keep_ghost)]
use crate::marks::all_fit;
use crate::num::WhyNot;
use crate::order::any_numbers;
#[cfg(verus_keep_ghost)]
use crate::order::as_declared;
use crate::pin::ViewPlace;
#[cfg(verus_keep_ghost)]
use crate::said::{all_fine, cores, shown_of, Said};
use crate::slots::{shown_view, IntoShown};
use coral_plan_devices::declared::check_reads_told;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::reads_told;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::plugin::kernels::{OwnRead, OwnReadWhy};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The named reads that a list denotes: the event, the view and the reason of each.
pub closed spec fn own_den(all: Seq<OwnRead>) -> Seq<(nat, View, OwnReadWhy)> {
    all.map_values(|o: OwnRead| (o.event as nat, o.view.den(), o.why))
}

/// No named read denotes none.
pub(crate) proof fn lemma_names_none()
    ensures
        own_den(Seq::empty()) == Seq::<(nat, View, OwnReadWhy)>::empty(),
{
    assert(own_den(Seq::empty()) =~= Seq::<(nat, View, OwnReadWhy)>::empty());
}

/// Each of the views `v`, read by the launch `l`, with the reason `why`.
pub closed spec fn named_at(l: LaunchRef, v: Seq<View>, why: OwnReadWhy) -> Seq<
    (nat, View, OwnReadWhy),
> {
    v.map_values(|v: View| (l.event as nat, v, why))
}

/// What a sign before `x` reads, as a view: all of a buffer, and nothing of one that has no byte.
pub fn all_of<X: IntoShown>(x: X) -> (r: Vec<ViewOf>)
    ensures
        exists|b: Buf, v: ViewOf| #[trigger] x.shows(b, v) && r@ == shown_of(b, v),
{
    let (b, v) = x.shown();
    shown_view(b, v)
}

impl Builder {
    /// The launch finds in the views only what it wrote there itself in this call. **Trusted, and
    /// for the author to read in the kernel.**
    pub fn written_inside_at<V: IntoViews>(&mut self, l: LaunchRef, v: V)
        ensures
            final(self).ok() ==> old(self).ok() && all_fine(v.in_order()) && all_fit(
                v.in_order(),
                ViewPlace::Read,
            ),
            final(self).said() == (Said {
                own_reads: old(self).said().own_reads + named_at(
                    l,
                    cores(v.in_order(), false),
                    OwnReadWhy::WrittenInside,
                ),
                ..old(self).said()
            }),
    {
        self.name_at_launch(l, v.views(), OwnReadWhy::WrittenInside)
    }

    /// The launch reads the views, and whatever stands there changes no result. **Trusted, and for
    /// the author to read in the kernel.**
    pub fn changes_nothing_at<V: IntoViews>(&mut self, l: LaunchRef, v: V)
        ensures
            final(self).ok() ==> old(self).ok() && all_fine(v.in_order()) && all_fit(
                v.in_order(),
                ViewPlace::Read,
            ),
            final(self).said() == (Said {
                own_reads: old(self).said().own_reads + named_at(
                    l,
                    cores(v.in_order(), false),
                    OwnReadWhy::ChangesNothing,
                ),
                ..old(self).said()
            }),
    {
        self.name_at_launch(l, v.views(), OwnReadWhy::ChangesNothing)
    }

    fn name_at_launch(&mut self, l: LaunchRef, v: Vec<ViewOf>, why: OwnReadWhy)
        ensures
            final(self).ok() ==> old(self).ok() && all_fine(v@) && all_fit(v@, ViewPlace::Read),
            final(self).said() == (Said {
                own_reads: old(self).said().own_reads + named_at(l, cores(v@, false), why),
                ..old(self).said()
            }),
    {
        self.keep(why_all_at(&v, ViewPlace::Read));
        let mut wrong: Option<WhyNot> = None;
        let views = views_of(&mut wrong, &v, false);
        self.keep(wrong);
        let ghost (all, said) = (views_den(views@), self.said());
        let ghost of = views@;
        for view in it: views
            invariant
                it.seq() == of,
                self.ok() ==> old(self).ok() && all_fine(v@) && all_fit(v@, ViewPlace::Read),
                said == old(self).said() && all == views_den(of),
                self.said() == (Said {
                    own_reads: said.own_reads + named_at(l, all.take(it.index@), why),
                    ..said
                }),
        {
            let ghost before = self.said().own_reads;
            self.own_reads.push(OwnRead { event: l.event as u64, view, why });
            proof {
                let i = it.index@;
                assert(all.take(i + 1) =~= all.take(i).push(all[i]));
                assert(self.said().own_reads =~= before.push((l.event as nat, view.den(), why)));
                assert(self.said().own_reads =~= said.own_reads + named_at(
                    l,
                    all.take(i + 1),
                    why,
                ));
            }
        }
        proof {
            assert(all.take(all.len() as int) =~= all);
        }
    }
}

/// **Each read of the contract `c` is told** (`reads_told`, which a start asks too), whatever
/// numbers its parameters are in their ranges.
pub closed spec fn all_told(c: ContractData, own: Seq<OwnRead>) -> bool {
    exists|ps: Seq<(i64, i64)>| #[trigger] reads_told(ps, c, own)
}

/// Each captured size is at least 1. A start takes no other, and over a size of 0 a buffer has no
/// byte and a launch writes none.
pub closed spec fn sizes_counted(sizes: Seq<usize>) -> bool {
    forall|i: int| 0 <= i < sizes.len() ==> #[trigger] sizes[i] > 0
}

/// Why `c` is refused, if it reads what nobody told, or names a read wrongly. A plan's proposal
/// asks with numbers of its own, of which nothing is asked here (`order::as_declared`), nor is it
/// at a size of 0 (`sizes_counted`).
pub(crate) fn refuses(
    c: &ContractData,
    own: &Vec<OwnRead>,
    params: &Vec<ParamIx>,
    sizes: &Vec<usize>,
) -> (r: Option<WhyNot>)
    ensures
        r is None && as_declared(params@) && sizes_counted(sizes@) ==> all_told(*c, own@),
{
    for i in 0..sizes.len()
        invariant
            forall|x: int| 0 <= x < i ==> #[trigger] sizes@[x] > 0,
    {
        if sizes[i] == 0 {
            return None;
        }
    }
    let Some(ranges) = any_numbers(params) else {
        return None;
    };
    let mut ranges = ranges;
    for i in 0..params.len() {
        let p = params[i].0;
        if let Some(range) = range_of(c, p) {
            if p < ranges.len() as u64 {
                ranges.set(p as usize, range);
            }
        }
    }
    match check_reads_told(&ranges, c, own) {
        Ok(()) => {
            assert(reads_told(ranges@, *c, own@));
            None
        },
        Err(old) => Some(old.cause),
    }
}

} // verus!
#[cfg(test)]
#[path = "own_reads_tests.rs"]
mod tests;
