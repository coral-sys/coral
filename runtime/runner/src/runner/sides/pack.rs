//! A plan's launches packed once by the sides, which own the device handles from verified startup
//! on: [`PackedLaunches::open`] on the handle of one device. Nothing is submitted, and no other
//! handle is used.
use super::*;
use crate::runner::packed::PackedLaunches;
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{Fault, InvocationFrame};

verus! {

impl<B: Backend> Sides<B> {
    /// Packs the launches of `events` with device `d`'s handle, for buffers at the places `bases`:
    /// the table that [`PackedLaunches::open`] promises of that handle, whose packed ops device `d`
    /// alone may launch or capture. Nothing is submitted, no log moves, and every other handle is
    /// the same, also on `Err`: the event whose launches the device takes neither without the
    /// parameters nor in the whole record `whole`, and the device's fault.
    pub fn pack_once<'p>(
        &mut self,
        d: usize,
        events: &[&'p [LaunchData]],
        bases: Vec<(u64, u64, u64)>,
        whole: &InvocationFrame,
    ) -> (r: Result<PackedLaunches<'p, B>, (usize, Fault)>)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            kept(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                true,
            ),
            final(self).live() == old(self).live(),
            r matches Ok(t) ==> {
                let v = old(self).devices()[d as int].view();
                &&& t.len() == events@.len() && t.spec_bases() == bases@ && t.device() == v.device
                    && t.spec_packing_handle() == (v.sid, v.device, v.number)
                &&& forall|i: int|
                    0 <= i < events@.len() ==> #[trigger] t.launches(i) == events@[i]@
            },
            r matches Err(e) ==> e.0 < events@.len(),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let mut dev = self.devs.remove(d);
        let r = PackedLaunches::open(&mut dev, events, bases, whole);
        self.devs.insert(d, dev);
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_kept_step(old_self, d as int, true);
        }
        r
    }
}

} // verus!
