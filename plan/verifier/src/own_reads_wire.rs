//! **The reads that a declaration names for itself**, from the plain data of a contract's text
//! ([`own_read_of`]): the event, the view and the reason of each.
#[cfg(verus_keep_ghost)]
use crate::from_wire::same_view;
use crate::from_wire::view_of;
use coral_plan_ir::plugin::kernels::{OwnRead, OwnReadWhy};
use coral_plan_schema::declared::{OwnReadWhyWire, OwnReadWire};
use vstd::prelude::*;

verus! {

/// The same named read: its event, its view and its reason.
#[verifier::opaque]
pub open spec fn same_own_read(w: OwnReadWire, m: OwnRead) -> bool {
    &&& w.event == m.event && same_view(w.view, m.view)
    &&& w.why is WrittenInside <==> m.why is WrittenInside
}

/// A named read.
pub fn own_read_of(w: OwnReadWire) -> (m: OwnRead)
    ensures
        same_own_read(w, m),
{
    reveal(same_own_read);
    let why = match w.why {
        OwnReadWhyWire::WrittenInside => OwnReadWhy::WrittenInside,
        OwnReadWhyWire::ChangesNothing => OwnReadWhy::ChangesNothing,
    };
    OwnRead { event: w.event, view: view_of(w.view), why }
}

} // verus!
