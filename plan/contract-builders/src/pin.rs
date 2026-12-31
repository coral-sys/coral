//! What a view says of the item that it belongs to: the coordinate that memory fixes from it, a
//! member that may not be there, and the cells that a launch loads and masks.
use crate::boxes::*;
use crate::contract::{num_of, Builder};
use crate::num::*;
#[cfg(verus_keep_ghost)]
use crate::said::{Said, constant, is_there, stands_for};
use coral_plan_analysis::copies::{copy_affines, copy_linears};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The place of the coordinate that is pinned, behind the item, the member and the element.
pub const PINNED: u64 = 3;

impl ViewOf {
    /// The points where `c` holds, alone; and `c` fixes `r`, the fourth coordinate, for each item.
    pub fn pin(mut self, r: Coord, c: Cond) -> (v: ViewOf)
        ensures
            v.ok() ==> self.ok() && c.ok() && r.place == PINNED && self.view(false).bounds.len() > 3
                && v.pins() == pinned(Pin { guards: c.terms(), count: self.view(false).bounds[3] })
                && v.lives() == self.lives() && v.guards() == self.guards() + c.terms() && v.ties()
                == self.ties() && forall|w: bool| #[trigger]
                v.view(w) == (View { guards: v.guards() + v.ties(), ..self.view(w) }),
    {
        let ghost before = self;
        if self.guards.len() != self.live.len() {
            self.refused = first(
                self.refused,
                Some("`pin` stands behind `live` and in front of the others"),
            );
        }
        if self.pin.is_some() {
            self.refused = first(self.refused, Some("a view pins one coordinate"));
        }
        self.refused = first(self.refused, c.refused);
        if c.guards.len() > 0 {
            self.refused = first(self.refused, Some("the condition of a pin has no `==>`"));
        }
        let mut counts = copy_linears(&self.bounds);
        proof {
            assert(linears_den(counts@).len() == counts@.len() && linears_den(before.bounds@).len()
                == before.bounds@.len());
        }
        if r.place == PINNED && counts.len() > 3 {
            let ghost all = counts@;
            let count = counts.remove(3);
            proof {
                assert(linears_den(all)[3] == count.den());
                assert(self.bounds@ == before.bounds@);
            }
            self.pin = Some(PinData { guards: copy_affines(&c.terms), count });
        } else {
            self.refused = first(
                self.refused,
                Some("the pinned coordinate is the fourth of its box"),
            );
        }
        let mut more = c.terms;
        self.guards.append(&mut more);
        proof {
            assert(self.guards() =~= before.guards() + c.terms());
        }
        self
    }

    /// The points where the word `x` is 1 or more, alone: a member that may not be there. As a
    /// port, an item has `x` members.
    pub fn when<X: IntoNum>(self, x: X) -> (v: ViewOf)
        ensures
            v.ok() ==> self.ok() && stands_for(x, v.count()) && v.lives() == self.lives()
                && v.pins() == self.pins() && exists|c: Cond| #[trigger]
                is_there(c, x) && forall|w: bool| #[trigger]
                    v.view(w) == (View {
                        guards: self.guards() + c.terms() + self.ties(),
                        ..self.view(w)
                    }),
    {
        proof {
            reveal(is_there::<usize>);
            reveal(stands_for::<usize>);
        }
        let n = num_of(x);
        let (one, two) = (n.again(), n.again());
        let ghost (g, h) = (one, two);
        let c = le(1i32, one);
        let ghost there = c;
        let v = self.only(c);
        let ghost shown = v;
        let r = v.members(two);
        proof {
            if r.ok() {
                assert(stands_for(x, n.sum()));
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    there.holds(m, args, pt) == (x.val(m, args, pt) matches Some(k) && 1 <= k) by {
                    assert(n.says(m, args, pt) == eval_affine(m, args, pt, n.sum()));
                    assert(1i32.val(m, args, pt) == Some(1int));
                    assert(g.val(m, args, pt) == n.says(m, args, pt));
                }
                assert(is_there(there, x));
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    eval_affine(m, args, pt, r.count()) == x.val(m, args, pt) by {
                    assert(h.val(m, args, pt) == eval_affine(m, args, pt, n.sum()));
                }
                assert forall|w: bool| #[trigger]
                    r.view(w) == (View {
                        guards: self.guards() + there.terms() + self.ties(),
                        ..self.view(w)
                    }) by {
                    assert(r.view(w) == shown.view(w));
                }
            }
        }
        proof {
            if r.ok() {
                assert(x.fine());
                assert(stands_for(x, r.count()));
                assert(r.lives() == self.lives() && r.pins() == self.pins());
                let c = there;
                assert(is_there(c, x) && forall|w: bool| #[trigger]
                    r.view(w) == (View {
                        guards: self.guards() + c.terms() + self.ties(),
                        ..self.view(w)
                    }));
            }
        }
        r
    }

    /// As a port, item `i` has `n` members; `n` may name the item and the pinned coordinate.
    pub fn members<N: IntoNum>(mut self, n: N) -> (v: ViewOf)
        ensures
            v.ok() ==> self.ok(),
            v.lives() == self.lives() && v.pins() == self.pins(),
            v.guards() == self.guards() && v.ties() == self.ties(),
            v.ok() ==> stands_for(n, v.count()) && v.port_key() == self.port_key(),
            forall|w: bool| #[trigger] v.view(w) == self.view(w),
    {
        if self.members.is_some() {
            self.refused = first(self.refused, Some("how many members a port has is said twice"));
        }
        let n = num_of(n);
        self.refused = first(self.refused, n.why());
        self.members = Some(n);
        self
    }
}

/// Where a view stands in a contract.
#[derive(Clone, Copy)]
pub enum ViewPlace {
    /// A launch reads it.
    Read,
    /// A launch writes it.
    Written,
    /// An input is shown by it.
    Port,
    /// An output is stored by it.
    Output,
}

impl ViewOf {
    /// Each mark of the view says something at the place `at`. `pin` is of an input or an output,
    /// `key` of an input, `live` of what is written, and how many members there are of an input;
    /// that it is one is so everywhere.
    pub closed spec fn fits(self, at: ViewPlace) -> bool {
        &&& self.pin is Some ==> at is Port || at is Output
        &&& self.key is Some ==> at is Port
        &&& self.lives().len() > 0 ==> at is Written || at is Output
        &&& self.members is Some && !(at is Port) ==> self.members->0.sum() == constant(1)
    }

    /// Why it was refused, or a mark of it that says nothing at the place `at`: a text that says
    /// one is refused, and the mark is not dropped in silence.
    pub(crate) fn why_at(&self, at: ViewPlace) -> (r: Option<WhyNot>)
        ensures
            r is None ==> self.ok() && self.fits(at),
    {
        let shown = matches!(at, ViewPlace::Port | ViewPlace::Output);
        let stored = matches!(at, ViewPlace::Written | ViewPlace::Output);
        if self.refused.is_some() {
            self.refused
        } else if self.pin.is_some() && !shown {
            Some("`pin` belongs to an input or an output")
        } else if self.key.is_some() && !matches!(at, ViewPlace::Port) {
            Some("`key` belongs to an input")
        } else if self.live.len() > 0 && !stored {
            Some("`live` belongs to what is written")
        } else if matches!(at, ViewPlace::Port) || self.has_one_member() {
            None
        } else {
            Some("`members` and `when` belong to an input")
        }
    }

    /// Nothing says of it that it has another number of members than one.
    fn has_one_member(&self) -> (r: bool)
        ensures
            r && self.members is Some ==> self.members->0.sum() == constant(1),
    {
        match &self.members {
            None => true,
            Some(n) => n.is_one(),
        }
    }
}

impl Builder {
    /// The launches load the cells of `v` and use none of them.
    pub fn masked(&mut self, v: ViewOf)
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && v.fits(ViewPlace::Read),
            final(self).said() == (Said {
                masked: old(self).said().masked.push(v.view(false)),
                ..old(self).said()
            }),
    {
        self.keep(v.why_at(ViewPlace::Read));
        if self.masked_none {
            self.refuse("`masked![none]` stands beside cells that a launch masks");
        }
        let v = v.data(false);
        self.masked.push(v);
        assert(self.said().masked =~= old(self).said().masked.push(v.den()));
    }

    /// No launch loads a cell that it does not use, also where its build could.
    pub fn masked_none(&mut self)
        ensures
            final(self).ok() ==> old(self).ok(),
            final(self).said() == (Said { none_masked: true, ..old(self).said() }),
    {
        if self.masked.len() > 0 {
            self.refuse("`masked![none]` stands beside cells that a launch masks");
        }
        self.masked_none = true;
    }
}

} // verus!
#[cfg(test)]
#[path = "pin_tests.rs"]
mod tests;
