//! What a port of a store of pages says beside its cells: the format that lies there, and the name
//! of what it reads. And a value that is stored once for a block of rows.
use crate::boxes::ViewOf;
use crate::buffer::{NumFormat, Usage};
#[cfg(verus_keep_ghost)]
use crate::contract::OpSaid;
use crate::contract::{Builder, OpDoes, ValueRef};
use crate::num::{first, IntoNum, Num, WhyNot};
#[cfg(verus_keep_ghost)]
use crate::said::{is_op, is_said, stands_at, with_copy};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// The name of what a port reads, where its shape does not say it: member `j` is entry `index` of
/// `group`. In a pinned port the group is the pinned coordinate, and none is said here.
#[derive(Clone)]
pub struct PortKey {
    /// The group.
    pub group: Option<Num>,
    /// The index in it.
    pub index: Num,
}

/// `n` is what the text says as `x`, at every point.
// verus-lint: allow(no-new-open-spec): the meaning of a key, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn same_number<X: IntoNum>(n: Num, x: X) -> bool {
    n.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.says(m, args, pt) == x.val(m, args, pt)
}

/// `key(position, x)`: position `x` of the request that the port pins.
pub fn position<X: IntoNum>(x: X) -> (r: PortKey)
    ensures
        r.group is None && same_number(r.index, x),
{
    proof {
        reveal(same_number::<usize>);
    }
    PortKey { group: None, index: x.num() }
}

/// `key(place, r, x)`: position `x` of request `r`.
pub fn place<R: IntoNum, X: IntoNum>(request: R, x: X) -> (r: PortKey)
    ensures
        r.group matches Some(g) && same_number(g, request) && same_number(r.index, x),
{
    proof {
        reveal(same_number::<usize>);
    }
    PortKey { group: Some(request.num()), index: x.num() }
}

/// `key(kept, x)`: entry `x` of a table that an earlier step kept.
pub fn kept<X: IntoNum>(x: X) -> (r: PortKey)
    ensures
        r.group matches Some(g) && same_number(g, -4i32) && same_number(r.index, x),
{
    proof {
        reveal(same_number::<usize>);
    }
    PortKey { group: Some((-4i32).num()), index: x.num() }
}

/// `key(auxiliary, x)`: the auxiliary input of the request that unit `x` keeps.
pub fn auxiliary<X: IntoNum>(x: X) -> (r: PortKey)
    ensures
        r.group matches Some(g) && same_number(g, -5i32) && same_number(r.index, x),
{
    proof {
        reveal(same_number::<usize>);
    }
    PortKey { group: Some((-5i32).num()), index: x.num() }
}

impl PortKey {
    /// Neither of its numbers was refused.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open spec fn fine(self) -> bool {
        self.index.ok() && (self.group matches Some(g) ==> g.ok())
    }
}

/// The view `v` of one cell an element, whose bytes are read as `f` says.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn held_as(v: View, f: NumFormat, written: bool) -> View {
    let cells = seq![Cell { dtype: DType { width: (f.bits / 8) as nat }, ..v.cells[0] }];
    View {
        cells,
        write_units: if written {
            cells
        } else {
            Seq::empty()
        },
        codec: CodecId(f.codec as nat),
        ..v
    }
}

impl ViewOf {
    /// What the port that is shown so is called by.
    pub fn key(mut self, k: PortKey) -> (r: ViewOf)
        ensures
            r.ok() ==> self.ok() && self.port_key() is None && r.port_key() == Some(k) && k.fine(),
            r.lives() == self.lives() && r.pins() == self.pins() && r.count() == self.count(),
            forall|w: bool| #[trigger] r.view(w) == self.view(w),
    {
        if self.key.is_some() {
            self.refused = first(self.refused, Some("a port has one key"));
        }
        // A number of the key that was refused is told by the reason that it had.

        if let Some(g) = &k.group {
            self.refused = first(self.refused, g.why());
        }
        self.refused = first(self.refused, k.index.why());
        self.key = Some(k);
        self
    }

    /// The elements are of format `f`: a pool holds more than one, and any other buffer has its
    /// own.
    pub fn holds(mut self, f: NumFormat) -> (r: ViewOf)
        ensures
            r.ok() ==> self.ok() && self.view(false).cells.len() == 1 && forall|w: bool| #[trigger]
                r.view(w) == held_as(self.view(w), f, w),
            r.lives() == self.lives() && r.pins() == self.pins() && r.count() == self.count(),
            r.port_key() == self.port_key(),
    {
        proof {
            reveal(held_as);
        }
        let ghost before = self;
        if !matches!(self.of.usage, Usage::Pool) {
            self.refused = first(
                self.refused,
                Some("`holds` stands at a view of a pool: any other buffer has its own format"),
            );
        }
        if self.cells.len() != 1 {
            self.refused = first(
                self.refused,
                Some("`holds` stands at a view of one cell an element"),
            );
            return self;
        }
        if f.bits % 8 != 0 {
            self.refused = first(self.refused, Some("`holds` names a format of whole bytes"));
        }
        self.cells[0].width = f.bits / 8;
        self.codec = f.codec;
        proof {
            assert forall|w: bool| #[trigger] self.view(w) == held_as(before.view(w), f, w) by {
                let one = before.view(w).cells[0];
                assert(cells_den(before.cells@)[0] == before.cells@[0].den());
                assert(self.view(w).cells =~= seq![
                    Cell { dtype: DType { width: (f.bits / 8) as nat }, ..one },
                ]);
            }
        }
        self
    }
}

impl Builder {
    /// The next output keeps the value `of` once for each block of `every` rows, at its last:
    /// `store[every]("name", words, of)`.
    pub fn store_every(
        &mut self,
        v: ViewOf,
        every: usize,
        name: &'static str,
        words: Vec<Option<Num>>,
        of: ValueRef,
    )
        ensures
            final(self).ok() ==> old(self).ok() && every > 0 && v.ok() && is_said(
                old(self).said().carries,
                of,
            ),
            final(self).ok() ==> exists|at: nat, o: OpSaid|
                is_op(o, OpDoes::Store(every as u64), name, words@) && stands_at(
                    old(self).said().ops,
                    at,
                    o,
                ) && final(self).said() == #[trigger] with_copy(old(self).said(), v, at, o, of),
    {
        if every == 0 {
            self.refuse("a block has a row");
        }
        self.copy(OpDoes::Store(every as u64), v, name, words, of);
    }
}

} // verus!
#[cfg(test)]
#[path = "key_tests.rs"]
mod tests;
