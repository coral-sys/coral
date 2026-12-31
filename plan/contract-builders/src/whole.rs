//! **Views that show a buffer whole**: [`flat`] for a weight that each row is multiplied with, and
//! [`space`], a launch's workspace.
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::{both, null, SlotGiven};
#[cfg(verus_keep_ghost)]
use crate::contract::SlotArg;
use crate::num::*;
#[cfg(verus_keep_ghost)]
use crate::said::shown_of;
use crate::num::{add, mul};
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The elements of `x`, all rows together.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
pub open spec fn elements(x: Buf) -> int {
    x.rows.most_spec() * x.len.unwrap_or(1)
}

/// The view `v` shows element `e` of `x`, counted from its first, at the point `[t, 0, e]`, over
/// `n` rows that each see all of them, and nothing else.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn shows_flat<N: IntoNum>(v: View, x: Buf, n: N) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(x.ix.0 as nat) && v.cells[0].dtype.width == x.format.bits / 8
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.val(m, args, pt) == eval_linear(args, pt, v.bounds[0])
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.bounds[1]) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(elements(x))
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset) == Some(
            (x.format.bits / 8) * pt[2],
        )
}

/// Element `e` of `x` at the points `[t, 0, e]`, over `n` rows: each of them sees all of `x`. As an
/// input each row has one member.
pub fn flat<N: IntoNum>(x: Buf, n: N) -> (r: ViewOf)
    ensures
        r.ok() ==> n.fine() && shows_flat(r.view(false), x, n),
{
    proof {
        reveal(always::<usize>);
        reveal(shows_flat::<usize>);
    }
    let mut q = bounds();
    let _ = q.below(n);
    let ghost b0 = q.bounds();
    let _ = q.below(1i32);
    let ghost b1 = q.bounds();
    let (rows, len) = (x.rows.most(), x.len.unwrap_or(1));
    let all = mul(rows, len);
    let ghost many = all;
    let e = q.below(all);
    let ghost b2 = q.bounds();
    let width = size(x.format);
    let ghost wide = width;
    let at = mul(width, e);
    let ghost place = at;
    let c = x.byte(at);
    let ghost cell = c.cell();
    let r = q.view(c).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            let w = (x.format.bits / 8) as int;
            assert(v.bounds == b2 && v.cells[0] == cell);
            assert(b0.len() == 1 && b1.len() == 2 && b2.len() == 3);
            assert(b2[0] == b0[0] && b2[1] == b1[1]);
            assert(v.guards =~= Seq::<Affine>::empty());
            assert(e.place == 2);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                n.val(m, args, pt) == eval_linear(args, pt, v.bounds[0]) by {}
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[1]) == Some(1int) by {
                let m: Mem = arbitrary();
                assert(1i32.val(m, args, pt) == eval_linear(args, pt, v.bounds[1]));
            }
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[2]) == Some(elements(x)) by {
                let m: Mem = arbitrary();
                assert(many.says(m, args, pt) == product(
                    rows.val(m, args, pt),
                    len.val(m, args, pt),
                ));
                assert(many.val(m, args, pt) == eval_linear(args, pt, v.bounds[2]));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 implies #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
                == Some(w * pt[2]) by {
                assert(wide.val(m, args, pt) == Some(w));
                assert(e.val(m, args, pt) == Some(pt[2]));
                assert(place.says(m, args, pt) == product(
                    wide.val(m, args, pt),
                    e.val(m, args, pt),
                ));
                assert(place.val(m, args, pt) == eval_affine(m, args, pt, v.cells[0].offset));
            }
        }
    }
    r
}

/// The pointer to a workspace, which the launch writes and reads whole; null for one of no
/// elements.
pub fn space(x: Buf) -> (r: SlotGiven)
    ensures
        x.rows.most_spec() == 0 ==> r.is_alone(SlotArg::Null),
        x.rows.most_spec() != 0 ==> exists|v: ViewOf| #[trigger]
            r.points(x, shown_of(x, v), shown_of(x, v)),
{
    if x.rows.most() == 0 {
        null()
    } else {
        both(x)
    }
}

} // verus!
