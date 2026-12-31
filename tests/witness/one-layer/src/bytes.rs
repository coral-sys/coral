//! **A memory in which each element of some views has the bytes that somebody wrote down**
//! (`holds_wanted`), and nothing else changed.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::frame_proof::{
    lemma_affine_agree, lemma_cells_at_agree, lemma_guards_agree,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Each element of `v` is one cell, which is also what a write to it stores, and no part of a byte.
pub open spec fn plain(v: View) -> bool {
    &&& v.cells.len() == 1 && v.write_units == v.cells
    &&& v.lane.constant == 0 && v.lane.terms.len() == 0 && v.lane.stride_terms.len() == 0
}

/// The bytes that somebody wants at each point of each view.
pub type Wants = spec_fn(int, Point) -> Seq<u8>;

/// `x` is a byte of the element of view `o` at `pt`.
pub open spec fn byte_of(m: Mem, args: Args, vs: Seq<View>, at: (int, Point), x: Addr) -> bool {
    &&& 0 <= at.0 < vs.len() && point_ok(m, args, vs[at.0], at.1)
    &&& cell_bytes(m, args, at.1, vs[at.0].cells[0]).contains(x)
}

/// Every byte of every element.
pub open spec fn all_bytes(m: Mem, args: Args, vs: Seq<View>) -> ISet<Addr> {
    ISet::new(|x: Addr| exists|at: (int, Point)| #[trigger] byte_of(m, args, vs, at, x))
}

/// **`m1` is `m` with the wanted bytes**: each view finds the same elements at the same places
/// afterwards, each of them holds what was wanted, and nothing else changed.
#[verifier::opaque]
pub open spec fn holds_wanted(m: Mem, m1: Mem, args: Args, vs: Seq<View>, want: Wants) -> bool {
    &&& same_outside(m, m1, all_bytes(m, args, vs))
    &&& forall|o: int, pt: Point|
        0 <= o < vs.len() && #[trigger] point_ok(m1, args, vs[o], pt) ==> point_ok(
            m,
            args,
            vs[o],
            pt,
        ) && cell_value(m1, args, pt, vs[o].cells[0]) == Some(want(o, pt))
}

/// The views are plain, no two of their elements share a byte, and none of them holds a word by
/// which one of them finds its elements.
#[verifier::opaque]
pub open spec fn apart(m: Mem, args: Args, vs: Seq<View>) -> bool {
    &&& forall|o: int| 0 <= o < vs.len() ==> #[trigger] plain(vs[o])
    &&& forall|o: int|
        0 <= o < vs.len() ==> view_injective(m, args, #[trigger] vs[o]) && view_defined(
            m,
            args,
            vs[o],
        )
    &&& forall|a: int, b: int|
        0 <= a < vs.len() && 0 <= b < vs.len() && a != b ==> views_separate(
            m,
            args,
            #[trigger] vs[a],
            #[trigger] vs[b],
        )
    &&& forall|o: int|
        0 <= o < vs.len() ==> all_bytes(m, args, vs).disjoint(
            view_index_words(args, #[trigger] vs[o]),
        )
}

/// The wanted bytes are as many as each element has.
pub open spec fn fits(vs: Seq<View>, want: Wants) -> bool {
    forall|o: int, pt: Point|
        0 <= o < vs.len() ==> (#[trigger] want(o, pt)).len() == vs[o].cells[0].dtype.width
}

/// The lane of a plain view is 0.
pub proof fn lemma_plain_lane(args: Args, pt: Point, v: View)
    requires
        plain(v),
    ensures
        eval_linear(args, pt, v.lane) == Some(0int),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// A byte has one owner.
proof fn lemma_one_owner(
    m: Mem,
    args: Args,
    vs: Seq<View>,
    a: (int, Point),
    b: (int, Point),
    x: Addr,
)
    requires
        apart(m, args, vs),
        byte_of(m, args, vs, a, x) && byte_of(m, args, vs, b, x),
    ensures
        a == b,
{
    reveal(apart);
    let (v, u) = (vs[a.0], vs[b.0]);
    assert(plain(v) && plain(u));
    lemma_plain_lane(args, a.1, v);
    lemma_plain_lane(args, b.1, u);
    assert(cell_bytes(m, args, a.1, v.write_units[0]).contains(x));
    assert(cell_bytes(m, args, b.1, u.write_units[0]).contains(x));
    if a.0 != b.0 {
        assert(views_separate(m, args, v, u));
        assert(units_separate(m, args, v, a.1, 0, u, b.1, 0));
    } else if a.1 != b.1 {
        assert(view_injective(m, args, v));
        assert(units_separate(m, args, v, a.1, 0, v, b.1, 0));
    }
}

/// Each view finds the same elements at the same places afterwards.
pub proof fn lemma_places_stay(m: Mem, m1: Mem, args: Args, vs: Seq<View>, o: int, pt: Point)
    requires
        apart(m, args, vs) && 0 <= o < vs.len(),
        same_outside(m, m1, all_bytes(m, args, vs)),
    ensures
        point_ok(m, args, vs[o], pt) == point_ok(m1, args, vs[o], pt),
        point_ok(m, args, vs[o], pt) ==> cell_addr(m, args, pt, vs[o].cells[0]) == cell_addr(
            m1,
            args,
            pt,
            vs[o].cells[0],
        ),
{
    let (v, all) = (vs[o], all_bytes(m, args, vs));
    if in_box(args, pt, v.rank, v.bounds) {
        assert(plain(v) && all.disjoint(view_index_words(args, v))) by {
            reveal(apart);
        }
        assert forall|x: Addr| #[trigger]
            guards_reads(args, pt, v.guards).contains(x) implies all.complement().contains(x) by {
            assert(view_index_words(args, v).contains(x));
        }
        assert forall|x: Addr| #[trigger]
            cells_reads(args, pt, v.cells).contains(x) implies all.complement().contains(x) by {
            assert(view_index_words(args, v).contains(x));
        }
        assert(agree_on(m, m1, guards_reads(args, pt, v.guards)));
        assert(agree_on(m, m1, cells_reads(args, pt, v.cells)));
        lemma_guards_agree(m, m1, args, pt, v.guards);
        lemma_cells_at_agree(m, m1, args, pt, v.cells);
    }
}

/// **There is such a memory.**
pub proof fn lemma_bytes_written(m: Mem, args: Args, vs: Seq<View>, want: Wants) -> (m1: Mem)
    requires
        apart(m, args, vs) && fits(vs, want),
    ensures
        holds_wanted(m, m1, args, vs, want),
{
    let all = all_bytes(m, args, vs);
    let owner = |x: Addr| choose|at: (int, Point)| #[trigger] byte_of(m, args, vs, at, x);
    let first = |at: (int, Point)| cell_addr(m, args, at.1, vs[at.0].cells[0])->0.offset;
    let m1 = Mem {
        bytes: IMap::new(
            |x: Addr| m.bytes.contains_key(x) || all.contains(x),
            |x: Addr|
                if all.contains(x) {
                    want(owner(x).0, owner(x).1)[x.offset - first(owner(x))]
                } else {
                    m.bytes[x]
                },
        ),
    };
    assert forall|o: int, pt: Point|
        0 <= o < vs.len() && #[trigger] point_ok(m1, args, vs[o], pt) implies point_ok(
        m,
        args,
        vs[o],
        pt,
    ) && cell_value(m1, args, pt, vs[o].cells[0]) == Some(want(o, pt)) by {
        lemma_places_stay(m, m1, args, vs, o, pt);
        let (v, b) = (vs[o], want(o, pt));
        let (c, w) = (v.cells[0], v.cells[0].dtype.width);
        assert(cell_addr(m, args, pt, c) is Some) by {
            reveal(apart);
            assert(view_defined(m, args, v) && plain(v));
        }
        let a = cell_addr(m, args, pt, c)->0;
        assert forall|k: int| #![trigger addr_plus(a, k)] 0 <= k < w implies m1.bytes.contains_key(
            addr_plus(a, k),
        ) && m1.bytes[addr_plus(a, k)] == b[k] by {
            let x = addr_plus(a, k);
            assert(byte_of(m, args, vs, (o, pt), x));
            assert(all.contains(x));
            assert(byte_of(m, args, vs, owner(x), x));
            lemma_one_owner(m, args, vs, owner(x), (o, pt), x);
        }
        assert(b.len() == w);
        assert(Seq::new(w, |k: int| m1.bytes[addr_plus(a, k)]) =~= b);
    }
    reveal(holds_wanted);
    m1
}

} // verus!
