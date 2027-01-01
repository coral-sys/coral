//! **What of one view has the right format** (`check_cells`, `check_offsets`, `check_view_words`):
//! the arrays that have a byte of a cell or of a word, each held to the format that the plan names.
//! `formats` asks it of every view of a launch.
use crate::apart::*;
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::data::*;
#[cfg(verus_keep_ghost)]
use crate::formats::*;
use crate::groups::*;
use crate::places::*;
use crate::reads::Viewed;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::fits::port_bytes;
use coral_graph_ir::data::RegisteredSpec;
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::paged::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::tiles::shift_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::ElementWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::received;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One piece of memory and the
// arrays
/// Arguments that the plan `at.1` admits, whose frame is `at.2`.
pub(crate) open spec fn admitted(at: (Deployment, nat, FrameData), args: Args) -> bool {
    args_ok(at.0, at.1, args) && at.0.plans[at.1 as int].frame == at.2.den()
}

/// Arrays, each with its place and the format of its elements.
pub(crate) struct Arrays {
    /// Their places.
    pub(crate) places: Vec<ArrayPlace>,
    /// Their formats, in the same order.
    pub(crate) elements: Vec<ElementWire>,
    /// Under each allocation those that lie in it.
    pub(crate) near: Groups,
}

impl Arrays {
    /// One format for each place, and each place lies in its buffer.
    pub(crate) open spec fn right(&self, f: FrameData) -> bool {
        &&& self.places@.len() == self.elements@.len()
        &&& forall|i: int| 0 <= i < self.places@.len() ==> inside(f, #[trigger] self.places@[i])
        &&& forall|a: u64, i: int| #[trigger]
            self.near.has(a as int, i) <==> 0 <= i < self.places@.len() && alloc_of(
                f,
                self.places@[i],
            ) == a
    }

    /// The arrays at `places` with the formats `elements`. `None`: a buffer of an allocation that
    /// is none.
    pub(crate) fn new(f: &FrameData, places: Vec<ArrayPlace>, elements: Vec<ElementWire>) -> (r:
        Option<Arrays>)
        requires
            places@.len() == elements@.len(),
            forall|i: int| 0 <= i < places@.len() ==> inside(*f, #[trigger] places@[i]),
        ensures
            r matches Some(x) ==> x.right(*f) && x.places == places && x.elements == elements,
    {
        let mut pairs: Vec<(u64, usize)> = Vec::new();
        let mut i: usize = 0;
        proof {
            reveal(paired);
            reveal(inside);
        }
        while i < places.len()
            invariant
                i <= places@.len(),
                forall|n: int| 0 <= n < places@.len() ==> inside(*f, #[trigger] places@[n]),
                forall|a: u64, n: int| #[trigger]
                    paired(pairs@, a as int, n) <==> 0 <= n < i && alloc_of(*f, places@[n]) == a,
            decreases places@.len() - i,
        {
            assert(inside(*f, places@[i as int]));
            let b = places[i].buffer;
            if b >= f.buffers.len() as u64 {
                return None;
            }
            let a = f.buffers[b as usize].alloc;
            assert(a == alloc_of(*f, places@[i as int]));
            let ghost was = pairs@;
            pairs.push((a, i));
            proof {
                lemma_paired_with(was, (a, i));
                assert forall|x: u64, n: int| #[trigger]
                    paired(pairs@, x as int, n) <==> 0 <= n < i + 1 && alloc_of(*f, places@[n])
                        == x by {
                    assert(paired(was, x as int, n) <==> 0 <= n < i && alloc_of(*f, places@[n])
                        == x);
                }
            }
            i += 1;
        }
        let near = group(&pairs, f.allocs.len())?;
        Some(Arrays { places, elements, near })
    }
}

/// What an array has to be, if it may have a byte of the piece that is looked at.
pub(crate) enum Wanted<'a> {
    /// An array that may have a cell of the numbers of the plan's codec: the codec, the cell's
    /// place in a number and its width.
    Number(&'a DeploymentData, u64, usize, u64),
    /// An array of words of this kind.
    Word(&'a WordKindData),
}

impl Wanted<'_> {
    /// An array of elements `e` is that.
    pub(crate) open spec fn allows(self, e: ElementWire) -> bool {
        match self {
            Wanted::Number(d, codec, k, width) => format_allows(*d, codec, k as int, width, e),
            Wanted::Word(k) => has_words(*k, e),
        }
    }

    /// `allows`, soundly.
    fn is_met(&self, e: ElementWire) -> (r: bool)
        ensures
            r ==> self.allows(e),
    {
        match self {
            Wanted::Number(d, codec, k, width) => is_format_allowed(d, *codec, *k, *width, e),
            Wanted::Word(k) => is_of_words(k, e),
        }
    }
}

/// **Whether each array is what is wanted, or clear of a piece of buffer `b`** (`is_clear`). Of a
/// piece that stays in its buffer only the arrays of the buffer's own allocation are looked at: all
/// others are clear of it.
pub(crate) fn check_all_or_clear(
    f: &FrameData,
    own: &Arrays,
    wanted: &Wanted<'_>,
    b: u64,
    stays: bool,
    range: Option<(i128, i128)>,
) -> (ok: bool)
    requires
        own.right(*f),
    ensures
        ok ==> forall|j: int|
            0 <= j < own.places@.len() ==> wanted.allows(#[trigger] own.elements@[j]) || is_clear(
                *f,
                own.places@[j],
                b,
                stays,
                match range {
                    Some(x) => Some((x.0 as int, x.1 as int)),
                    None => None,
                },
            ),
{
    let ghost to = match range {
        Some(x) => Some((x.0 as int, x.1 as int)),
        None => None::<(int, int)>,
    };
    let one_alloc = stays && b < f.buffers.len() as u64;
    let some = if one_alloc {
        own.near.of(f.buffers[b as usize].alloc)
    } else {
        None
    };
    if one_alloc && some.is_none() {
        assert forall|j: int| 0 <= j < own.places@.len() implies is_clear(
            *f,
            #[trigger] own.places@[j],
            b,
            stays,
            to,
        ) by {
            assert(!own.near.has(f.buffers@[b as int].alloc as int, j));
        }
        return true;
    }
    let many = match some {
        Some(list) => list.len(),
        None => own.places.len(),
    };
    let ghost nth = |t: int|
        match some {
            Some(list) => list@[t] as int,
            None => t,
        };
    let mut t: usize = 0;
    while t < many
        invariant
            t <= many && own.right(*f),
            to == (match range {
                Some(x) => Some((x.0 as int, x.1 as int)),
                None => None::<(int, int)>,
            }),
            some matches Some(list) ==> many == list@.len() && forall|n: int| #[trigger]
                listed(list@, n) ==> 0 <= n < own.places@.len(),
            some is None ==> many == own.places@.len(),
            nth == (|t: int|
                match some {
                    Some(list) => list@[t] as int,
                    None => t,
                }),
            forall|x: int|
                0 <= x < t ==> wanted.allows(own.elements@[#[trigger] nth(x)]) || is_clear(
                    *f,
                    own.places@[nth(x)],
                    b,
                    stays,
                    to,
                ),
        decreases many - t,
    {
        let i = match some {
            Some(list) => {
                assert(listed(list@, list@[t as int] as int)) by {
                    reveal(listed);
                }
                list[t]
            },
            None => t,
        };
        assert(i == nth(t as int));
        assert(inside(*f, own.places@[i as int]));
        assert(own.places@[i as int].buffer < f.buffers@.len()) by {
            reveal(inside);
        }
        if !wanted.is_met(own.elements[i]) && !check_clear(f, &own.places[i], b, stays, range) {
            return false;
        }
        t += 1;
    }
    proof {
        assert forall|j: int| 0 <= j < own.places@.len() implies wanted.allows(
            #[trigger] own.elements@[j],
        ) || is_clear(*f, own.places@[j], b, stays, to) by {
            if let Some(list) = some {
                let a = f.buffers@[b as int].alloc;
                if alloc_of(*f, own.places@[j]) == a {
                    assert(own.near.has(a as int, j));
                    assert(listed(list@, j));
                    let x = lemma_where_listed(list@, j);
                    assert(nth(x) == j);
                }
            } else {
                assert(nth(j) == j);
            }
        }
    }
    true
}

/// Array `p` is clear of a piece of buffer `b`: it lies in another allocation while the piece stays
/// in its buffer, or before or behind it in its own (`is_beside`).
pub(crate) open spec fn is_clear(
    f: FrameData,
    p: ArrayPlace,
    b: u64,
    stays: bool,
    range: Option<(int, int)>,
) -> bool {
    ||| stays && b < f.buffers@.len() && alloc_of(f, p) != f.buffers@[b as int].alloc
    ||| range matches Some(r) && is_beside(f, p, b, r)
}

/// Array `p` ends before the bytes `r` of buffer `b`, or begins behind them. Its own buffer is `b`,
/// or lies at a known distance from it.
#[verifier::opaque]
pub(crate) open spec fn is_beside(f: FrameData, p: ArrayPlace, b: u64, r: (int, int)) -> bool {
    exists|s: int| #[trigger]
        shifted(f, p.buffer, b, s) && (r.1 <= s + p.from || s + p.from + p.len <= r.0)
}

/// `is_clear`, decided.
pub(crate) fn check_clear(
    f: &FrameData,
    p: &ArrayPlace,
    b: u64,
    stays: bool,
    range: Option<(i128, i128)>,
) -> (r: bool)
    requires
        p.buffer < f.buffers@.len(),
    ensures
        r ==> is_clear(
            *f,
            *p,
            b,
            stays,
            match range {
                Some(x) => Some((x.0 as int, x.1 as int)),
                None => None,
            },
        ),
{
    if stays && b < f.buffers.len() as u64 && f.buffers[p.buffer as usize].alloc
        != f.buffers[b as usize].alloc {
        return true;
    }
    let Some((from, to)) = range else {
        return false;
    };
    let Some(s) = find_distance(f, p.buffer, b) else {
        return false;
    };
    let begins = s as i128 + p.from as i128;
    proof {
        reveal(is_beside);
        assert(shifted(*f, p.buffer, b, s as int));
    }
    to <= begins || begins + p.len as i128 <= from
}

/// An array that is clear of a piece has none of its bytes.
pub(crate) proof fn lemma_clear(
    at: (Deployment, nat, FrameData),
    args: Args,
    p: ArrayPlace,
    b: u64,
    how: (bool, Option<(int, int)>),
    piece: (int, nat),
    x: Addr,
)
    requires
        admitted(at, args),
        inside(at.2, p),
        is_clear(at.2, p, b, how.0, how.1),
        byte_range(addr_plus(args.base[BufferId(b as nat)], piece.0), piece.1).contains(x),
        how.0 ==> buffer_bytes(args, at.2.den(), BufferId(b as nat)).contains(x),
        how.1 matches Some(r) ==> r.0 <= piece.0 && piece.0 + piece.1 <= r.1,
    ensures
        !bytes_at(args, p).contains(x),
{
    let f = at.2;
    if how.0 && b < f.buffers@.len() && alloc_of(f, p) != f.buffers@[b as int].alloc {
        lemma_not_in_another(at.0, at.1, f, args, p, b, x);
    } else {
        reveal(is_beside);
        let r = how.1->Some_0;
        let s = choose|s: int| #[trigger]
            shifted(f, p.buffer, b, s) && (r.1 <= s + p.from || s + p.from + p.len <= r.0);
        lemma_shifted(at, args, p.buffer, b, s);
    }
}

// ---------------------------------------------------------------- Decided
/// `allows`, decided.
pub(crate) fn is_allowed(id: &str, k: usize, e: ElementWire) -> (r: bool)
    ensures
        r ==> allows(id@, k as int, e),
{
    match e {
        ElementWire::Bf16 => same_text(id, "coral/bf16"),
        ElementWire::U16 => same_text(id, "coral/bf16"),
        ElementWire::F32 => same_text(id, "coral/f32") || k == 1 && same_text(
            id,
            "coral/fp8-e4m3-blk",
        ),
        ElementWire::U32 => same_text(id, "coral/f32") || same_text(id, "coral/u32"),
        ElementWire::U8 => same_text(id, "coral/u8") || same_text(id, "coral/u8-within")
            || same_text(id, "coral/ue8m0") || same_text(id, "coral/fp8-e4m3"),
        ElementWire::F8E4M3Fn => k == 0 && same_text(id, "coral/fp8-e4m3-blk"),
        ElementWire::I32 => same_text(id, "coral/i32"),
        ElementWire::I64 => same_text(id, "coral/i64") || same_text(id, "coral/i64-within"),
        _ => false,
    }
}

/// `in_pairs`, decided.
fn is_in_pairs(s: &RegisteredSpec, width: u64, e: ElementWire) -> (r: bool)
    ensures
        r ==> in_pairs(*s, width, e),
{
    matches!(e, ElementWire::I32) && width == 8 && s.attributes.len() == 2 && s.attributes[1]
        < 0x8000_0000 && same_text(s.id.as_str(), "coral/i64-within")
}

/// `format_allows`, decided.
#[allow(clippy::manual_is_multiple_of, reason = "Verus reads the remainder")]
pub(crate) fn is_format_allowed(
    d: &DeploymentData,
    codec: u64,
    k: usize,
    width: u64,
    e: ElementWire,
) -> (r: bool)
    ensures
        r ==> format_allows(*d, codec, k as int, width, e),
{
    if codec >= d.policy.codecs.len() as u64 {
        return false;
    }
    let s = &d.policy.codecs[codec as usize];
    if !is_allowed(s.id.as_str(), k, e) && !is_in_pairs(s, width, e) {
        return false;
    }
    match e {
        ElementWire::Bf16 | ElementWire::U16 => width % 2 == 0,
        ElementWire::F32 | ElementWire::U32 | ElementWire::I32 => width % 4 == 0,
        ElementWire::I64 => width % 8 == 0,
        ElementWire::F8E4M3Fn | ElementWire::U8 => true,
        _ => false,
    }
}

/// `has_words`, decided.
pub(crate) fn is_of_words(k: &WordKindData, e: ElementWire) -> (r: bool)
    ensures
        r == has_words(*k, e),
{
    match k {
        WordKindData::U8 => matches!(e, ElementWire::U8),
        WordKindData::U32 => matches!(e, ElementWire::U32),
        WordKindData::I32 => matches!(e, ElementWire::I32),
        WordKindData::I64 => matches!(e, ElementWire::I64),
        WordKindData::U64 => false,
    }
}

/// An array that has a byte of cell `c` of view `v`, the numbers' cell `k`, has a format that the
/// view's allows.
#[verifier::opaque]
pub(crate) open spec fn cell_formatted(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    own: Arrays,
    c: CellData,
    k: int,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    forall|args: Args, m: Mem, pt: Point, i: int, x: Addr|
        #![trigger admitted(at, args), cell_bytes(m, args, pt, c.den()).contains(x), bytes_at(args, own.places@[i]).contains(x)]
        admitted(at, args) && ints_hold(asserts_den(pre), m, args) && point_ok(m, args, v.den(), pt)
            && 0 <= i < own.places@.len() && cell_bytes(m, args, pt, c.den()).contains(x)
            && bytes_at(args, own.places@[i]).contains(x) ==> format_allows(
            d,
            v.codec,
            k,
            c.width,
            own.elements@[i],
        )
}

/// `cell_formatted` of `c`, cell `k` of the view's numbers, soundly. `fits`: the plan's own check
/// has shown that the cell stays in its buffer.
#[allow(clippy::manual_map, reason = "Verus reads the explicit match")]
pub(crate) fn check_cell(
    d: &DeploymentData,
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    c: &CellData,
    k: usize,
    x: &Viewed<'_>,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
        x.fits ==> cell_fits(*f, *c, linears_den(x.view.bounds@), *x.view, x.pre@),
    ensures
        ok ==> cell_formatted(*d, at@, *own, *c, k as int, *x.view, x.pre@),
{
    let v = x.view;
    let range = if c.offset.words.is_empty() {
        match &x.ds {
            Some(ds) => match linear_range(&c.offset.linear, &f.params, ds) {
                Some(s) => Some((s.0 as i128, s.1 as i128 + c.width as i128)),
                None => None,
            },
            None => None,
        }
    } else {
        None
    };
    let ghost how = (
        x.fits,
        match range {
            Some(y) => Some((y.0 as int, y.1 as int)),
            None => None,
        },
    );
    proof {
        assert forall|args: Args, m: Mem, pt: Point|
            #![trigger admitted(at@, args), point_ok(m, args, v.den(), pt)]
            admitted(at@, args) && point_ok(m, args, v.den(), pt) && (how.1 is Some) implies (
        eval_linear(args, pt, c.offset.linear.den()) matches Some(o) && how.1->Some_0.0 <= o && o
            + c.width <= how.1->Some_0.1) by {
            lemma_cell_range(at@, args, m, pt, *c, *v, x.ds->Some_0@);
        }
    }
    if !check_all_or_clear(
        f,
        own,
        &Wanted::Number(d, v.codec, k, c.width),
        c.buffer.0,
        x.fits,
        range,
    ) {
        return false;
    }
    proof {
        lemma_cell_formatted(*d, at@, *own, (*c, k as int), (*v, x.pre@), how);
    }
    true
}

/// The range of a cell without a word, at every point.
pub(crate) proof fn lemma_cell_range(
    at: (Deployment, nat, FrameData),
    args: Args,
    m: Mem,
    pt: Point,
    c: CellData,
    v: ViewData,
    ds: Seq<Ivl>,
)
    requires
        admitted(at, args),
        point_ok(m, args, v.den(), pt),
        v.rank == v.bounds@.len(),
        box_in(at.2, linears_den(v.bounds@), ds),
    ensures
        in_ranges(args, pt, at.2.params@, ds),
{
    reveal(box_in);
    reveal(ViewData::den);
    lemma_frame_params(at.0, at.1, args, at.2);
    assert(at_box(args, pt, linears_den(v.bounds@)));
}

/// What the loop over the arrays has shown of a cell, in the words of `cell_formatted`.
pub(crate) proof fn lemma_cell_formatted(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    own: Arrays,
    cell: (CellData, int),
    of: (ViewData, Seq<AssertData>),
    how: (bool, Option<(int, int)>),
)
    requires
        own.right(at.2),
        of.0.rank == of.0.bounds@.len(),
        how.0 ==> cell_fits(at.2, cell.0, linears_den(of.0.bounds@), of.0, of.1),
        how.1 is Some ==> cell.0.offset.words@.len() == 0 && forall|args: Args, m: Mem, pt: Point|
            #![trigger admitted(at, args), point_ok(m, args, of.0.den(), pt)]
            admitted(at, args) && point_ok(m, args, of.0.den(), pt) ==> (eval_linear(
                args,
                pt,
                cell.0.offset.linear.den(),
            ) matches Some(o) && how.1->Some_0.0 <= o && o + cell.0.width <= how.1->Some_0.1),
        forall|j: int|
            0 <= j < own.places@.len() ==> format_allows(
                d,
                of.0.codec,
                cell.1,
                cell.0.width,
                #[trigger] own.elements@[j],
            ) || is_clear(at.2, own.places@[j], cell.0.buffer.0, how.0, how.1),
    ensures
        cell_formatted(d, at, own, cell.0, cell.1, of.0, of.1),
{
    reveal(cell_formatted);
    let (c, k) = cell;
    let (f, v, pre, b) = (at.2, of.0, of.1, c.buffer.0);
    assert forall|args: Args, m: Mem, pt: Point, i: int, x: Addr|
        #![trigger admitted(at, args), cell_bytes(m, args, pt, c.den()).contains(x), bytes_at(args, own.places@[i]).contains(x)]
        admitted(at, args) && ints_hold(asserts_den(pre), m, args) && point_ok(m, args, v.den(), pt)
            && 0 <= i < own.places@.len() && cell_bytes(m, args, pt, c.den()).contains(x)
            && bytes_at(args, own.places@[i]).contains(x) implies format_allows(
        d,
        v.codec,
        k,
        c.width,
        own.elements@[i],
    ) by {
        if !format_allows(d, v.codec, k, c.width, own.elements@[i]) {
            assert(is_clear(f, own.places@[i], b, how.0, how.1));
            let o = eval_affine(m, args, pt, c.offset.den())->Some_0;
            if how.0 {
                lemma_cell_stays(at, args, m, pt, c, (v, pre));
            }
            reveal(sum_words);
            lemma_clear(at, args, own.places@[i], b, how, (o, c.width as nat), x);
        }
    }
}

/// A cell that fits is inside its buffer at every point.
pub(crate) proof fn lemma_cell_stays(
    at: (Deployment, nat, FrameData),
    args: Args,
    m: Mem,
    pt: Point,
    c: CellData,
    of: (ViewData, Seq<AssertData>),
)
    requires
        admitted(at, args),
        ints_hold(asserts_den(of.1), m, args),
        point_ok(m, args, of.0.den(), pt),
        of.0.rank == of.0.bounds@.len(),
        cell_fits(at.2, c, linears_den(of.0.bounds@), of.0, of.1),
    ensures
        cell_in(m, args, at.2.den(), pt, c.den()),
{
    let (f, v, bs) = (at.2, of.0, linears_den(of.0.bounds@));
    lemma_frame_params(at.0, at.1, args, f);
    reveal(ViewData::den);
    assert(at_box(args, pt, bs));
    assert(buf_ready(args, f, c.buffer.0 as int));
    if c.offset.words@.len() == 0 && coral_plan_analysis::inside::fits(
        f,
        c.buffer.0 as int,
        c.offset.linear.den(),
        bs,
        1,
        c.width as int,
    ) {
        lemma_cell_in(m, args, f, pt, c, bs);
    } else {
        lemma_paged_cell_in(m, args, f, pt, c, v, of.1);
    }
}

/// `cell_formatted` of every cell of `cs`, each by its place there.
pub(crate) fn check_cells(
    d: &DeploymentData,
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    cs: &Vec<CellData>,
    x: &Viewed<'_>,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
        x.fits ==> cells_fit_pre(*f, cs@, linears_den(x.view.bounds@), *x.view, x.pre@),
    ensures
        ok ==> forall|k: int|
            0 <= k < cs@.len() ==> cell_formatted(
                *d,
                at@,
                *own,
                #[trigger] cs@[k],
                k,
                *x.view,
                x.pre@,
            ),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            own.right(*f) && at@.2 == *f,
            x.right(*f),
            x.fits ==> cells_fit_pre(*f, cs@, linears_den(x.view.bounds@), *x.view, x.pre@),
            forall|j: int|
                0 <= j < k ==> cell_formatted(*d, at@, *own, #[trigger] cs@[j], j, *x.view, x.pre@),
        decreases cs@.len() - k,
    {
        proof {
            reveal(cells_fit_pre);
        }
        if !check_cell(d, f, at, own, &cs[k], k, x) {
            return false;
        }
        k += 1;
    }
    true
}

/// An array that has a byte of word `w` over the box `bs` has the word's kind.
#[verifier::opaque]
pub(crate) open spec fn word_formatted(
    at: (Deployment, nat, FrameData),
    own: Arrays,
    w: WordData,
    bs: Seq<Linear>,
) -> bool {
    forall|args: Args, pt: Point, i: int, x: Addr|
        #![trigger admitted(at, args), word_bytes(args, pt, w.den()).contains(x), bytes_at(args, own.places@[i]).contains(x)]
        admitted(at, args) && at_box(args, pt, bs) && 0 <= i < own.places@.len() && word_bytes(
            args,
            pt,
            w.den(),
        ).contains(x) && bytes_at(args, own.places@[i]).contains(x) ==> has_words(
            w.kind,
            own.elements@[i],
        )
}

/// `word_formatted`, soundly.
pub(crate) fn check_word(
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    w: &WordData,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
    ensures
        ok ==> word_formatted(at@, *own, *w, linears_den(x.view.bounds@)),
{
    let n = kind_width(&w.kind);
    let stays = check_range_in_buffer(f, w.buffer.0, &w.index, &x.view.bounds, n as i64, n, steps);
    let index = match &x.ds {
        Some(ds) => linear_range(&w.index, &f.params, ds),
        None => None,
    };
    let range = match index {
        Some(s) => {
            proof {
                // A word has 1, 4 or 8 bytes.
                if n == 1 {
                    assert(s.0 * n == s.0 && s.1 * n == s.1);
                } else if n == 4 {
                    assert(s.0 * n == s.0 * 4 && s.1 * n == s.1 * 4);
                } else {
                    assert(s.0 * n == s.0 * 8 && s.1 * n == s.1 * 8);
                }
            }
            Some((s.0 as i128 * n as i128, s.1 as i128 * n as i128 + n as i128))
        },
        None => None,
    };
    let ghost how = (
        stays,
        match range {
            Some(y) => Some((y.0 as int, y.1 as int)),
            None => None,
        },
    );
    if !check_all_or_clear(f, own, &Wanted::Word(&w.kind), w.buffer.0, stays, range) {
        return false;
    }
    proof {
        lemma_word_formatted(
            at@,
            *own,
            *w,
            (
                *x.view,
                match index {
                    Some(s) => Some((s, x.ds->Some_0@)),
                    None => None,
                },
            ),
            how,
        );
    }
    true
}

/// What the loop over the arrays has shown of a word, in the words of `word_formatted`.
pub(crate) proof fn lemma_word_formatted(
    at: (Deployment, nat, FrameData),
    own: Arrays,
    w: WordData,
    of: (ViewData, Option<(Ivl, Seq<Ivl>)>),
    how: (bool, Option<(int, int)>),
)
    requires
        own.right(at.2),
        of.0.rank == of.0.bounds@.len(),
        how.0 ==> fits(
            at.2,
            w.buffer.0 as int,
            w.index.den(),
            linears_den(of.0.bounds@),
            word_width(w.kind.den()) as int,
            word_width(w.kind.den()) as int,
        ),
        how.1 is Some ==> of.1 is Some && how.1->Some_0 == (
            of.1->Some_0.0.0 * word_width(w.kind.den()) as int,
            of.1->Some_0.0.1 * word_width(w.kind.den()) as int + word_width(w.kind.den()) as int,
        ) && box_in(at.2, linears_den(of.0.bounds@), of.1->Some_0.1) && forall|
            args: Args,
            pt: Point,
        | #[trigger]
            in_ranges(args, pt, at.2.params@, of.1->Some_0.1) ==> val_in(
                eval_linear(args, pt, w.index.den()),
                of.1->Some_0.0,
            ),
        forall|j: int|
            0 <= j < own.places@.len() ==> has_words(w.kind, #[trigger] own.elements@[j])
                || is_clear(at.2, own.places@[j], w.buffer.0, how.0, how.1),
    ensures
        word_formatted(at, own, w, linears_den(of.0.bounds@)),
{
    reveal(word_formatted);
    let (f, bs, b, n) = (
        at.2,
        linears_den(of.0.bounds@),
        w.buffer.0,
        word_width(w.kind.den()) as int,
    );
    assert forall|args: Args, pt: Point, i: int, x: Addr|
        #![trigger admitted(at, args), word_bytes(args, pt, w.den()).contains(x), bytes_at(args, own.places@[i]).contains(x)]
        admitted(at, args) && at_box(args, pt, bs) && 0 <= i < own.places@.len() && word_bytes(
            args,
            pt,
            w.den(),
        ).contains(x) && bytes_at(args, own.places@[i]).contains(x) implies has_words(
        w.kind,
        own.elements@[i],
    ) by {
        if !has_words(w.kind, own.elements@[i]) {
            assert(is_clear(f, own.places@[i], b, how.0, how.1));
            lemma_frame_params(at.0, at.1, args, f);
            let k = eval_linear(args, pt, w.index.den())->Some_0;
            if how.0 {
                assert(buf_ready(args, f, b as int)) by {
                    lemma_clear_in_frame(f, own.places@[i], b, how);
                }
                lemma_word_in(args, f, pt, w, bs);
            }
            if how.1 is Some {
                let s = of.1->Some_0.0;
                assert(in_ranges(args, pt, f.params@, of.1->Some_0.1)) by {
                    reveal(box_in);
                }
                assert(val_in(eval_linear(args, pt, w.index.den()), s));
                lemma_mul_inequality(s.0 as int, k, n);
                lemma_mul_inequality(k, s.1 as int, n);
                lemma_mul_is_commutative(n, k);
            }
            lemma_clear(at, args, own.places@[i], b, how, (n * k, n as nat), x);
        }
    }
}

/// A buffer that an array was found clear of is one of the frame's.
proof fn lemma_clear_in_frame(f: FrameData, p: ArrayPlace, b: u64, how: (bool, Option<(int, int)>))
    requires
        inside(f, p),
        is_clear(f, p, b, how.0, how.1),
    ensures
        b < f.buffers@.len(),
{
    reveal(inside);
    reveal(is_beside);
    reveal(shift_ok);
}

/// `word_formatted` of every word of a term.
#[verifier::opaque]
pub(crate) open spec fn words_checked(
    at: (Deployment, nat, FrameData),
    own: Arrays,
    a: AffineData,
    bs: Seq<Linear>,
) -> bool {
    forall|j: int|
        0 <= j < a.words@.len() ==> word_formatted(at, own, (#[trigger] a.words@[j]).1, bs)
}

/// `words_checked`, soundly.
pub(crate) fn check_term(
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    a: &AffineData,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
    ensures
        ok ==> words_checked(at@, *own, *a, linears_den(x.view.bounds@)),
{
    let mut j: usize = 0;
    while j < a.words.len()
        invariant
            j <= a.words@.len(),
            own.right(*f) && at@.2 == *f,
            x.right(*f),
            forall|k: int|
                0 <= k < j ==> word_formatted(
                    at@,
                    *own,
                    (#[trigger] a.words@[k]).1,
                    linears_den(x.view.bounds@),
                ),
        decreases a.words@.len() - j,
    {
        if !check_word(f, at, own, &a.words[j].1, x, steps) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(words_checked);
    }
    true
}

/// `words_checked` of all terms of a view.
pub(crate) open spec fn view_checked(
    at: (Deployment, nat, FrameData),
    own: Arrays,
    v: ViewData,
) -> bool {
    let bs = linears_den(v.bounds@);
    &&& forall|k: int|
        0 <= k < v.cells@.len() ==> words_checked(at, own, (#[trigger] v.cells@[k]).offset, bs)
    &&& forall|k: int|
        0 <= k < v.write_units@.len() ==> words_checked(
            at,
            own,
            (#[trigger] v.write_units@[k]).offset,
            bs,
        )
    &&& forall|k: int|
        0 <= k < v.guards@.len() ==> words_checked(at, own, #[trigger] v.guards@[k], bs)
}

/// The words of the offsets of `cs`.
pub(crate) fn check_offsets(
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    cs: &Vec<CellData>,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
    ensures
        ok ==> forall|k: int|
            0 <= k < cs@.len() ==> words_checked(
                at@,
                *own,
                (#[trigger] cs@[k]).offset,
                linears_den(x.view.bounds@),
            ),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            own.right(*f) && at@.2 == *f,
            x.right(*f),
            forall|j: int|
                0 <= j < k ==> words_checked(
                    at@,
                    *own,
                    (#[trigger] cs@[j]).offset,
                    linears_den(x.view.bounds@),
                ),
        decreases cs@.len() - k,
    {
        if !check_term(f, at, own, &cs[k].offset, x, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `view_checked`, soundly.
pub(crate) fn check_view_words(
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
        x.right(*f),
    ensures
        ok ==> view_checked(at@, *own, *x.view),
{
    let v = x.view;
    if !check_offsets(f, at, own, &v.cells, x, steps) || !check_offsets(
        f,
        at,
        own,
        &v.write_units,
        x,
        steps,
    ) {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            own.right(*f) && at@.2 == *f,
            x.right(*f) && *x.view == *v,
            forall|j: int|
                0 <= j < k ==> words_checked(
                    at@,
                    *own,
                    #[trigger] v.guards@[j],
                    linears_den(v.bounds@),
                ),
        decreases v.guards@.len() - k,
    {
        if !check_term(f, at, own, &v.guards[k], x, steps) {
            return false;
        }
        k += 1;
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use ElementWire::*;

    /// **Which arrays may have the numbers of each format**, by the cell, and no other. The last
    /// two are names that the start does not know.
    #[test]
    fn a_format_goes_with_its_own_arrays_alone() {
        const ALL: [ElementWire; 11] = [Bool, I8, I32, I64, U8, U16, U32, F8E4M3Fn, Bf16, F16, F32];
        let rows: [(&str, usize, &[ElementWire]); 15] = [
            ("coral/bf16", 0, &[U16, Bf16]),
            ("coral/f32", 0, &[U32, F32]),
            ("coral/i32", 0, &[I32]),
            ("coral/u32", 0, &[U32]),
            ("coral/i64", 0, &[I64]),
            ("coral/u8", 0, &[U8]),
            ("coral/u8-within", 0, &[U8]),
            ("coral/i64-within", 0, &[I64]),
            ("coral/ue8m0", 0, &[U8]),
            ("coral/fp8-e4m3", 0, &[U8]),
            ("coral/fp8-e4m3-blk", 0, &[F8E4M3Fn]),
            ("coral/fp8-e4m3-blk", 1, &[F32]),
            ("coral/fp8-e4m3-blk", 2, &[]),
            ("coral/fp8-e5m2-blk", 0, &[]),
            ("coral/anything", 0, &[]),
        ];
        for (id, k, own) in rows {
            let allowed: Vec<_> = ALL.into_iter().filter(|e| is_allowed(id, k, *e)).collect();
            assert_eq!(allowed, own, "{id}, cell {k}");
        }
    }

    /// **Two I32 for a number of 8 bytes, where its format keeps it below 2^31**, and in no other
    /// case: not without a bound, not one number above, not for a cell of 4 bytes, and in no other
    /// array of 4 bytes.
    #[test]
    fn a_bounded_number_may_lie_as_two_halves() {
        let asked = |id: &str, bounds: &[u64], width: u64, e: ElementWire| {
            let s = RegisteredSpec {
                id: id.to_owned(),
                attributes: bounds.to_vec(),
            };
            is_in_pairs(&s, width, e)
        };
        let (within, most) = ("coral/i64-within", 0x7fff_ffff);
        assert!(asked(within, &[0, most], 8, I32));
        assert!(!asked(within, &[0, most + 1], 8, I32), "2^31");
        assert!(!asked(within, &[], 8, I32), "no bound");
        assert!(!asked(within, &[0, most], 4, I32), "a cell of 4 bytes");
        assert!(!asked(within, &[0, most], 8, U32) && !asked(within, &[0, most], 8, F32));
        for id in ["coral/i64", "coral/u8-within", "coral/f32"] {
            assert!(!asked(id, &[0, most], 8, I32), "{id}");
        }
    }
}
