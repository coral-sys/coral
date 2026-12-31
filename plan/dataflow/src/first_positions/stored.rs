//! **What a proposing plan stores**: of each write the shape of the rows that it is of, by the
//! guards that hold the row's word, and of each allocation that such plans write into all of its
//! shapes ([`written_by_proposals`]).
use super::*;

verus! {

/// What the check found of a write: the coordinates of the page and of the row in it, the guards
/// that hold the row's word from above and from below, and the range of the rest of the cell's
/// place.
ghost struct StoreFound {
    p: int,
    i: int,
    g: int,
    h: int,
    ds: Seq<Ivl>,
    s: Ivl,
}

/// The parts of a write that say `stores_named_positions`, each by itself.
#[verifier::opaque]
spec fn store_form(
    f: FrameData,
    v: View,
    b: BufferIx,
    w: CachedPositionShape,
    o: StoreFound,
) -> bool {
    let c = v.cells[0];
    let (g, h) = (v.guards[o.g], v.guards[o.h]);
    &&& v.bounds.len() == v.rank == o.ds.len() && box_in(f, v.bounds, o.ds) && 0 <= o.p < v.rank
        && 0 <= o.i < v.rank && o.ds[o.i].1 < w.places
    &&& v.cells.len() == 1 && c.buffer == BufferId(b.0 as nat) && c.offset.words.len() == 0
    &&& splits(f, o.ds, c.offset.linear, (o.p, w.page as int), (o.i, w.row as int), o.s) && w.lo
        <= o.s.0 && o.s.1 + c.dtype.width <= w.lo + w.row
    &&& 0 <= o.g < v.guards.len() && 0 <= o.h < v.guards.len() && g.words.len() == 1
        && h.words.len() == 1 && g.words[0].0 == -1 && h.words[0].0 == 1 && g.words[0].1
        == h.words[0].1
    &&& index_is(g.linear, 0, (o.p, w.places as int), (o.i, 1)) && index_is(
        h.linear,
        0,
        (o.p, -w.places),
        (o.i, -1),
    )
}

/// So the form is enough.
proof fn lemma_store_form(f: FrameData, v: View, b: BufferIx, w: CachedPositionShape, o: StoreFound)
    requires
        store_form(f, v, b, w, o),
    ensures
        stores_named_positions(f, v, b, w),
{
    reveal(stores_named_positions);
    assert forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) implies exists|
        u: int,
        i: int,
    | #[trigger]
        point_stores((m, args), v, pt, b, w, u, i) by {
        reveal(store_form);
        let (c, g, h) = (v.cells[0], v.guards[o.g], v.guards[o.h]);
        lemma_in_the_box(f, v, o.ds, m, args, pt);
        let (u, i) = (pt[o.p], pt[o.i]);
        assert(within(i, o.ds[o.i])) by {
            reveal(in_ranges);
        }
        assert(eval_affine(m, args, pt, g) is Some && eval_affine(m, args, pt, g)->Some_0 >= 0);
        assert(eval_affine(m, args, pt, h) is Some && eval_affine(m, args, pt, h)->Some_0 >= 0);
        lemma_one_word(m, args, pt, g);
        lemma_one_word(m, args, pt, h);
        let x = word_value(m, args, pt, g.words[0].1)->Some_0;
        assert(x == w.places * u + i) by {
            reveal(index_is);
            assert((-1) * x == -x && 1 * x == x && 1 * i == i && (-1) * i == -i);
            lemma_mul_unary_negation(w.places as int, u);
        }
        assert forall|x: Addr| #[trigger]
            cells_bytes(m, args, pt, v.cells).contains(x) implies place_bytes(
            args,
            b,
            w,
            u,
            i,
        ).contains(x) by {
            assert(cell_bytes(m, args, pt, c).contains(x));
            reveal_with_fuel(sum_words, 1);
            assert(eval_linear(args, pt, c.offset.linear) is Some);
            reveal(splits);
        }
        assert(point_stores((m, args), v, pt, b, w, u, i)) by {
            reveal(point_stores);
            assert(v.guards[o.g].words.len() == 1);
        }
    }
}

/// A point of a view has coordinates in the ranges that were found of its box, and none is
/// negative.
pub(crate) proof fn lemma_in_the_box(
    f: FrameData,
    v: View,
    ds: Seq<Ivl>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        v.bounds.len() == v.rank && box_in(f, v.bounds, ds) && params_in(args, f.params@)
            && point_ok(m, args, v, pt),
    ensures
        pt.len() == v.rank && in_ranges(args, pt, f.params@, ds) && forall|k: int|
            0 <= k < pt.len() ==> 0 <= #[trigger] pt[k],
{
    assert(at_box(args, pt, v.bounds));
    reveal(box_in);
    assert forall|k: int| 0 <= k < pt.len() implies 0 <= #[trigger] pt[k] by {
        assert(eval_linear(args, pt, v.bounds[k]) is Some);
    }
}

/// The two words are one.
fn same_word(a: &WordData, b: &WordData) -> (ok: bool)
    ensures
        ok ==> a.den() == b.den(),
{
    if a.buffer.0 != b.buffer.0 || !kind_eq(&a.kind, &b.kind) || a.index.constant
        != b.index.constant || a.index.stride_terms.len() != 0 || b.index.stride_terms.len() != 0
        || a.index.terms.len() != 1 || b.index.terms.len() != 1 {
        return false;
    }
    let ok = match (&a.index.terms[0].1, &b.index.terms[0].1) {
        (VarData::Dim(x), VarData::Dim(y)) => *x == *y && a.index.terms[0].0 == b.index.terms[0].0,
        _ => false,
    };
    proof {
        if ok {
            assert(a.index.den().terms =~= b.index.den().terms);
            assert(a.index.den().stride_terms =~= b.index.den().stride_terms);
        }
    }
    ok
}

/// Another guard that has the word of guard `g` with the sign +, beside `-(places * p + i)`; guard
/// `g` has it with the sign -, beside `places * p + i`.
fn other_side(v: &ViewData, g: usize, places: i64, p: usize, i: usize) -> (r: Option<usize>)
    requires
        g < v.guards@.len() && v.guards@[g as int].words@.len() == 1 && 0 < places,
    ensures
        r matches Some(h) ==> {
            let (a, b) = (v.guards@[g as int].den(), v.guards@[h as int].den());
            &&& h < v.guards@.len() && b.words.len() == 1 && b.words[0].0 == 1 && b.words[0].1
                == a.words[0].1
            &&& index_is(a.linear, 0, (p as int, places as int), (i as int, 1)) && index_is(
                b.linear,
                0,
                (p as int, -places),
                (i as int, -1),
            )
        },
{
    let a = &v.guards[g];
    if !check_index_is(&a.linear, 0, (p, places), (i, 1)) {
        return None;
    }
    let mut h: usize = 0;
    while h < v.guards.len()
        invariant
            g < v.guards@.len() && 0 < places && *a == v.guards@[g as int] && a.words@.len() == 1
                && index_is(a.linear.den(), 0, (p as int, places as int), (i as int, 1)),
        decreases v.guards@.len() - h,
    {
        let b = &v.guards[h];
        if b.words.len() == 1 && b.words[0].0 == 1 && same_word(&b.words[0].1, &a.words[0].1)
            && check_index_is(&b.linear, 0, (p, -places), (i, -1)) {
            proof {
                assert(a.den().words[0] == (a.words@[0].0 as int, a.words@[0].1.den()));
                assert(b.den().words[0] == (b.words@[0].0 as int, b.words@[0].1.den()));
            }
            return Some(h);
        }
        h += 1;
    }
    None
}

/// Where row 0 starts in a page, for a piece of a row. `of`: the piece's shape, with its own start;
/// `end`: where its bytes in row 0 end; `al`: its allocation; `hs`: all pieces, each with its
/// allocation. The row starts at the least start of a piece of the same allocation, page and stride
/// that this piece ends within one stride of; without one, at the piece's own start. A hint alone:
/// the caller checks that the cell lies in the row.
fn least_start(
    hs: &[(u64, CachedPositionShape)],
    al: u64,
    of: &CachedPositionShape,
    end: i128,
) -> (lo: i64) {
    let mut lo = of.lo;
    let mut n: usize = 0;
    while n < hs.len()
        decreases hs@.len() - n,
    {
        let h = &hs[n].1;
        if hs[n].0 == al && h.page == of.page && h.places == of.places && h.row == of.row && h.lo
            < lo && end <= h.lo as i128 + h.row as i128 {
            lo = h.lo;
        }
        n += 1;
    }
    lo
}

/// The shape, by where the cell lies: `at.0` are the coordinates of the page and of the row in it,
/// and the guards `at.1` hold the row's word from above and from below. `hs`: the pieces of rows
/// that are kept, each with its allocation; `al`: that of the write.
fn shape_by(
    f: &FrameData,
    v: &ViewData,
    ds: &Vec<Ivl>,
    places: i64,
    at: ((usize, usize), (usize, usize)),
    hs: &[(u64, CachedPositionShape)],
    al: u64,
) -> (r: Option<CachedPositionShape>)
    requires
        v.write_units@.len() == 1 && v.write_units@[0].offset.words@.len() == 0 && v.bounds@.len()
            == v.rank == ds@.len() && box_in(*f, linears_den(v.bounds@), ds@),
        0 < places && at.0.0 < ds@.len() && at.0.1 < ds@.len() && ds@[at.0.1 as int].1 < places
            && at.1.0 < v.guards@.len() && at.1.1 < v.guards@.len(),
        ({
            let (d, gh) = at;
            let (a, b) = (v.guards@[gh.0 as int].den(), v.guards@[gh.1 as int].den());
            &&& a.words.len() == 1 && a.words[0].0 == -1 && b.words.len() == 1 && b.words[0].0 == 1
                && b.words[0].1 == a.words[0].1
            &&& index_is(a.linear, 0, (d.0 as int, places as int), (d.1 as int, 1)) && index_is(
                b.linear,
                0,
                (d.0 as int, -places),
                (d.1 as int, -1),
            )
        }),
    ensures
        r matches Some(w) ==> stores_named_positions(
            *f,
            view_by(*v, v.write_units@),
            v.write_units@[0].buffer,
            w,
        ),
{
    let (d, gh) = at;
    let c = &v.write_units[0];
    let (page, row) = (coef_of(&c.offset.linear, d.0)?, coef_of(&c.offset.linear, d.1)?);
    let s = split_range(f, ds, &c.offset.linear, (d.0, page), (d.1, row))?;
    let end = s.1 as i128 + c.width as i128;
    let lo = least_start(
        hs,
        al,
        &CachedPositionShape { page, places, lo: c.offset.linear.constant, row },
        end,
    );
    let top = lo.checked_add(row)?;
    if s.0 < lo || end > top as i128 {
        return None;
    }
    let w = CachedPositionShape { page, places, lo, row };
    proof {
        let u = view_by(*v, v.write_units@);
        let o = StoreFound {
            p: d.0 as int,
            i: d.1 as int,
            g: gh.0 as int,
            h: gh.1 as int,
            ds: ds@,
            s,
        };
        assert(u.cells.len() == 1 && u.cells[0] == c.den() && u.bounds == linears_den(v.bounds@)
            && u.rank == v.rank && u.bounds.len() == u.rank && u.guards == affines_den(v.guards@))
            by {
            reveal(ViewData::den);
        }
        assert(u.guards[gh.0 as int] == v.guards@[gh.0 as int].den() && u.guards[gh.1 as int]
            == v.guards@[gh.1 as int].den());
        assert(store_form(*f, u, c.buffer, w, o)) by {
            reveal(store_form);
        }
        lemma_store_form(*f, u, c.buffer, w, o);
    }
    Some(w)
}

/// The shape of the rows that the write stores, or none: one that has room for all its rows in a
/// page. `hs`, `al`: as in `shape_by`.
fn shape_of(f: &FrameData, v: &ViewData, hs: &[(u64, CachedPositionShape)], al: u64) -> (r: Option<
    CachedPositionShape,
>)
    ensures
        r matches Some(w) ==> v.write_units@.len() == 1 && shapes_agree(w, w)
            && stores_named_positions(*f, view_by(*v, v.write_units@), v.write_units@[0].buffer, w),
{
    let w = written_shape(f, v, hs, al)?;
    if w.places <= 0 || w.row <= 0 || w.lo < 0 || w.row.checked_mul(w.places)?.checked_add(w.lo)?
        > w.page {
        return None;
    }
    Some(w)
}

/// **The piece of a row that the write stores**, or none: rows that start where the piece does. A
/// kernel may write a row in several, such as codes, their scales and a byte that fills them up; a
/// piece's rows, taken from its own first byte on, may end behind the page.
pub(crate) fn piece_of(f: &FrameData, v: &ViewData) -> (r: Option<CachedPositionShape>)
    ensures
        r matches Some(w) ==> v.write_units@.len() == 1 && stores_named_positions(
            *f,
            view_by(*v, v.write_units@),
            v.write_units@[0].buffer,
            w,
        ),
{
    let none: Vec<(u64, CachedPositionShape)> = Vec::new();
    written_shape(f, v, none.as_slice(), 0)
}

/// Rows in which the write lies, each point in one that a guard's word names; or none. `hs`, `al`:
/// as in `shape_by`.
fn written_shape(f: &FrameData, v: &ViewData, hs: &[(u64, CachedPositionShape)], al: u64) -> (r:
    Option<CachedPositionShape>)
    ensures
        r matches Some(w) ==> v.write_units@.len() == 1 && stores_named_positions(
            *f,
            view_by(*v, v.write_units@),
            v.write_units@[0].buffer,
            w,
        ),
{
    if v.write_units.len() != 1 || v.bounds.len() as u64 != v.rank || v.bounds.len() > 64 {
        return None;
    }
    let c = &v.write_units[0];
    if c.offset.words.len() != 0 || c.width > i64::MAX as u64 {
        return None;
    }
    let ds = find_box_ranges(f, &v.bounds)?;
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            v.write_units@.len() == 1 && v.bounds@.len() == v.rank && *c == v.write_units@[0]
                && c.offset.words@.len() == 0 && c.width <= i64::MAX && box_in(
                *f,
                linears_den(v.bounds@),
                ds@,
            ),
        decreases v.guards@.len() - g,
    {
        // `places * p + i` is no less than the word: and by another guard no more.
        let a = &v.guards[g];
        if a.words.len() == 1 && a.words[0].0 == -1 {
            assert(a.den().words[0] == (a.words@[0].0 as int, a.words@[0].1.den()));
            if let Some(((places, p), (_, i))) = two_dims(&a.linear) {
                if places > 0 && ds.len() == v.bounds.len() && p < ds.len() as u64 && i
                    < ds.len() as u64 && ds[i as usize].1 < places {
                    let (p, i) = (p as usize, i as usize);
                    if let Some(h) = other_side(v, g, places, p, i) {
                        return shape_by(f, v, &ds, places, ((p, i), (g, h)), hs, al);
                    }
                }
            }
        }
        g += 1;
    }
    None
}

/// `by_words`, decided.
fn says_by_words(v: &ViewData) -> (r: bool)
    ensures
        r == by_words(*v),
{
    proof {
        reveal(by_words);
    }
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len() && forall|i: int|
                0 <= i < g ==> (#[trigger] v.guards@[i]).words@.len() == 0,
        decreases v.guards@.len() - g,
    {
        if v.guards[g].words.len() > 0 {
            proof {
                reveal(by_words);
            }
            return true;
        }
        g += 1;
    }
    let mut c: usize = 0;
    while c < v.write_units.len()
        invariant
            c <= v.write_units@.len() && forall|i: int|
                0 <= i < c ==> (#[trigger] v.write_units@[i]).offset.words@.len() == 0,
            forall|i: int| 0 <= i < v.guards@.len() ==> (#[trigger] v.guards@[i]).words@.len() == 0,
        decreases v.write_units@.len() - c,
    {
        if v.write_units[c].offset.words.len() > 0 {
            proof {
                reveal(by_words);
            }
            return true;
        }
        c += 1;
    }
    false
}

/// One allocation that proposing plans write into.
pub(crate) struct Written {
    /// The place in it that the first write goes to.
    pub(crate) home: BufferData,
    /// Some write there says by words where it goes.
    pub(crate) words: bool,
    /// The shapes of the rows that are stored there; none, if some write there stores no such rows,
    /// or goes to another place.
    pub(crate) shapes: Option<Vec<CachedPositionShape>>,
}

/// The entry `x` has what one write says: the view `v` of a plan with the frame `f`, through its
/// buffer `b`.
#[verifier::opaque]
pub(crate) open spec fn has_write(x: Written, f: FrameData, v: ViewData, b: u64) -> bool {
    &&& by_words(v) ==> x.words
    &&& x.shapes matches Some(xs) ==> f.buffers@[b as int] == x.home && v.write_units@.len() == 1
        && exists|k: int|
        0 <= k < xs@.len() && stores_named_positions(
            f,
            view_by(v, v.write_units@),
            BufferIx(b),
            #[trigger] xs@[k],
        )
}

/// Each two of the shapes agree.
#[verifier::opaque]
pub(crate) open spec fn all_agree(xs: Seq<CachedPositionShape>) -> bool {
    forall|x: int, y: int|
        0 <= x < xs.len() && 0 <= y < xs.len() ==> shapes_agree(#[trigger] xs[x], #[trigger] xs[y])
}

/// The list as a whole: no allocation twice, and the shapes of each agree.
#[verifier::opaque]
pub(crate) open spec fn list_right(ws: Seq<Written>) -> bool {
    &&& forall|x: int, y: int|
        0 <= x < y < ws.len() ==> (#[trigger] ws[x]).home.alloc != (#[trigger] ws[y]).home.alloc
    &&& forall|x: int|
        0 <= x < ws.len() ==> ((#[trigger] ws[x]).shapes matches Some(xs) ==> all_agree(xs@))
}

/// The list has the write `w` of plan `p`.
#[verifier::opaque]
pub(crate) open spec fn noted(
    d: DeploymentData,
    ws: Seq<Written>,
    p: int,
    w: (int, int, int, int),
) -> bool {
    let (f, b) = (d.plans@[p].frame, written_buffer(d, p, w));
    exists|k: int|
        0 <= k < ws.len() && (#[trigger] ws[k]).home.alloc == f.buffers@[b as int].alloc
            && has_write(ws[k], f, event_at(d, p, (w.0, w.1)).writes@[w.2], b)
}

/// The list has every write of every proposing plan.
#[verifier::opaque]
pub(crate) open spec fn all_noted(d: DeploymentData, ws: Seq<Written>) -> bool {
    forall|p: int, w: (int, int, int, int)|
        0 <= p < d.plans@.len() && #[trigger] proposes(d, p) && #[trigger] is_write(d, p, w)
            ==> written_buffer(d, p, w) < d.plans@[p].frame.buffers@.len() && noted(d, ws, p, w)
}

/// `b` keeps what `a` had: an entry of the same allocation for each, with all that it said.
#[verifier::opaque]
spec fn keeps_all(a: Seq<Written>, b: Seq<Written>) -> bool {
    forall|k: int|
        0 <= k < a.len() ==> exists|n: int|
            0 <= n < b.len() && says_more(#[trigger] a[k], #[trigger] b[n])
}

/// The entry `y` is of the same place as `x`, and says all that `x` says.
spec fn says_more(x: Written, y: Written) -> bool {
    &&& y.home == x.home && (x.words ==> y.words)
    &&& y.shapes matches Some(ys) ==> (x.shapes matches Some(xs) && forall|k: int|
        0 <= k < xs@.len() ==> ys@.contains(#[trigger] xs@[k]))
}

/// So a write that was on the list still is.
proof fn lemma_still_noted(
    d: DeploymentData,
    a: Seq<Written>,
    b: Seq<Written>,
    p: int,
    w: (int, int, int, int),
)
    requires
        noted(d, a, p, w) && keeps_all(a, b),
    ensures
        noted(d, b, p, w),
{
    reveal(noted);
    reveal(keeps_all);
    reveal(has_write);
    let (f, u) = (d.plans@[p].frame, written_buffer(d, p, w));
    let v = event_at(d, p, (w.0, w.1)).writes@[w.2];
    let k = choose|k: int|
        0 <= k < a.len() && (#[trigger] a[k]).home.alloc == f.buffers@[u as int].alloc && has_write(
            a[k],
            f,
            v,
            u,
        );
    let n = choose|n: int| 0 <= n < b.len() && says_more(a[k], #[trigger] b[n]);
    if let (Some(xs), Some(ys)) = (a[k].shapes, b[n].shapes) {
        let i = choose|i: int|
            0 <= i < xs@.len() && stores_named_positions(
                f,
                view_by(v, v.write_units@),
                BufferIx(u),
                #[trigger] xs@[i],
            );
        assert(ys@.contains(xs@[i]));
        let j = choose|j: int| 0 <= j < ys@.len() && ys@[j] == xs@[i];
        assert(stores_named_positions(f, view_by(v, v.write_units@), BufferIx(u), ys@[j]));
    }
    assert(has_write(b[n], f, v, u));
}

pub(crate) fn buffers_equal(a: &BufferData, b: &BufferData) -> (r: bool)
    ensures
        r == (*a == *b),
{
    a.alloc == b.alloc && a.first == b.first && a.count == b.count
}

/// A list has each of its shapes.
proof fn lemma_has_itself(xs: Seq<CachedPositionShape>)
    ensures
        forall|k: int| 0 <= k < xs.len() ==> xs.contains(#[trigger] xs[k]),
{
}

/// The list with the shape `w`, if it was not there yet; none, if it does not agree with one of
/// them.
fn with_shape(xs: Vec<CachedPositionShape>, w: CachedPositionShape) -> (r: Option<
    Vec<CachedPositionShape>,
>)
    requires
        all_agree(xs@) && shapes_agree(w, w),
    ensures
        r matches Some(ys) ==> all_agree(ys@) && ys@.contains(w) && forall|k: int|
            0 <= k < xs@.len() ==> ys@.contains(#[trigger] xs@[k]),
{
    let ghost had = xs@;
    let mut out = xs;
    let mut k: usize = 0;
    while k < out.len()
        invariant
            k <= out@.len() && out@ == had && had == xs@ && all_agree(had) && shapes_agree(w, w),
            forall|i: int|
                0 <= i < k ==> shapes_agree(#[trigger] had[i], w) && shapes_agree(w, had[i]),
        decreases out@.len() - k,
    {
        let x = out[k];
        assert(shapes_agree(had[k as int], had[k as int])) by {
            reveal(all_agree);
        }
        if x.page == w.page && x.places == w.places && x.lo == w.lo && x.row == w.row {
            proof {
                assert(out@[k as int] == w && all_agree(out@));
                lemma_has_itself(out@);
            }
            return Some(out);
        }
        let (a, b) = (
            x.row as i128 * x.places as i128 + x.lo as i128,
            w.row as i128 * w.places as i128 + w.lo as i128,
        );
        if x.page != w.page || x.places != w.places || (a > w.lo as i128 && b > x.lo as i128) {
            return None;
        }
        k += 1;
    }
    out.push(w);
    proof {
        reveal(all_agree);
        assert(out@ =~= had.push(w));
        assert(out@[had.len() as int] == w);
        assert forall|i: int| 0 <= i < had.len() implies out@.contains(#[trigger] had[i]) by {
            assert(out@[i] == had[i]);
        }
        assert forall|x: int, y: int|
            0 <= x < out@.len() && 0 <= y < out@.len() implies shapes_agree(
            #[trigger] out@[x],
            #[trigger] out@[y],
        ) by {
            if x < had.len() {
                assert(out@[x] == had[x]);
            }
            if y < had.len() {
                assert(out@[y] == had[y]);
            }
        }
    }
    Some(out)
}

/// One more write of a proposing plan with the frame `f`: the view `v`, through its buffer `b`.
/// `hs`: the pieces of all rows that such plans store.
fn note_write(
    ws: &mut Vec<Written>,
    f: &FrameData,
    v: &ViewData,
    b: u64,
    hs: &[(u64, CachedPositionShape)],
)
    requires
        b < f.buffers@.len() && list_right(old(ws)@) && (v.write_units@.len() == 1
            ==> v.write_units@[0].buffer.0 == b),
    ensures
        list_right(final(ws)@) && keeps_all(old(ws)@, final(ws)@),
        exists|k: int|
            0 <= k < final(ws)@.len() && (#[trigger] final(ws)@[k]).home.alloc
                == f.buffers@[b as int].alloc && has_write(final(ws)@[k], *f, *v, b),
{
    let ghost had = ws@;
    let n = f.buffers.len();
    assert(b < n);
    let home = &f.buffers[b as usize];
    let words = says_by_words(v);
    let shape = if words {
        shape_of(f, v, hs, home.alloc)
    } else {
        None
    };
    proof {
        if v.write_units@.len() == 1 {
            assert(v.write_units@[0].buffer == BufferIx(b));
        }
    }
    let mut k: usize = 0;
    while k < ws.len() && ws[k].home.alloc != home.alloc
        invariant
            k <= ws@.len() && ws@ == had && *home == f.buffers@[b as int] && b < f.buffers@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] had[i]).home.alloc != home.alloc,
        decreases ws@.len() - k,
    {
        k += 1;
    }
    let new = if k < ws.len() {
        let old = ws.remove(k);
        assert(old == had[k as int]);
        assert(old.shapes matches Some(xs) ==> all_agree(xs@)) by {
            reveal(list_right);
        }
        more_said(old, home, words, shape)
    } else {
        first_said(home, words, shape)
    };
    let ghost left = ws@;
    ws.push(new);
    proof {
        assert(ws@.last() == new && new.home.alloc == home.alloc);
        assert(has_write(new, *f, *v, b)) by {
            reveal(has_write);
            if let (Some(ys), Some(w)) = (new.shapes, shape) {
                let j = ys@.index_of(w);
                assert(stores_named_positions(
                    *f,
                    view_by(*v, v.write_units@),
                    BufferIx(b),
                    ys@[j],
                ));
            }
        }
        if k < had.len() {
            assert(left =~= had.remove(k as int));
            lemma_replaced(had, k as int, new);
        } else {
            lemma_put_behind(had, new);
        }
        assert(ws@[ws@.len() - 1] == new);
    }
}

/// The entry `old` with one write more, which says by words where it goes if `words`, stores the
/// rows `shape`, if any, and goes to `home`.
fn more_said(
    old: Written,
    home: &BufferData,
    words: bool,
    shape: Option<CachedPositionShape>,
) -> (r: Written)
    requires
        old.home.alloc == home.alloc && (old.shapes matches Some(xs) ==> all_agree(xs@)) && (
        shape matches Some(w) ==> shapes_agree(w, w)),
    ensures
        says_more(old, r) && (words ==> r.words),
        r.shapes matches Some(ys) ==> r.home == *home && all_agree(ys@) && (shape matches Some(w)
            && ys@.contains(w)),
{
    let one = buffers_equal(&old.home, home);
    let shapes = match (old.shapes, shape) {
        (Some(xs), Some(w)) => if one {
            with_shape(xs, w)
        } else {
            None
        },
        _ => None,
    };
    Written { home: old.home, words: old.words || words, shapes }
}

/// The entry of the first write into an allocation.
fn first_said(home: &BufferData, words: bool, shape: Option<CachedPositionShape>) -> (r: Written)
    requires
        shape matches Some(w) ==> shapes_agree(w, w),
    ensures
        r.home == *home && (words ==> r.words),
        r.shapes matches Some(ys) ==> all_agree(ys@) && (shape matches Some(w) && ys@.contains(w)),
{
    let shapes = match shape {
        Some(w) => with_shape(no_shapes(), w),
        None => None,
    };
    Written {
        home: BufferData { alloc: home.alloc, first: home.first, count: home.count },
        words,
        shapes,
    }
}

/// Entry `k` taken out, and `new`, which says all that it said, put behind the others.
proof fn lemma_replaced(had: Seq<Written>, k: int, new: Written)
    requires
        list_right(had) && 0 <= k < had.len() && says_more(had[k], new) && (new.shapes matches Some(
            ys,
        ) ==> all_agree(ys@)),
    ensures
        list_right(had.remove(k).push(new)) && keeps_all(had, had.remove(k).push(new)),
{
    let l = had.remove(k).push(new);
    let last = l.len() - 1;
    assert(l[last] == new);
    assert forall|x: int| 0 <= x < last implies #[trigger] l[x] == had[if x < k {
        x
    } else {
        x + 1
    }] by {}
    assert(list_right(l)) by {
        reveal(list_right);
    }
    reveal(keeps_all);
    assert forall|i: int| 0 <= i < had.len() implies exists|n: int|
        0 <= n < l.len() && says_more(#[trigger] had[i], #[trigger] l[n]) by {
        if i == k {
            assert(says_more(had[i], l[last]));
        } else {
            let n = if i < k {
                i
            } else {
                i - 1
            };
            assert(l[n] == had[i]);
            lemma_says_itself(had[i]);
            assert(says_more(had[i], l[n]));
        }
    }
}

/// An entry of an allocation that no other is of, put behind the others.
proof fn lemma_put_behind(had: Seq<Written>, new: Written)
    requires
        list_right(had) && (forall|i: int|
            0 <= i < had.len() ==> (#[trigger] had[i]).home.alloc != new.home.alloc) && (
        new.shapes matches Some(ys) ==> all_agree(ys@)),
    ensures
        list_right(had.push(new)) && keeps_all(had, had.push(new)),
{
    let l = had.push(new);
    assert forall|x: int| 0 <= x < had.len() implies #[trigger] l[x] == had[x] by {}
    assert(l[had.len() as int] == new);
    assert(list_right(l)) by {
        reveal(list_right);
    }
    reveal(keeps_all);
    assert forall|i: int| 0 <= i < had.len() implies exists|n: int|
        0 <= n < l.len() && says_more(#[trigger] had[i], #[trigger] l[n]) by {
        lemma_says_itself(had[i]);
        assert(l[i] == had[i]);
    }
}

/// No shape.
fn no_shapes() -> (r: Vec<CachedPositionShape>)
    ensures
        r@.len() == 0 && all_agree(r@),
{
    proof {
        reveal(all_agree);
    }
    Vec::new()
}

/// An entry says all that it says.
proof fn lemma_says_itself(x: Written)
    ensures
        says_more(x, x),
{
    if let Some(xs) = x.shapes {
        assert forall|k: int| 0 <= k < xs@.len() implies xs@.contains(#[trigger] xs@[k]) by {}
    }
}

/// The pieces of rows that proposing plans store, each once and with its allocation. `None`: as in
/// `written_by_proposals`.
fn pieces_kept(d: &DeploymentData, steps: &mut u64) -> (r: Option<
    Vec<(u64, CachedPositionShape)>,
>) {
    let mut hs: Vec<(u64, CachedPositionShape)> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        if proposes_x(d, q, steps) {
            let l = writes_of(d, q, steps)?;
            let mut n: usize = 0;
            while n < l.len()
                invariant
                    q < d.plans@.len() && n <= l@.len() && all_writes(*d, q as int, l@),
                decreases l@.len() - n,
            {
                let w = l[n];
                assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
                    *d,
                    q as int,
                    at_den(l@[n as int]),
                ) < d.plans@[q as int].frame.buffers@.len()) by {
                    reveal(all_writes);
                }
                let f = &d.plans[q].frame;
                if let Some(x) = piece_of(f, &event_x(d, q, (w.0, w.1)).writes[w.2]) {
                    let al = alloc_of(f, buffer_of(d, q, w));
                    if !has_piece(hs.as_slice(), al, &x) {
                        hs.push((al, x));
                    }
                }
                n += 1;
            }
        }
        q += 1;
    }
    Some(hs)
}

/// Whether the list has the piece `x` of the allocation `al`.
fn has_piece(hs: &[(u64, CachedPositionShape)], al: u64, x: &CachedPositionShape) -> (r: bool) {
    let mut n: usize = 0;
    while n < hs.len()
        decreases hs@.len() - n,
    {
        let h = &hs[n].1;
        if hs[n].0 == al && h.page == x.page && h.places == x.places && h.lo == x.lo && h.row
            == x.row {
            return true;
        }
        n += 1;
    }
    false
}

/// `all_noted`: every allocation that a proposing plan writes into. `None`: a unit names a
/// contract, or a write a buffer, that there is not.
pub(crate) fn written_by_proposals(d: &DeploymentData, steps: &mut u64) -> (r: Option<Vec<Written>>)
    ensures
        r matches Some(ws) ==> all_noted(*d, ws@) && list_right(ws@),
{
    let hs = pieces_kept(d, steps)?;
    let mut ws: Vec<Written> = Vec::new();
    let mut q: usize = 0;
    proof {
        reveal(list_right);
    }
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && list_right(ws@),
            forall|p: int, w: (int, int, int, int)|
                0 <= p < q && #[trigger] proposes(*d, p) && #[trigger] is_write(*d, p, w)
                    ==> written_buffer(*d, p, w) < d.plans@[p].frame.buffers@.len() && noted(
                    *d,
                    ws@,
                    p,
                    w,
                ),
        decreases d.plans@.len() - q,
    {
        if proposes_x(d, q, steps) {
            let l = writes_of(d, q, steps)?;
            let p = &d.plans[q];
            let mut n: usize = 0;
            while n < l.len()
                invariant
                    q < d.plans@.len() && *p == d.plans@[q as int] && list_right(ws@) && n
                        <= l@.len() && all_writes(*d, q as int, l@),
                    forall|p: int, w: (int, int, int, int)|
                        0 <= p < q && #[trigger] proposes(*d, p) && #[trigger] is_write(*d, p, w)
                            ==> written_buffer(*d, p, w) < d.plans@[p].frame.buffers@.len()
                            && noted(*d, ws@, p, w),
                    forall|x: int|
                        0 <= x < n ==> noted(*d, ws@, q as int, at_den(#[trigger] l@[x])),
                decreases l@.len() - n,
            {
                let w = l[n];
                assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
                    *d,
                    q as int,
                    at_den(l@[n as int]),
                ) < p.frame.buffers@.len()) by {
                    reveal(all_writes);
                }
                let v = &event_x(d, q, (w.0, w.1)).writes[w.2];
                let b = v.write_units[w.3].buffer.0;
                assert(b == written_buffer(*d, q as int, at_den(l@[n as int])));
                let ghost had = ws@;
                note_write(&mut ws, &p.frame, v, b, hs.as_slice());
                proof {
                    assert forall|p: int, w: (int, int, int, int)|
                        0 <= p < q && #[trigger] proposes(*d, p) && #[trigger] is_write(
                            *d,
                            p,
                            w,
                        ) implies written_buffer(*d, p, w) < d.plans@[p].frame.buffers@.len()
                        && noted(*d, ws@, p, w) by {
                        lemma_still_noted(*d, had, ws@, p, w);
                    }
                    assert forall|x: int| 0 <= x < n + 1 implies noted(
                        *d,
                        ws@,
                        q as int,
                        at_den(#[trigger] l@[x]),
                    ) by {
                        if x < n {
                            lemma_still_noted(*d, had, ws@, q as int, at_den(l@[x]));
                        } else {
                            reveal(noted);
                        }
                    }
                }
                n += 1;
            }
            proof {
                assert forall|w: (int, int, int, int)| #[trigger]
                    is_write(*d, q as int, w) implies written_buffer(*d, q as int, w)
                    < p.frame.buffers@.len() && noted(*d, ws@, q as int, w) by {
                    reveal(all_writes);
                    let x = lemma_write_on_list(*d, q as int, l@, w);
                    assert(noted(*d, ws@, q as int, at_den(l@[x])));
                }
            }
        }
        q += 1;
    }
    proof {
        reveal(all_noted);
    }
    Some(ws)
}

} // verus!
