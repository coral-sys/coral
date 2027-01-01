//! The unit check's rule for a packed output (`packed_out`): a value kept once in `k` places, which
//! a batch token stores where its place ends a block.
//!
//! `out_packed`: output `o` stores one member an item through `packed_out`'s view: a computed
//! value, or a copy of a port with one member an item. The output and its name have the pin that
//! finds the slot's quotient, and the name loads no word. What the core then has, for every
//! argument the frame admits, is what every output's form gives (`out_covered` at the unit's entry,
//! `out_quiet` over the unit).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::counts::*;
use crate::packed_out::*;
use crate::page_out::*;
use crate::paged_read::*;
use crate::unit::*;
use crate::unit_out::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Some event declares that it reads the word `t` of every token.
#[verifier::opaque]
pub open spec fn slots_read(es: Seq<EventData>, items: Linear, t: Word) -> bool {
    exists|j: int, i: int|
        0 <= j < es.len() && 0 <= i < es[j].reads@.len() && #[trigger] slots_view(
            es[j].reads@[i].den(),
            items,
            t,
        )
}

/// The three facts about the slots stand in `pre`. The first says that every slot is at least
/// `-low`.
#[verifier::opaque]
pub open spec fn slots_listed(pre: Seq<AssertData>, x: PackedWriteForm, low: int) -> bool {
    &&& low <= 1 && has_fact(pre, slot_least(x.items, x.t, low))
    &&& has_fact(pre, slot_low(x.items, x.places(), x.t)) && has_fact(
        pre,
        slot_distinct(x.items, x.t),
    )
}

/// Output `o`, of values of `len` elements, is the packed write `p.0`, whose slots are at least
/// `-p.1`, by the facts `pre`, which hold where the unit starts.
#[verifier::opaque]
pub open spec fn out_packed(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    o: int,
    len: u64,
    pre: Seq<AssertData>,
    p: (PackedWriteForm, int),
) -> bool {
    let (c, t, x) = (k.den().outputs[o], b.den().outputs[o], p.0);
    &&& 0 <= o < k.outputs@.len() && o < b.outputs@.len()
    &&& k.items.den().words.len() == 0 && k.items.den().linear == x.items
        && k.outputs@[o].view.den() == x.v
    &&& x.ok() && pages_ok(x.g) && pages_some(x.g, f.params@) && len == x.g.ne
    &&& out_members(k.den(), o) == one() && target_free(t)
    &&& c.pin == pinned(x.pin()) && t.pin == c.pin && c.live == x.live()
    &&& slots_listed(pre, x, p.1) && slots_read(k.events@, x.items, x.t)
    &&& linear_known(x.v.lane, 6, f.params@.len()) && view_fits(f, k.outputs@[o].view) && view_kept(
        f,
        k.events@,
        k.outputs@[o].view,
    )
}

/// Output `o` is some packed write, by the facts `pre`. A unit on several GPUs asks what it needs
/// of a later GPU's slots at that GPU's own event, so its first event's facts are not all that hold
/// where it starts.
#[verifier::opaque]
pub open spec fn out_is_packed(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    o: int,
    len: u64,
    pre: Seq<AssertData>,
) -> bool {
    exists|p: (PackedWriteForm, int)| #[trigger] out_packed(f, k, b, o, len, pre, p)
}

// ---------------------------------------------------------------- Proofs: at the entry
// ---------------------------------------------------------------- Proofs: over the unit
// ---------------------------------------------------------------- Executable: why it is refused
/// Why `check_unit_packed_out` refuses, by name.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_SHAPE: &'static str =
    "a packed output has not the bounds (batch tokens, 1, elements, packed positions of the pool and one, pages, packed positions a page), or not its write unit";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_ONE: &'static str =
    "a packed output keeps a value for each place: that is the paged write's view";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_LIVE: &'static str =
    "a packed output is not live exactly where its token is stored and its place ends a block";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_PIN: &'static str =
    "the pin of a packed output, or of its name, is not the quotient of its slot by the places of a cached position";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_PLACE: &'static str =
    "a packed output's page and cached position are not those of the block that its slot ends";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_NAME: &'static str = "the name of a packed output loads an index word";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_LEAST: &'static str =
    "no fact at the unit's entry says that every slot of a packed output is -1 or more";

/// See `PACKED_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_DECLARED: &'static str =
    "no event declares that it reads the slot of every batch token, which the pin of a packed output loads";

// ---------------------------------------------------------------- Executable
/// The output copies a port that has not exactly one member an item.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PACKED_MEMBERS: &'static str =
    "a packed output copies a port without exactly one member an item";

/// The output stores one member an item.
fn check_one_member(k: &ContractData, o: usize) -> (ok: bool)
    requires
        o < k.outputs@.len(),
    ensures
        ok ==> out_members(k.den(), o as int) == one(),
{
    proof {
        reveal(ContractData::den);
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    }
    match k.outputs[o].source {
        OperandData::Body(_) => true,
        OperandData::Carry { .. } | OperandData::Extended { .. } => false,
        OperandData::Input(p) => {
            if p >= k.inputs.len() as u64 {
                return false;
            }
            let a = &k.inputs[p as usize].members;
            let ok = a.words.is_empty() && check_is_constant_linear(&a.linear, 1);
            proof {
                if ok {
                    assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
                    assert(a.den().words =~= one().words);
                    assert(a.den().linear == one().linear);
                }
            }
            ok
        },
    }
}

/// The page numbers of a packed view, its slot word and its places a cached position.
struct PackedData<'a> {
    /// The page numbers.
    g: PagesData<'a>,
    /// The slot word.
    t: &'a WordData,
    /// Places a cached position.
    k: i64,
}

impl PackedData<'_> {
    /// The form it stands for.
    spec fn form(self, v: View, items: Linear) -> PackedWriteForm {
        PackedWriteForm { v, items, g: self.g.den(), t: self.t.den(), k: self.k as int }
    }
}

/// The numbers of a view that looks packed; a wrong guess is refused by `check_packed_view`.
fn read_packed(v: &ViewData) -> (r: Option<PackedData<'_>>) {
    if v.guards.len() != 6 || v.guards[0].words.len() != 1 || v.guards[3].linear.terms.len() != 1
        || v.bounds.len() != 6 || v.write_units.len() != 1
        || v.write_units[0].offset.linear.terms.len() != 3 || v.write_units[0].width > 16 {
        return None;
    }
    let u = &v.write_units[0].offset.linear;
    let g = PagesData {
        pp: v.bounds[5].constant,
        np: &v.bounds[4],
        ne: v.bounds[2].constant,
        base: u.constant,
        pb: u.terms[0].0,
        rb: u.terms[1].0,
        w: v.write_units[0].width as i64,
    };
    Some(PackedData { g, t: &v.guards[0].words[0].1, k: v.guards[3].linear.terms[0].0 })
}

/// `a` is `c + kz * z + s * t`.
fn slot_term_is(a: &AffineData, c: i64, kz: i64, s: i64, t: &WordData) -> (ok: bool)
    ensures
        ok ==> a.den() == (Affine {
            linear: dims_lin(c as int, seq![(kz as int, 3)]),
            words: seq![(s as int, t.den())],
        }),
{
    if a.words.len() != 1 || a.words[0].0 != s || !word_eq(&a.words[0].1, t) || !dim_term_is(
        &a.linear,
        c,
        kz,
        3,
    ) {
        return false;
    }
    assert(a.den().words =~= seq![(s as int, t.den())]);
    true
}

/// `a` is `c + ts`, over three coordinates, and loads no word.
pub(crate) fn three_terms_are(a: &AffineData, c: i64, ts: [(i64, u64); 3]) -> (ok: bool)
    ensures
        ok ==> a.den() == (Affine {
            linear: dims_lin(
                c as int,
                seq![
                    (ts[0].0 as int, ts[0].1 as nat),
                    (ts[1].0 as int, ts[1].1 as nat),
                    (ts[2].0 as int, ts[2].1 as nat),
                ],
            ),
            words: Seq::empty(),
        }),
{
    let terms: Vec<(i64, VarData)> =
        vec![(ts[0].0, VarData::Dim(ts[0].1)), (ts[1].0, VarData::Dim(ts[1].1)), (ts[2].0, VarData::Dim(ts[2].1))];
    let l = LinearData { constant: c, terms, stride_terms: Vec::new() };
    if !a.words.is_empty() || !linear_eq(&a.linear, &l) {
        return false;
    }
    proof {
        let w = dims_lin(
            c as int,
            seq![
                (ts[0].0 as int, ts[0].1 as nat),
                (ts[1].0 as int, ts[1].1 as nat),
                (ts[2].0 as int, ts[2].1 as nat),
            ],
        );
        assert(l.den().terms =~= w.terms);
        assert(l.den().stride_terms =~= w.stride_terms);
        assert(a.den().words =~= Seq::empty());
    }
    true
}

/// The bounds of a packed view.
fn check_packed_box(v: &ViewData, items: &LinearData, g: &PagesData) -> (ok: bool)
    ensures
        ok ==> v.den().rank == 6 && v.den().bounds == seq![
            items.den(),
            lin_c(1),
            lin_c(g.den().ne),
            cached_positions_up(g.den()),
            g.den().np,
            lin_c(g.den().pp),
        ],
        ok ==> linear_dims_below(g.den().np, 0) && g.den().np.stride_terms.len() == 0
            && linear_dims_below(items.den(), 0) && v.bounds@.len() == 6,
{
    if v.rank != 6 || v.bounds.len() != 6 || !linear_eq(&v.bounds[0], items)
        || !check_is_constant_linear(&v.bounds[1], 1) || !check_is_constant_linear(
        &v.bounds[2],
        g.ne as i128,
    ) || !linear_eq(&v.bounds[4], g.np) || !check_is_constant_linear(&v.bounds[5], g.pp as i128)
        || !g.np.stride_terms.is_empty() || !linear_below(g.np, 0) || !linear_below(items, 0) {
        return false;
    }
    let one = LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(one.den().terms =~= lin_c(1).terms);
        assert(one.den().stride_terms =~= lin_c(1).stride_terms);
    }
    let up = match coral_plan_analysis::page_bound::compute_offset_at_page_bound(&one, g.pp, g.np) {
        Some(up) => up,
        None => return false,
    };
    if !linear_eq(&v.bounds[3], &up) {
        return false;
    }
    proof {
        reveal(ViewData::den);
        assert(v.den().bounds =~= seq![
            items.den(),
            lin_c(1),
            lin_c(g.den().ne),
            cached_positions_up(g.den()),
            g.den().np,
            lin_c(g.den().pp),
        ]);
    }
    true
}

/// The write unit of a packed view, and its cell.
fn check_packed_unit(v: &ViewData, g: &PagesData) -> (ok: bool)
    ensures
        ok ==> {
            let (d, n) = (v.den(), g.den());
            &&& d.write_units.len() == 1 && d.write_units[0].dtype.width == n.w && d.cells
                == d.write_units
            &&& d.write_units[0].offset == (Affine {
                linear: dims_lin(n.base, seq![(n.pb, 4), (n.rb, 5), (n.w, 2)]),
                words: Seq::empty(),
            })
        },
{
    if v.write_units.len() != 1 || v.cells.len() != 1 || g.w < 0 {
        return false;
    }
    let (u, c) = (&v.write_units[0], &v.cells[0]);
    let ts = [(g.pb, 4u64), (g.rb, 5u64), (g.w, 2u64)];
    if u.width != g.w as u64 || c.width != u.width || c.buffer.0 != u.buffer.0 || !three_terms_are(
        &u.offset,
        g.base,
        ts,
    ) || !three_terms_are(&c.offset, g.base, ts) {
        return false;
    }
    proof {
        reveal(ViewData::den);
        assert(v.den().write_units[0] == u.den() && v.den().cells[0] == c.den());
        assert(v.den().cells =~= v.den().write_units);
    }
    true
}

/// `PackedWriteForm::ok`, or why not.
fn check_packed_view(v: &ViewData, items: &LinearData, x: &PackedData) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> x.form(v.den(), items.den()).ok() && 2 <= x.k,
{
    let (g, t, k) = (&x.g, x.t, x.k);
    if k < 2 {
        return Err(PACKED_ONE);
    }
    if g.pp <= 0 || !check_packed_box(v, items, g) || !check_packed_unit(v, g) || v.guards.len()
        != 6 || !linear_below(&t.index, 1) {
        return Err(PACKED_SHAPE);
    }
    if !one_word_is(&v.guards[0], 0, 1, t) || !slot_term_is(&v.guards[1], 1, -k, 1, t) {
        return Err(PACKED_LIVE);
    }
    if !slot_term_is(&v.guards[2], k, -k, 1, t) || !slot_term_is(&v.guards[3], -1, k, -1, t) {
        return Err(PACKED_PIN);
    }
    if !three_terms_are(&v.guards[4], 1, [(g.pp, 4), (1, 5), (-1, 3)]) || !three_terms_are(
        &v.guards[5],
        -1,
        [(1, 3), (-g.pp, 4), (-1, 5)],
    ) {
        return Err(PACKED_PLACE);
    }
    proof {
        let p = x.form(v.den(), items.den());
        reveal(PackedWriteForm::ok);
        reveal(ViewData::den);
        assert forall|j: int| 0 <= j < 6 implies #[trigger] v.den().guards[j] == p.guards()[j] by {
            assert(v.den().guards[j] == v.guards@[j].den());
            assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4 || j == 5);
        }
        assert(v.den().guards =~= p.guards());
    }
    Ok(())
}

/// The pin is the view's guards 2 and 3, over its fourth bound.
fn check_packed_pin(p: &Option<PinData>, v: &ViewData, Ghost(x): Ghost<PackedWriteForm>) -> (ok:
    bool)
    requires
        x.ok() && x.v == v.den(),
    ensures
        ok ==> (p matches Some(c) && c.den() == x.pin()),
{
    let c = match p {
        Some(c) => c,
        None => return false,
    };
    if v.guards.len() != 6 || v.bounds.len() != 6 || c.guards.len() != 2 || !affine_eq(
        &c.guards[0],
        &v.guards[2],
    ) || !affine_eq(&c.guards[1], &v.guards[3]) || !linear_eq(&c.count, &v.bounds[3]) {
        return false;
    }
    proof {
        reveal(ViewData::den);
        reveal(PackedWriteForm::ok);
        assert(v.den().guards[2] == v.guards@[2].den() && v.den().guards[3] == v.guards@[3].den()
            && v.den().bounds[3] == v.bounds@[3].den());
        assert(c.den().guards =~= x.pin().guards);
    }
    true
}

/// Every slot is at least `-low`, for the number returned: a fact says so, of the tokens `items`
/// and the word `t`.
fn find_slot_lower_bound(
    pre: &Vec<AssertData>,
    items: &LinearData,
    t: &WordData,
    steps: &mut u64,
) -> (r: Option<i64>)
    ensures
        r matches Some(low) ==> low <= 1 && has_fact(
            pre@,
            slot_least(items.den(), t.den(), low as int),
        ),
{
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::AllHold { rank, bounds, guards, conclusion } = &pre[i] {
            let low = conclusion.linear.constant;
            if *rank == 1 && bounds.len() == 1 && guards.is_empty() && low <= 1 && linear_eq(
                &bounds[0],
                items,
            ) && one_word_is(conclusion, low as i128, 1, t) {
                proof {
                    reveal(AssertData::den);
                    assert(linears_den(bounds@) =~= seq![items.den()]);
                    assert(affines_den(guards@) =~= Seq::empty());
                    assert(pre@[i as int].den() == slot_least(items.den(), t.den(), low as int));
                    reveal(has_fact);
                }
                return Some(low);
            }
        }
        i += 1;
    }
    None
}

/// The three facts about the slots, or which is not there, and the number of the first.
fn find_slot_facts(
    pre: &Vec<AssertData>,
    items: &LinearData,
    x: &PackedData,
    v: Ghost<View>,
    steps: &mut u64,
) -> (r: Result<i64, &'static str>)
    ensures
        r matches Ok(low) ==> slots_listed(pre@, x.form(v@, items.den()), low as int),
{
    let low = match find_slot_lower_bound(pre, items, x.t, steps) {
        Some(low) => low,
        None => return Err(PACKED_LEAST),
    };
    let pp = match x.k.checked_mul(x.g.pp) {
        Some(pp) => pp,
        None => return Err(SLOT_RANGE),
    };
    let places = PagesData {
        pp,
        np: x.g.np,
        ne: x.g.ne,
        base: x.g.base,
        pb: x.g.pb,
        rb: x.g.rb,
        w: x.g.w,
    };
    check_slot_facts(pre, items, &places, x.t, steps)?;
    proof {
        assert(places.den() == x.form(v@, items.den()).places());
        reveal(slots_listed);
    }
    Ok(low)
}

/// `slots_view`, decided.
fn check_slots_view(w: &ViewData, items: &LinearData, t: &WordData) -> (ok: bool)
    ensures
        ok ==> slots_view(w.den(), items.den(), t.den()),
{
    let b = kind_width(&t.kind) as i64;
    if w.rank != 3 || w.bounds.len() != 3 || !w.guards.is_empty() || w.cells.len() != 1
        || !linear_eq(&w.bounds[0], items) || !check_is_constant_linear(&w.bounds[1], 1)
        || !check_is_constant_linear(&w.bounds[2], 1) {
        return false;
    }
    let (c, at) = (&w.cells[0], t.index.constant);
    let first = match at.checked_mul(b) {
        Some(first) => first,
        None => return false,
    };
    if c.buffer.0 != t.buffer.0 || c.width != b as u64 || !c.offset.words.is_empty()
        || !dim_term_is(&t.index, at, 1, 0) || !dim_term_is(&c.offset.linear, first, b, 0) {
        return false;
    }
    proof {
        reveal(slots_view);
        reveal(ViewData::den);
        vstd::arithmetic::mul::lemma_mul_is_commutative(b as int, at as int);
        assert(w.den().bounds =~= seq![items.den(), lin_c(1), lin_c(1)]);
        assert(w.den().cells[0] == c.den());
        assert(c.offset.den().words =~= Seq::empty());
    }
    true
}

/// `slots_read`, decided.
fn check_slots_read(es: &Vec<EventData>, items: &LinearData, t: &WordData, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> slots_read(es@, items.den(), t.den()),
{
    let mut j: usize = 0;
    while j < es.len()
        decreases es@.len() - j,
    {
        let vs = &es[j].reads;
        let mut i: usize = 0;
        while i < vs.len()
            invariant
                j < es@.len(),
                *vs == es@[j as int].reads,
            decreases vs@.len() - i,
        {
            *steps = steps.saturating_add(1);
            if check_slots_view(&vs[i], items, t) {
                proof {
                    reveal(slots_read);
                    assert(slots_view(es@[j as int].reads@[i as int].den(), items.den(), t.den()));
                }
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// The view, its numbers and what the output and its name say with them, or why not.
fn check_packed_shape(
    items: &AffineData,
    o: &OutputData,
    t: &TargetData,
    len: u64,
    x: &PackedData,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> {
            let p = x.form(o.view.den(), items.den().linear);
            &&& items.den().words.len() == 0 && p.ok() && pages_ok(p.g) && len == p.g.ne
            &&& o.den().pin == pinned(p.pin()) && t.den().pin == o.den().pin && o.den().live
                == p.live() && target_free(t.den())
        },
{
    let v = &o.view;
    if !items.words.is_empty() {
        return Err(COUNT);
    }
    check_packed_view(v, &items.linear, x)?;
    if !check_pages_ok(&x.g) {
        return Err(ROOM);
    }
    if x.g.ne as u64 != len {
        return Err(LENGTH);
    }
    let ghost p = x.form(v.den(), items.den().linear);
    if o.live.len() != 2 || !one_word_is(&o.live[0], 0, 1, x.t) || !slot_term_is(
        &o.live[1],
        1,
        -x.k,
        1,
        x.t,
    ) {
        return Err(PACKED_LIVE);
    }
    if !check_packed_pin(&o.pin, v, Ghost(p)) || !check_packed_pin(&t.pin, v, Ghost(p)) {
        return Err(PACKED_PIN);
    }
    if !t.group.words.is_empty() || !t.index.words.is_empty() || !t.element.words.is_empty() {
        return Err(PACKED_NAME);
    }
    proof {
        assert(o.den().live =~= p.live());
        lemma_pinned(p.pin());
        lemma_pin_same(o.den().pin, pinned(p.pin()));
        lemma_pin_same(t.den().pin, pinned(p.pin()));
    }
    Ok(())
}

/// **The check** of output `o`, whose values have `len` elements, as a value kept once in `k`
/// places, by the facts `pre`.
pub fn check_unit_packed_out(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    o: usize,
    len: u64,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        o < k.outputs@.len() && o < b.outputs@.len(),
    ensures
        r is Ok ==> out_is_packed(*f, *k, *b, o as int, len, pre@),
{
    let (y, t) = (&k.outputs[o], &b.outputs[o]);
    let v = &y.view;
    let x = match read_packed(v) {
        Some(x) => x,
        None => return Err(PACKED_SHAPE),
    };
    if !check_one_member(k, o) {
        return Err(PACKED_MEMBERS);
    }
    check_packed_shape(&k.items, y, t, len, &x)?;
    if !check_pages_some(&x.g, &f.params) {
        return Err(NO_PAGE);
    }
    let low = find_slot_facts(pre, &k.items.linear, &x, Ghost(v.den()), steps)?;
    if !check_slots_read(&k.events, &k.items.linear, x.t, steps) {
        return Err(PACKED_DECLARED);
    }
    if !check_linear_known(&v.lane, 6, f.params.len() as u64) {
        return Err(LANE);
    }
    if !check_view_fits(f, v, steps) {
        return Err(LEAVES);
    }
    let mut seen = WritesSeen::new();
    if !check_view_kept(f, &k.events, v, &mut seen, steps) {
        return Err(TABLE);
    }
    proof {
        let p = (x.form(v.den(), k.items.den().linear), low as int);
        assert(k.den().outputs[o as int] == y.den() && b.den().outputs[o as int] == t.den()) by {
            reveal(ContractData::den);
        }
        assert(v.den().lane == v.lane.den()) by {
            reveal(ViewData::den);
        }
        assert(out_packed(*f, *k, *b, o as int, len, pre@, p)) by {
            reveal(out_packed);
        }
        reveal(out_is_packed);
    }
    Ok(())
}

} // verus!
