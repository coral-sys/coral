//! Rule::ReachingDefs, value half: a read covered by pieces (`reach_values::parts_found`), checked
//! from the plan's `ProofHint::Pieces` row.
//!
//! A read with no verbatim source (a KV window over the earlier rows and this step's rows; a weight
//! read through the load step's fact; the rows that a gather brought from several GPUs) names one
//! piece over the whole read, or several, which guards cut off one after the other: the first piece
//! is where the first guard `g` is `>= 0`, and the others share the rest, where `-g - 1 >= 0`, in
//! the same way. A guard has no stride, and may read index words. Each piece names its source (an
//! entry fact or an earlier output) and a reindex certificate. The check reads the source's
//! `Stores`, checks that every unit between the source and the reader misses it (as for a verbatim
//! source), and checks the certificate (`reach_reindex::check_reindex`): the slice is the source's
//! `Stores` read through a substitution. Then `lemma_reindex_trans` gives `trans_ok` and
//! `lemma_plain_carry` the source carry, at every argument the frame admits.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(clippy::question_mark, reason = "Verus reads the explicit match")]
#![allow(
    clippy::manual_map,
    reason = "the explicit match is what the proof reads; Option::map takes a closure Verus does not specify"
)]
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
use crate::own_name_end::check_name_link;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use crate::reach_lin::sig_den;
use crate::reach_reindex::*;
use crate::reach_values::*;
use crate::reindex_gather::*;
use crate::reindex_gather_x::*;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_analysis::table_words::*;
pub use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_linears};
pub use coral_plan_analysis::table_words::copy_linear;
use crate::fact_spans::*;
use crate::values_facts::*;
use crate::words_live::*;
use crate::values_disjoint::*;
use crate::values_index::*;
use crate::values_case_split::check_case_split;
use crate::values_src::*;
use crate::values_of_group::{check_group_pieces, ends_at_group};
use crate::values_in_window::check_window_read_pieces;
use crate::values_in_window::old_rows::{check_old_rows_read, ends_before_step};
use crate::same_step_kv_read_check::*;
use crate::given_facts::check_given_facts;
use crate::values_word_coord::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::read_places::name_fits;
use crate::values_given::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Causes
/// A piece names an entry fact that is no `Stores`, an entry past the list, or an output of a unit
/// at or after the reader (values: the piece).
pub const CAUSE_PIECE_NO_SOURCE: &'static str =
    "a piece names no entry Stores fact or earlier output";

/// A slice that reads index words has guards whose words no carried fact is shown to hold over the
/// slice's box (values: the piece).
pub const CAUSE_GUARDS_NOT_LIVE: &'static str =
    "a slice that reads words needs its guards' words held by a carried fact";

/// The plan's pieces rows are not in strictly increasing (unit, port) order, exit facts last
/// (values: the first row out of order).
pub const CAUSE_PIECE_ORDER: &'static str =
    "a plan's pieces rows are not in strictly increasing (unit, port) order, exit facts last";

/// A new-row piece (a second piece with no reindex) whose read, source or carried facts are not the
/// served forms (`same_step_kv_read_check::check_same_step_kv_read`). Values: the piece.
pub const CAUSE_NEW_ROWS_FORM: &'static str =
    "a new-row piece's read, source or carried facts are not the served forms";

/// A new-row piece whose link (the record's names for a token, by row and by position) the names
/// rule does not show. Values: the piece.
pub const CAUSE_LINK_UNSHOWN: &'static str =
    "a new-row piece's name link is not shown by the names rule";

/// The pieces row has not one guard fewer than pieces, or a guard has a stride or a complement that
/// does not fit (values: the piece count).
pub const CAUSE_PIECE_SHAPE: &'static str =
    "a pieces row needs one guard fewer than pieces, each stride-free";

// ---------------------------------------------------------------- What the check gives
/// `a`, read before unit `c` of plan `q`, is covered by pieces at every argument the frame admits:
/// cut off one after the other, or two of which the second is read through a name link.
#[verifier::opaque]
pub open spec fn pieces_found(dd: Deployment, q: nat, c: int, a: MemAssert) -> bool {
    forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> {
            ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
                parts_found(dd, q, args, c, a, gs, ps)
            ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
                two_named(dd, q, args, c, a, gl, ps)
        }
}

/// `a`, read before unit `c` of plan `q`, is covered by pieces cut off one after the other, at
/// every argument the frame admits.
#[verifier::opaque]
pub open spec fn parts_everywhere(dd: Deployment, q: nat, c: int, a: MemAssert) -> bool {
    forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(dd, q, args, c, a, gs, ps)
}

/// The slice `a1` has a piece that holds for the names that obey link `l`, at every argument the
/// frame admits, and the names rule shows `l` (given the integer half).
#[verifier::opaque]
pub open spec fn named_found(dd: Deployment, q: nat, c: int, a1: MemAssert, l: NameLink) -> bool {
    &&& (reaching_defs_int_ok(dd) ==> crate::reach_values::links_ok(dd, q, c, l))
    &&& forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> exists|p: ValPiece| #[trigger]
            src_carry(dd, q, args, c, p.2, p.0, p.1) && trans_named_ok(args, p.2, a1, p.1, c, l)
}

/// One piece found: the slice `a2` of a read before unit `c` has a piece at every argument the
/// frame admits.
#[verifier::opaque]
pub open spec fn piece_found(dd: Deployment, q: nat, c: int, a2: MemAssert) -> bool {
    forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> exists|pc: ValPiece| #[trigger] piece_ok(dd, q, args, c, a2, pc)
}

/// The slice `a2` of a read before unit `c` has a piece whose source is an entry fact, at every
/// argument the frame admits.
#[verifier::opaque]
pub open spec fn entry_piece_found(dd: Deployment, q: nat, c: int, a2: MemAssert) -> bool {
    forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> exists|pc: ValPiece| #[trigger]
            piece_ok(dd, q, args, c, a2, pc) && pc.0 is Entry
}

/// A read under check: plan `q`, before unit `c`, at `at` (a unit's port, or with `None` an exit
/// fact's index).
pub struct ReadAt<'a> {
    /// The plan.
    pub q: usize,
    /// The reading unit (the unit count for an exit fact).
    pub c: usize,
    /// The reading unit and port, or `None` and the exit fact's index.
    pub at: (Option<usize>, usize),
    /// The derived graph's nodes, which the check of a name link reads
    /// (`own_name_end::check_name_link`).
    pub ns: &'a NodesData,
    /// How long each carried fact stays as it was (`fact_spans`).
    pub spans: &'a FactSpans,
}

// ---------------------------------------------------------------- Copies of plan data
/// Counts a view's data (bounds, guards, cells and terms): the copies and the reindex check are
/// linear in it.
pub(crate) fn count_view(steps: &mut u64, v: &ViewData) {
    count(steps, v.bounds.len() as u64);
    count(steps, v.guards.len() as u64);
    count(steps, v.cells.len() as u64);
    count(steps, v.write_units.len() as u64);
    count(steps, v.lane.terms.len() as u64);
    count(steps, 1);
}

/// A copy of the cells.
pub fn copy_cells(s: &Vec<CellData>) -> (r: Vec<CellData>)
    ensures
        cells_den(r@) == cells_den(s@),
{
    let mut r: Vec<CellData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        r.push(
            CellData { buffer: s[i].buffer, offset: copy_affine(&s[i].offset), width: s[i].width },
        );
        i += 1;
    }
    proof {
        assert(cells_den(r@) =~= cells_den(s@));
    }
    r
}

/// The read's view with one more guard `g` (or, with `None`, the read's view itself).
pub(crate) fn slice_view(v: &ViewData, g: Option<&AffineData>) -> (r: ViewData)
    ensures
        r.den() == (match g {
            Some(g) => View { guards: v.den().guards.push(g.den()), ..v.den() },
            None => v.den(),
        }),
{
    let mut guards = copy_affines(&v.guards);
    if let Some(g) = g {
        guards.push(copy_affine(g));
    }
    let r = ViewData {
        rank: v.rank,
        bounds: copy_linears(&v.bounds),
        guards,
        cells: copy_cells(&v.cells),
        write_units: copy_cells(&v.write_units),
        codec: v.codec,
        lane: copy_linear(&v.lane),
    };
    proof {
        reveal(ViewData::den);
        match g {
            Some(gg) => {
                assert(affines_den(r.guards@) =~= affines_den(v.guards@).push(gg.den()));
            },
            None => {},
        }
    }
    r
}

/// The complement `-g - 1` of a stride-free guard (its word terms negated too), when its
/// coefficients fit.
pub(crate) fn neg1_x(g: &AffineData) -> (r: Option<AffineData>)
    ensures
        r matches Some(n) ==> g.linear.stride_terms@.len() == 0 && n.den() == neg1(g.den()),
{
    if g.linear.stride_terms.len() != 0 {
        return None;
    }
    if g.linear.constant == i64::MIN {
        return None;
    }
    let c = -g.linear.constant - 1;
    let ts = &g.linear.terms;
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            terms@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] terms@[k]).0 as int == -(ts@[k].0 as int)
                    && terms@[k].1.den() == ts@[k].1.den(),
        decreases ts@.len() - i,
    {
        if ts[i].0 == i64::MIN {
            return None;
        }
        let k = -ts[i].0;
        terms.push((k, copy_var(&ts[i].1)));
        i += 1;
    }
    let ws = &g.words;
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut j: usize = 0;
    while j < ws.len()
        invariant
            j <= ws@.len(),
            words@.len() == j,
            forall|k: int|
                0 <= k < j ==> (#[trigger] words@[k]).0 as int == -(ws@[k].0 as int)
                    && words@[k].1.den() == ws@[k].1.den(),
        decreases ws@.len() - j,
    {
        if ws[j].0 == i64::MIN {
            return None;
        }
        let w = &ws[j].1;
        words.push(
            (-ws[j].0, WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind }),
        );
        j += 1;
    }
    let n = AffineData {
        linear: LinearData { constant: c, terms, stride_terms: Vec::new() },
        words,
    };
    proof {
        reveal(neg1);
        let gd = g.den();
        assert(n.den().linear.terms =~= gd.linear.terms.map_values(|t: (int, Var)| (-t.0, t.1)));
        assert(n.den().linear.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        assert(n.den().words =~= gd.words.map_values(|w: (int, Word)| (-w.0, w.1)));
    }
    Some(n)
}

/// The refusal of rule ReachingDefs at a read (a unit's port, or with `unit` `None` an exit fact).
pub(crate) fn refuse_piece(
    q: usize,
    at: (Option<usize>, usize),
    cause: &'static str,
    values: Vec<i64>,
) -> (r: Refusal) {
    let unit = match at.0 {
        Some(u) => Some(UnitIx(u as u64)),
        None => None,
    };
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit,
            contract: None,
            buffer: None,
            port: Some(at.1 as u64),
            node: None,
        },
        values,
    }
}

// ---------------------------------------------------------------- Lemmas
/// The frame's arguments are the reindex check's (`args_frame`).
proof fn lemma_args_frame(d: DeploymentData, q: nat, args: Args)
    requires
        q < d.plans@.len(),
        args_ok(d.den(), q, args),
    ensures
        args_frame(args, d.plans@[q as int].frame.den()),
{
    lemma_plan_den(d, q);
    reveal(args_frame);
}

/// A slice with one more guard is the core's `restrict`.
pub(crate) proof fn lemma_restrict(v: ViewData, t: TargetData, g: AffineData, va: ViewData)
    requires
        va.den() == (View { guards: v.den().guards.push(g.den()), ..v.den() }),
    ensures
        restrict(stores_den(v, t), g.den()) == stores_den(va, t),
{
    reveal(restrict);
    reveal(stores_den);
}

/// The last part: one piece for all that is left.
proof fn lemma_last_part(dd: Deployment, q: nat, c: int, a: MemAssert)
    requires
        a is Stores,
        piece_found(dd, q, c, a),
    ensures
        parts_everywhere(dd, q, c, a),
{
    reveal(piece_found);
    reveal(parts_everywhere);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|
        gs: Seq<Affine>,
        ps: Seq<ValPiece>,
    | #[trigger]
        parts_found(dd, q, args, c, a, gs, ps) by {
        let p = choose|p: ValPiece| #[trigger] piece_ok(dd, q, args, c, a, p);
        lemma_whole_part(dd, q, args, c, a, p);
    }
}

/// A part that the stride-free guard `g` cuts off, and the parts of the rest, are the parts of the
/// whole.
proof fn lemma_cut_part(dd: Deployment, q: nat, c: int, a: MemAssert, g: Affine)
    requires
        a is Stores,
        g.linear.stride_terms.len() == 0,
        piece_found(dd, q, c, restrict(a, g)),
        parts_everywhere(dd, q, c, restrict(a, neg1(g))),
    ensures
        parts_everywhere(dd, q, c, a),
{
    reveal(piece_found);
    reveal(parts_everywhere);
    let rest = restrict(a, neg1(g));
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|
        gs: Seq<Affine>,
        ps: Seq<ValPiece>,
    | #[trigger]
        parts_found(dd, q, args, c, a, gs, ps) by {
        let p = choose|p: ValPiece| #[trigger] piece_ok(dd, q, args, c, restrict(a, g), p);
        let (gs, ps) = choose|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(dd, q, args, c, rest, gs, ps);
        lemma_cut_off(dd, q, args, c, a, (g, p), (gs, ps));
    }
}

/// Parts at every argument are pieces.
proof fn lemma_parts_pieces(dd: Deployment, q: nat, c: int, a: MemAssert)
    requires
        parts_everywhere(dd, q, c, a),
    ensures
        pieces_found(dd, q, c, a),
{
    reveal(parts_everywhere);
    reveal(pieces_found);
}

/// A plain piece on `g`'s side and a named piece on the other side give the whole `Stores`.
pub(crate) proof fn lemma_two_named_pieces(
    dd: Deployment,
    q: nat,
    c: int,
    a: MemAssert,
    gl: (Affine, NameLink),
    a0: MemAssert,
)
    requires
        a is Stores,
        gl.0.linear.stride_terms.len() == 0,
        a0 == restrict(a, gl.0),
        piece_found(dd, q, c, a0),
        named_found(dd, q, c, restrict(a, neg1(gl.0)), gl.1),
    ensures
        pieces_found(dd, q, c, a),
{
    reveal(piece_found);
    reveal(named_found);
    reveal(pieces_found);
    reveal(two_named);
    let (g, l) = gl;
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|
        gl2: (Affine, NameLink),
        ps: (ValPiece, ValPiece),
    | #[trigger]
        two_named(dd, q, args, c, a, gl2, ps) by {
        let p0 = choose|p: ValPiece| #[trigger] piece_ok(dd, q, args, c, a0, p);
        let p1 = choose|p: ValPiece| #[trigger]
            src_carry(dd, q, args, c, p.2, p.0, p.1) && trans_named_ok(
                args,
                p.2,
                restrict(a, neg1(g)),
                p.1,
                c,
                l,
            );
        assert(two_named(dd, q, args, c, a, gl, (p0, p1)));
    }
}

// ---------------------------------------------------------------- One piece, checked
/// The source a piece names: its `Stores`, the first unit after it, and (ghost) the core's source.
fn piece_source<'a>(d: &'a DeploymentData, q: usize, c: usize, src: &ValSrcData) -> (r: Option<
    (&'a ViewData, &'a TargetData, usize, Ghost<ValSrc>),
>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((vb, tb, lo, s)) ==> {
            &&& val_src_ok(d.den(), q as nat, c as int, stores_den(*vb, *tb), s@)
            &&& src_lo(s@) == lo as int
            &&& lo <= c
            &&& *src is Entry ==> s@ is Entry
        },
{
    match src {
        ValSrcData::Entry(x) => {
            let p = &d.plans[q];
            if *x >= p.entry.len() as u64 {
                return None;
            }
            match &p.entry[*x as usize] {
                AssertData::Stores { view, target } => {
                    proof {
                        reveal(AssertData::den);
                        reveal(stores_den);
                        reveal(src_lo);
                        lemma_entry_src(*d, q as nat, *x as nat, c as int, (*view, *target));
                    }
                    Some((view, target, 0, Ghost(ValSrc::Entry(*x as nat))))
                },
                _ => None,
            }
        },
        ValSrcData::Out { unit, output } => {
            if unit.0 >= c as u64 {
                return None;
            }
            let u2 = unit.0 as usize;
            let k = contract_at(d, q, u2);
            let b = &d.plans[q].units[u2].binding;
            if *output >= k.outputs.len() as u64 || *output >= b.outputs.len() as u64 {
                return None;
            }
            let o = *output as usize;
            proof {
                reveal(stores_den);
                reveal(src_lo);
                lemma_out_src(
                    *d,
                    q as nat,
                    u2 as nat,
                    o as nat,
                    c as int,
                    (k.outputs@[o as int].view, b.outputs@[o as int]),
                );
            }
            Some(
                (
                    &k.outputs[o].view,
                    &b.outputs[o],
                    u2 + 1,
                    Ghost(ValSrc::Out(u2 as nat, o as nat)),
                ),
            )
        },
    }
}

/// The view loads an index word: in a guard, or in a cell's offset.
fn view_loads_word(v: &ViewData) -> (r: bool) {
    if cells_load_word(&v.cells) {
        return true;
    }
    let mut g: usize = 0;
    while g < v.guards.len()
        decreases v.guards@.len() - g,
    {
        if v.guards[g].words.len() != 0 {
            return true;
        }
        g += 1;
    }
    false
}

/// The carried facts make every guard of the slice evaluate over its box
/// (`reindex_words::guards_live`): each guard word of the slice is a word of a carried fact at a
/// point of that fact's box (`words_live::check_guards_live`).
fn check_all_guards_live(
    d: &DeploymentData,
    q: usize,
    c: usize,
    va: &ViewData,
    live: &Vec<FactInstanceData>,
    facts: &Vec<AssertData>,
    fs: Ghost<Seq<(MemAssert, IntFactSource)>>,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        asserts_den(facts@) == facts_of(fs@),
        all_live(fs@, c as int),
    ensures
        r ==> forall|args: Args| #[trigger]
            args_ok(d.den(), q as nat, args) ==> guards_live(args, va.den(), fs@, c as int),
{
    if !check_guards_live(va, facts, live, &d.plans[q].frame) {
        return false;
    }
    proof {
        reveal(all_live);
        assert forall|args: Args| #[trigger] args_ok(d.den(), q as nat, args) implies guards_live(
            args,
            va.den(),
            fs@,
            c as int,
        ) by {
            lemma_args_frame(*d, q as nat, args);
            lemma_guards_live(args, va.den(), fs@, c as int);
        }
    }
    true
}

/// A source, its quiet span, its carried facts and the transfer give one piece at every argument.
proof fn lemma_piece_found(
    dd: Deployment,
    q: nat,
    c: int,
    s: ValSrc,
    fs: Seq<(MemAssert, IntFactSource)>,
    ab: (MemAssert, MemAssert),
    given: bool,
)
    requires
        val_src_ok(dd, q, c, ab.1, s),
        forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> (if given {
                vals_quiet_given(dd, q, args, src_lo(s), c, ab.1, fs)
            } else {
                vals_quiet(dd, q, args, src_lo(s), c, ab.1)
            }) && facts_quiet(dd, q, args, c, fs) && trans_ok(args, ab.1, ab.0, fs, c),
    ensures
        piece_found(dd, q, c, ab.0),
        s is Entry ==> entry_piece_found(dd, q, c, ab.0),
{
    let (a2, b) = ab;
    reveal(piece_found);
    reveal(entry_piece_found);
    reveal(piece_ok);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|p: ValPiece|
     #[trigger]
        piece_ok(dd, q, args, c, a2, p) && p.0 == s by {
        if given {
            reveal(src_carry);
        } else {
            lemma_carry_facts(dd, q, args, c, b, s, fs);
        }
        let p: ValPiece = (s, fs, b);
        assert(piece_ok(dd, q, args, c, a2, p));
    }
}

/// A word-free certificate gives the transfer at every argument, with any carried facts.
proof fn lemma_trans_plain(
    d: DeploymentData,
    q: nat,
    c: int,
    ab: (MemAssert, MemAssert),
    sig: Seq<Linear>,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        q < d.plans@.len(),
        forall|args: Args| #[trigger]
            args_frame(args, d.plans@[q as int].frame.den()) ==> reindex_ok(args, ab.0, ab.1, sig),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> trans_ok(args, ab.1, ab.0, fs, c),
{
    assert forall|args: Args| #[trigger] args_ok(d.den(), q, args) implies trans_ok(
        args,
        ab.1,
        ab.0,
        fs,
        c,
    ) by {
        lemma_args_frame(d, q, args);
        lemma_reindex_trans(args, ab.0, ab.1, sig, fs, c);
    }
}

/// `b` with the carried facts gives `a2` at every argument the plan admits.
#[verifier::opaque]
spec fn trans_all(
    d: DeploymentData,
    q: nat,
    ab: (MemAssert, MemAssert),
    fs: Seq<(MemAssert, IntFactSource)>,
    c: int,
) -> bool {
    forall|args: Args| #[trigger] args_ok(d.den(), q, args) ==> trans_ok(args, ab.1, ab.0, fs, c)
}

/// A transfer at every argument that fits the plan's frame is one at every argument the plan
/// admits.
proof fn lemma_trans_framed(
    d: DeploymentData,
    q: nat,
    ab: (MemAssert, MemAssert),
    fs: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        q < d.plans@.len(),
        forall|args: Args| #[trigger]
            args_frame(args, d.plans@[q as int].frame.den()) ==> trans_ok(args, ab.1, ab.0, fs, c),
    ensures
        trans_all(d, q, ab, fs, c),
{
    reveal(trans_all);
    assert forall|args: Args| #[trigger] args_ok(d.den(), q, args) implies trans_ok(
        args,
        ab.1,
        ab.0,
        fs,
        c,
    ) by {
        lemma_args_frame(d, q, args);
    }
}

/// A gather certificate whose slice guards the carried facts keep defined gives the transfer at
/// every argument.
proof fn lemma_trans_gather(
    d: DeploymentData,
    q: nat,
    c: int,
    w: GatherReindex,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        q < d.plans@.len(),
        gather_wf(w),
        gather_out(d.plans@[q as int].frame.den(), w),
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> guards_live(args, w.slice_view, fs, c),
        w.facts == facts_of(fs),
        all_live(fs, c),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> trans_ok(
                args,
                MemAssert::Stores { view: w.source_view, target: w.source_target },
                MemAssert::Stores { view: w.slice_view, target: w.slice_target },
                fs,
                c,
            ),
{
    assert forall|args: Args| #[trigger] args_ok(d.den(), q, args) implies trans_ok(
        args,
        MemAssert::Stores { view: w.source_view, target: w.source_target },
        MemAssert::Stores { view: w.slice_view, target: w.slice_target },
        fs,
        c,
    ) by {
        lemma_args_frame(d, q, args);
        reveal(gather_out);
        reveal(all_live);
        assert(w.facts.len() == fs.len());
        assert forall|k: int| 0 <= k < fs.len() implies w.facts[k] == fs[k].0
            && #[trigger] fact_live_at(fs[k].1, c) by {}
        lemma_gather_trans(args, w, fs, c);
    }
}

/// A word certificate whose slice guards the carried facts keep defined gives the transfer at every
/// argument.
proof fn lemma_trans_words(
    d: DeploymentData,
    q: nat,
    c: int,
    w: WordReindex,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        q < d.plans@.len(),
        words_wf(w),
        forall|args: Args| #[trigger]
            args_frame(args, d.plans@[q as int].frame.den()) ==> params_known(args, w.param_count)
                && reindex_ok(
                args,
                MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
                MemAssert::Stores { view: w.primed_source(), target: w.primed_source_target() },
                w.primed_substitution(),
            ),
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> guards_live(args, w.slice_view, fs, c),
        forall|args: Args| #[trigger]
            args_frame(args, d.plans@[q as int].frame.den()) ==> atoms_bounded(args, w),
        w.facts == facts_of(fs),
        all_live(fs, c),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> trans_ok(
                args,
                MemAssert::Stores { view: w.source_view, target: w.source_target },
                MemAssert::Stores { view: w.slice_view, target: w.slice_target },
                fs,
                c,
            ),
{
    assert forall|args: Args| #[trigger] args_ok(d.den(), q, args) implies trans_ok(
        args,
        MemAssert::Stores { view: w.source_view, target: w.source_target },
        MemAssert::Stores { view: w.slice_view, target: w.slice_target },
        fs,
        c,
    ) by {
        lemma_args_frame(d, q, args);
        reveal(all_live);
        assert(w.facts.len() == fs.len());
        assert forall|k: int| 0 <= k < fs.len() implies w.facts[k] == fs[k].0
            && #[trigger] fact_live_at(fs[k].1, c) by {}
        lemma_words_trans(args, w, fs, c);
    }
}

/// A piece's carried facts as `check_facts` gives them: the plan data, each fact's source unit, and
/// (ghost) the core's.
pub type CarriedRef<'a> = (
    &'a Vec<AssertData>,
    &'a Vec<i64>,
    Ghost<Seq<(MemAssert, IntFactSource)>>,
);

/// No unit between a piece's source (whose first later unit is `lo`) and its reader `c` writes what
/// the source reads: by the carried facts when the source's cells load an index word
/// (`check_units_disjoint_given`, which also fits the source by them), else at any time
/// (`check_units_disjoint`).
fn piece_disjoint(
    d: &DeploymentData,
    qlc: (usize, usize, usize),
    src: (&ViewData, &TargetData),
    words: bool,
    carried: CarriedRef<'_>,
    wat: (&Option<WriterIndex>, (Option<usize>, usize)),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        qlc.0 < d.plans@.len(),
        contracts_named(*d, qlc.0 as int),
        qlc.1 <= qlc.2,
        qlc.2 <= d.plans@[qlc.0 as int].units@.len(),
        *wat.0 matches Some(x) ==> index_ok(*d, qlc.0 as int, x),
        !words ==> view_fits(d.plans@[qlc.0 as int].frame, *src.0),
        name_fits(d.plans@[qlc.0 as int].frame, *src.0, *src.1),
        asserts_den(carried.0@) == facts_of(carried.2@),
        carried.1@.len() == carried.2@.len(),
        forall|k: int, u: int|
            0 <= k < carried.2@.len() && carried.1@[k] < u ==> #[trigger] fact_live_at(
                carried.2@[k].1,
                u,
            ),
    ensures
        r is Ok ==> forall|args: Args| #[trigger]
            args_ok(d.den(), qlc.0 as nat, args) ==> (if words {
                vals_quiet_given(
                    d.den(),
                    qlc.0 as nat,
                    args,
                    qlc.1 as int,
                    qlc.2 as int,
                    stores_den(*src.0, *src.1),
                    carried.2@,
                )
            } else {
                vals_quiet(
                    d.den(),
                    qlc.0 as nat,
                    args,
                    qlc.1 as int,
                    qlc.2 as int,
                    stores_den(*src.0, *src.1),
                )
            }),
{
    let (q, lo, c) = qlc;
    let (vb, tb) = src;
    let (resolved, lf, fs) = carried;
    let (wix, at) = wat;
    proof {
        reveal(stores_den);
    }
    if words {
        let cf = CarriedFactsData { facts: resolved, live_from: lf };
        proof {
            reveal(carried_ok);
            assert(asserts_den(resolved@).len() == resolved@.len());
            assert(facts_of(fs@).len() == fs@.len());
            assert forall|k: int| 0 <= k < fs@.len() implies (#[trigger] cf.facts@[k]).den()
                == fs@[k].0 by {
                assert(asserts_den(resolved@)[k] == facts_of(fs@)[k]);
            }
        }
        check_units_disjoint_given(d, q, wix, (lo, c), (vb, tb), (&cf, fs), (at, steps))
    } else {
        check_units_disjoint(d, q, wix, (lo, c), (vb, tb), at, steps)?;
        proof {
            lemma_units_disjoint(*d, q as nat, lo as int, c as int, *vb, *tb);
        }
        Ok(())
    }
}

/// **One piece**: the slice `(va, t)` of a read before unit `c` is its source's `Stores` read
/// through the piece's certificate, its carried facts hold there (no unit between writes what they
/// read), and every unit between the source and the reader misses that `Stores`. `ix` names the
/// piece in a refusal.
pub(crate) fn check_piece(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    pc: &PieceData,
    ix: usize,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> piece_found(d.den(), rd.q as nat, rd.c as int, stores_den(*read.0, *read.1)),
        r is Ok && pc.src is Entry ==> entry_piece_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            stores_den(*read.0, *read.1),
        ),
{
    let (va, t) = read;
    let (q, c, at) = (rd.q, rd.c, rd.at);
    let (vb, tb, lo, s) = match piece_source(d, q, c, &pc.src) {
        Some(x) => x,
        None => return Err(refuse_piece(q, at, CAUSE_PIECE_NO_SOURCE, vec![ix as i64])),
    };
    // The source's name may load a word: `name_fits_x` keeps it in its block, and the check of the
    // units between covers it. A source whose cells load an index word (the pool's entry fact,
    // through the block table) fits only by the carried facts; `check_units_disjoint_given` checks
    // that fit, and that the units between are disjoint from the source.
    let source_words = cells_load_word(&vb.cells);
    if !source_words && !check_view_fits(&d.plans[q].frame, vb, steps) {
        return Err(refuse_piece(q, at, CAUSE_READ_OUTSIDE, vec![ix as i64]));
    }
    if !name_fits_x(&d.plans[q].frame, vb, tb, steps) {
        return Err(refuse_piece(q, at, CAUSE_NAME_OUTSIDE, vec![ix as i64]));
    }
    // The carried facts first, so the check of the units between has them where it needs them.

    let (fs, resolved, lf) = check_facts(d, q, c, &pc.facts, rd.spans, (at.0, at.1, ix), steps)?;
    piece_disjoint(d, (q, lo, c), (vb, tb), source_words, (&resolved, &lf, fs), (wix, at), steps)?;
    count_view(steps, va);
    count_view(steps, vb);
    let fr = &d.plans[q].frame;
    let ghost mut wr: Option<WordReindex> = None;
    let ghost mut wg: Option<GatherReindex> = None;
    let mut lifted = false;
    match check_reindex(va, t, vb, tb, &pc.reindex, fr) {
        Ok(()) => {},
        Err(cause) => {
            if check_case_split(
                (va, t),
                (vb, tb),
                &pc.reindex,
                fr,
                &resolved,
                fs,
                Ghost(c as int),
            ) {
                // The fact that splits its cases is one of those that the piece carries.
                lifted = true;
                proof {
                    lemma_trans_framed(
                        *d,
                        q as nat,
                        (stores_den(*va, *t), stores_den(*vb, *tb)),
                        fs@,
                        c as int,
                    );
                }
            } else {
                if !view_loads_word(va) && check_target_plain(t) {
                    return Err(refuse_piece(q, at, cause, vec![ix as i64]));
                }
                match check_words_reindex(va, t, vb, tb, &pc.reindex, fr, (&resolved, &pc.alias)) {
                    Ok(w) => {
                        proof {
                            wr = Some(w@);
                        }
                    },
                    Err(cause) => {
                        // A gather: the substitution names a word of the slice (the picked row),
                        // which only the gather's certificate admits. If that fails too, the word
                        // reindex's cause is the one reported.
                        match check_gather_reindex(
                            (va, t, vb, tb),
                            &pc.reindex,
                            fr,
                            (&resolved, &pc.alias),
                        ) {
                            Ok(g) => {
                                proof {
                                    wg = Some(g@);
                                }
                            },
                            Err(_) => {
                                // Over a source that reads words, a substitution that names the
                                // coordinate after the read's last asks for the lift: the word of
                                // the read's name as that coordinate.
                                let ask = LiftAsk {
                                    read: (va, t),
                                    source: (vb, tb),
                                    piece: pc,
                                    frame: fr,
                                    facts: &resolved,
                                };
                                if !view_loads_word(vb) || !names_coord(&pc.reindex.sig, va.rank) {
                                    // Last, the read with what its facts say as further guards.
                                    if !check_given_facts(&ask, fs, Ghost(c as int)) {
                                        return Err(refuse_piece(q, at, cause, vec![ix as i64]));
                                    }
                                } else if let Err(cause) = check_word_coord(
                                    &ask,
                                    fs,
                                    Ghost(c as int),
                                ) {
                                    return Err(refuse_piece(q, at, cause, vec![ix as i64]));
                                }
                                lifted = true;
                                proof {
                                    assert(*ask.frame == d.plans@[q as int].frame);
                                    lemma_trans_framed(
                                        *d,
                                        q as nat,
                                        (stores_den(*va, *t), stores_den(*vb, *tb)),
                                        fs@,
                                        c as int,
                                    );
                                }
                            },
                        }
                    },
                }
            }
            // The lift has asked for its guards already: those of the lifted read, the read's among
            // them. So has a piece whose cases a fact splits, by `trans_ok`.
            if !lifted && !check_all_guards_live(d, q, c, va, &pc.live, &resolved, fs) {
                return Err(refuse_piece(q, at, CAUSE_GUARDS_NOT_LIVE, vec![ix as i64]));
            }
        },
    }
    proof {
        let dd = d.den();
        let (a2, b) = (stores_den(*va, *t), stores_den(*vb, *tb));
        reveal(stores_den);
        if lifted {
            assert(trans_all(*d, q as nat, (a2, b), fs@, c as int));
            reveal(trans_all);
        } else {
            match (wr, wg) {
                (Some(w), _) => {
                    lemma_trans_words(*d, q as nat, c as int, w, fs@);
                },
                (None, Some(g)) => {
                    lemma_trans_gather(*d, q as nat, c as int, g, fs@);
                },
                (None, None) => {
                    lemma_trans_plain(
                        *d,
                        q as nat,
                        c as int,
                        (a2, b),
                        sig_den(pc.reindex.sig@),
                        fs@,
                    );
                },
            }
        }
        lemma_piece_found(dd, q as nat, c as int, s@, fs@, (a2, b), source_words);
    }
    Ok(())
}

/// **The new-row piece** of a split read: `read` sliced by the guard `n` comes from the KV write's
/// output for the names the returned link ties. The source and its carried facts are checked as for
/// any piece; the forms by `check_same_step_kv_read` or `check_same_step_kv_exit`; the link by the
/// names rule (`own_name_end::check_name_link`).
pub(crate) fn check_named_piece(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    n: &AffineData,
    pc: &PieceData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<Ghost<NameLink>, Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r matches Ok(l) ==> named_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            restrict(stores_den(*read.0, *read.1), n.den()),
            l@,
        ),
{
    let (q, c, at) = (rd.q, rd.c, rd.at);
    let ix: usize = 1;
    let (vb, tb, lo, s) = match piece_source(d, q, c, &pc.src) {
        Some(x) => x,
        None => return Err(refuse_piece(q, at, CAUSE_PIECE_NO_SOURCE, vec![ix as i64])),
    };
    if cells_load_word(&vb.cells) || !check_target_plain(tb) {
        return Err(refuse_piece(q, at, CAUSE_WORD_READ, vec![ix as i64]));
    }
    if !check_view_fits(&d.plans[q].frame, vb, steps) {
        return Err(refuse_piece(q, at, CAUSE_READ_OUTSIDE, vec![ix as i64]));
    }
    if !name_fits_x(&d.plans[q].frame, vb, tb, steps) {
        return Err(refuse_piece(q, at, CAUSE_NAME_OUTSIDE, vec![ix as i64]));
    }
    let (fs, resolved, _) = check_facts(d, q, c, &pc.facts, rd.spans, (at.0, at.1, ix), steps)?;
    check_units_disjoint(d, q, wix, (lo, c), (vb, tb), at, steps)?;
    count_view(steps, read.0);
    count_view(steps, vb);
    proof {
        reveal(all_live);
        assert(asserts_den(resolved@).len() == resolved@.len());
        assert(facts_of(fs@).len() == fs@.len());
        assert forall|k: int| 0 <= k < resolved@.len() implies (#[trigger] fs@[k]).0
            == resolved@[k].den() && fact_live_at(fs@[k].1, c as int) by {
            assert(asserts_den(resolved@)[k] == facts_of(fs@)[k]);
            assert(facts_of(fs@)[k] == fs@[k].0);
            assert(asserts_den(resolved@)[k] == resolved@[k].den());
        }
    }
    // A unit's port reads with a row of its own (rank 6); a pool exit fact has none (rank 5).
    let found = if read.0.rank == 6 {
        check_same_step_kv_read(
            &d.plans[q].frame.params,
            read,
            n,
            (vb, tb),
            &resolved,
            (fs, Ghost(c as int)),
        )
    } else {
        check_same_step_kv_exit(
            &d.plans[q].frame.params,
            read,
            n,
            (vb, tb),
            &resolved,
            (fs, Ghost(c as int)),
        )
    };
    let l = match found {
        Some(l) => l,
        None => return Err(refuse_piece(q, at, CAUSE_NEW_ROWS_FORM, vec![ix as i64])),
    };
    if !check_name_link(d, rd, &l, wix, steps) {
        return Err(refuse_piece(q, at, CAUSE_LINK_UNSHOWN, vec![ix as i64]));
    }
    proof {
        let dd = d.den();
        let (a1, b) = (restrict(stores_den(*read.0, *read.1), n.den()), stores_den(*vb, *tb));
        reveal(stores_den);
        reveal(named_found);
        lemma_plan_den(*d, q as nat);
        lemma_units_disjoint(*d, q as nat, lo as int, c as int, *vb, *tb);
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies exists|p: ValPiece|
         #[trigger]
            src_carry(dd, q as nat, args, c as int, p.2, p.0, p.1) && trans_named_ok(
                args,
                p.2,
                a1,
                p.1,
                c as int,
                l.den(),
            ) by {
            lemma_frame_params(dd, q as nat, args, d.plans@[q as int].frame);
            lemma_carry_facts(dd, q as nat, args, c as int, b, s@, fs@);
            let p: ValPiece = (s@, fs@, b);
            assert(src_carry(dd, q as nat, args, c as int, p.2, p.0, p.1));
        }
    }
    Ok(Ghost(l.den()))
}

/// **A read derived from an entry fact**: the row of the read `(v, t)` before unit `c` is one piece
/// over the whole read, from an entry fact, and it is checked. `None`: the plan has no such row.
pub fn check_entry_piece(
    d: &DeploymentData,
    rd: &ReadAt,
    v: &ViewData,
    t: &TargetData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Option<Result<(), Refusal>>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r == Some(Ok::<(), Refusal>(())) ==> entry_piece_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: v.den(), target: t.den() },
        ),
{
    let Some((guards, pieces)) = find_pieces(&d.plans[rd.q].hints, rd.at, steps) else {
        return None;
    };
    if guards.len() != 0 || pieces.len() != 1 {
        return None;
    }
    if !matches!(pieces[0].src, ValSrcData::Entry(_)) {
        return None;
    }
    count_view(steps, v);
    if ends_before_step(v, t) {
        return Some(check_old_rows_read(d, rd, (v, t), &pieces[0], wix, steps));
    }
    let va = slice_view(v, None);
    let r = check_piece(d, rd, (&va, t), &pieces[0], 0, wix, steps);
    proof {
        reveal(stores_den);
    }
    Some(r)
}

/// **Pieces cut off one after the other**: piece `k` gives what guard `k` cuts off from what the
/// pieces before it left, and the last piece gives the rest.
fn check_parts(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    row: (&Vec<AffineData>, &Vec<PieceData>),
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> parts_everywhere(
            d.den(),
            rd.q as nat,
            rd.c as int,
            stores_den(*read.0, *read.1),
        ),
{
    let (v, t) = read;
    let (guards, pieces) = row;
    if pieces.len() == 0 || pieces.len() - 1 != guards.len() {
        return Err(refuse_piece(rd.q, rd.at, CAUSE_PIECE_SHAPE, vec![pieces.len() as i64]));
    }
    let ghost (dd, q, c, a) = (d.den(), rd.q as nat, rd.c as int, stores_den(*v, *t));
    let mut rest = slice_view(v, None);
    proof {
        reveal(stores_den);
        assert(stores_den(rest, *t) == a);
    }
    let mut k: usize = 0;
    while k < guards.len()
        invariant
            k <= guards@.len(),
            pieces@.len() == guards@.len() + 1,
            rd.q < d.plans@.len(),
            contracts_named(*d, rd.q as int),
            rd.c <= d.plans@[rd.q as int].units@.len(),
            spans_ok(*d, rd.q as int, *rd.spans),
            *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
            dd == d.den() && q == rd.q as nat && c == rd.c as int,
            parts_everywhere(dd, q, c, stores_den(rest, *t)) ==> parts_everywhere(dd, q, c, a),
        decreases guards@.len() - k,
    {
        let g = &guards[k];
        let Some(n) = neg1_x(g) else {
            return Err(refuse_piece(rd.q, rd.at, CAUSE_PIECE_SHAPE, vec![pieces.len() as i64]));
        };
        // Both copies are linear in the view's size.
        count_view(steps, &rest);
        let part = slice_view(&rest, Some(g));
        let left = slice_view(&rest, Some(&n));
        check_piece(d, rd, (&part, t), &pieces[k], k, wix, steps)?;
        proof {
            let whole = stores_den(rest, *t);
            assert(whole is Stores) by {
                reveal(stores_den);
            }
            lemma_restrict(rest, *t, *g, part);
            lemma_restrict(rest, *t, n, left);
            if parts_everywhere(dd, q, c, stores_den(left, *t)) {
                lemma_cut_part(dd, q, c, whole, g.den());
            }
        }
        rest = left;
        k += 1;
    }
    check_piece(d, rd, (&rest, t), &pieces[k], k, wix, steps)?;
    proof {
        assert(stores_den(rest, *t) is Stores) by {
            reveal(stores_den);
        }
        lemma_last_part(dd, q, c, stores_den(rest, *t));
    }
    Ok(())
}

/// **A read in pieces**: the read `(v, t)` before unit `c` is covered by its row's pieces, cut off
/// one after the other by the row's guards. Of two, the second may be the rows that a step wrote,
/// read through a name link.
pub fn check_pieces(
    d: &DeploymentData,
    rd: &ReadAt,
    v: &ViewData,
    t: &TargetData,
    row: (&Vec<AffineData>, &Vec<PieceData>),
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> pieces_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: v.den(), target: t.den() },
        ),
{
    let (q, c, at) = (rd.q, rd.c, rd.at);
    let (guards, pieces) = row;
    // The copies of the read's view and the reindex check, per piece, are linear in the views'
    // sizes.
    count_view(steps, v);
    let ghost (dd, a) = (d.den(), stores_den(*v, *t));
    proof {
        reveal(stores_den);
    }
    // A read through a window that ends before the step is checked by position too, in one piece.
    if guards.len() == 0 && pieces.len() == 1 && ends_before_step(v, t) {
        check_old_rows_read(d, rd, (v, t), &pieces[0], wix, steps)?;
        proof {
            assert(piece_found(dd, q as nat, c as int, a)) by {
                reveal(entry_piece_found);
                reveal(piece_found);
            }
            lemma_last_part(dd, q as nat, c as int, a);
            lemma_parts_pieces(dd, q as nat, c as int, a);
        }
        return Ok(());
    }
    if guards.len() != 1 || pieces.len() != 2 || pieces[1].reindex.sig.len() != 0 {
        check_parts(d, rd, (v, t), row, wix, steps)?;
        proof {
            lemma_parts_pieces(dd, q as nat, c as int, a);
        }
        return Ok(());
    }
    let g = &guards[0];
    // A read that names its members from a word of the row is checked by position.
    if t.index.words.len() != 0 {
        if ends_at_group(v) {
            return check_group_pieces(d, rd, (v, t), g, (&pieces[0], &pieces[1]), wix, steps);
        }
        return check_window_read_pieces(d, rd, (v, t), g, (&pieces[0], &pieces[1]), wix, steps);
    }
    let n = match neg1_x(g) {
        Some(n) => n,
        None => return Err(refuse_piece(q, at, CAUSE_PIECE_SHAPE, vec![pieces.len() as i64])),
    };
    let va0 = slice_view(v, Some(g));
    // A second piece with no reindex is the new rows: the KV write's output, read through a name
    // link.
    let l = check_named_piece(d, rd, (v, t), &n, &pieces[1], wix, steps)?;
    check_piece(d, rd, (&va0, t), &pieces[0], 0, wix, steps)?;
    proof {
        lemma_restrict(*v, *t, *g, va0);
        lemma_two_named_pieces(dd, q as nat, c as int, a, (g.den(), l@), stores_den(va0, *t));
    }
    Ok(())
}

/// The key a pieces row is sorted by: unit reads first, by unit then port; then exit facts, by
/// index. The reads are checked in this order (`check_plan_reads`), so sorted rows are found by
/// halves.
fn row_key(h: &ProofHint) -> (r: (u64, u64, u64)) {
    match h {
        ProofHint::Pieces { unit, port, .. } => match unit {
            Some(u) => (0, u.0, *port),
            None => (1, 0, *port),
        },
    }
}

/// The key of the read `at`.
fn read_key(at: (Option<usize>, usize)) -> (r: (u64, u64, u64)) {
    match at.0 {
        Some(u) => (0, u as u64, at.1 as u64),
        None => (1, 0, at.1 as u64),
    }
}

/// `a` comes before `b` in the row order.
fn key_lt(a: (u64, u64, u64), b: (u64, u64, u64)) -> (r: bool) {
    a.0 < b.0 || (a.0 == b.0 && (a.1 < b.1 || (a.1 == b.1 && a.2 < b.2)))
}

/// **Plan `q`'s pieces rows are in strictly increasing (unit, port) order**, exit facts last.
/// Refuses the first row out of order (values: its index), so every read finds its row by halves.
pub fn check_hints_order(hints: &Vec<ProofHint>, q: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>) {
    count(steps, hints.len() as u64);
    let mut i: usize = 1;
    while i < hints.len()
        invariant
            1 <= i,
        decreases hints@.len() - i,
    {
        if !key_lt(row_key(&hints[i - 1]), row_key(&hints[i])) {
            return Err(
                Refusal::Failed {
                    rule: Rule::ReachingDefs,
                    cause: CAUSE_PIECE_ORDER,
                    site: Site {
                        plan: Some(q as u64),
                        unit: None,
                        contract: None,
                        buffer: None,
                        port: None,
                        node: None,
                    },
                    values: vec![i as i64],
                },
            );
        }
        i += 1;
    }
    Ok(())
}

/// The pieces row of the read `at` (unit and port, or `None` and an exit fact's index) in plan
/// `q`'s hints, found by halves in the sorted rows (`check_hints_order`); each halving step is
/// counted.
pub fn find_pieces<'a>(
    hints: &'a Vec<ProofHint>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Option<(&'a Vec<AffineData>, &'a Vec<PieceData>)>) {
    let k = read_key(at);
    let mut lo: usize = 0;
    let mut hi: usize = hints.len();
    while lo < hi
        invariant
            lo <= hi,
            hi <= hints@.len(),
        decreases hi - lo,
    {
        count(steps, 1);
        let mid = lo + (hi - lo) / 2;
        let km = row_key(&hints[mid]);
        if km.0 == k.0 && km.1 == k.1 && km.2 == k.2 {
            match &hints[mid] {
                ProofHint::Pieces { guards, pieces, .. } => {
                    return Some((guards, pieces));
                },
            }
        } else if key_lt(km, k) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

} // verus!
