//! Reaching definitions, value half: the source form and its soundness (`reaching_values_ok`).
//!
//! - Every unit input port, and every `Stores` exit fact, has a verbatim source: an entry `Stores`
//!   or an output of an earlier unit (`val_src_ok`), or several such sources, each giving the slice
//!   that a guard cuts off from what the ones before it left (`parts_found`). Of two, the second
//!   may hold only for the names a record ties together (`two_named` with a `NameLink`, which
//!   `links_ok` gives from the record's naming premise): the rows a step writes, keyed by row and
//!   read keyed by request and position.
//! - Carried integer facts `F` (each with its own source) may bound a writer: no event strictly
//!   between the source and the reader writes the `Stores`' footprint wherever its `int_pre` and
//!   the facts live there hold (`vals_quiet_given`, `writes_miss_live`).
//! - Producers come first (`prod_ok`): `reach_values_order::lemma_prod_ok` gives it from
//!   `nodes_ordered`.
//!
//! `lemma_values_sound`: those, with the integer half, give `reaching_values_ok`. Each event
//! between keeps the `Stores` by `lemma_frame`: it met `event_ok` (from `meets`) under its
//! `int_pre` (from the integer half). `lemma_values_sound_but` is the per-port form: listed ports
//! are proved by hand (`port_direct`), the rest by source.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, linears_den};
use coral_plan_ir::data::{AffineData, LinearData};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Contexts
/// The record a carry lemma reasons about: the codec environment, the value environment, the
/// deployment and the step record.
pub struct CarryRec {
    /// The codec environment.
    pub cx: CodecEnv,
    /// The value environment.
    pub env: Env,
    /// The deployment.
    pub d: Deployment,
    /// The plan invocation.
    pub st: PlanInvocation,
}

/// What an assertion is read against, apart from memory: codecs, arguments, item names and values.
pub struct ReadContext {
    /// The codec environment.
    pub cx: CodecEnv,
    /// The step's arguments.
    pub args: Args,
    /// The step's item names.
    pub names: Names,
    /// The value environment.
    pub env: Env,
}

// ---------------------------------------------------------------- The source form
/// Where a `Stores` comes from: entry assertion `x` of the plan, or output `o` of unit `u2`.
pub enum ValSrc {
    /// Entry assertion `x` of the plan.
    Entry(nat),
    /// Output `o` of unit `u2`.
    Out(nat, nat),
}

/// The `Stores` input port `p` of unit `u` of plan `q` reads.
#[verifier::opaque]
pub open spec fn in_stores(d: Deployment, q: nat, u: int, p: int) -> MemAssert {
    MemAssert::Stores {
        view: contract_of(d, q, u).inputs[p].view,
        target: plan_unit(d, q, u).binding.inputs[p],
    }
}

/// The `Stores` output `o` of unit `u` of plan `q` establishes.
#[verifier::opaque]
pub open spec fn out_stores(d: Deployment, q: nat, u: int, o: int) -> MemAssert {
    MemAssert::Stores {
        view: contract_of(d, q, u).outputs[o].view,
        target: plan_unit(d, q, u).binding.outputs[o],
    }
}

/// The first unit after the source.
#[verifier::opaque]
pub open spec fn src_lo(s: ValSrc) -> int {
    match s {
        ValSrc::Entry(_) => 0,
        ValSrc::Out(u2, _) => u2 as int + 1,
    }
}

/// `s` is a verbatim source of `a`, read before unit `c` (`c` is the unit count for an exit fact).
#[verifier::opaque]
pub open spec fn val_src_ok(d: Deployment, q: nat, c: int, a: MemAssert, s: ValSrc) -> bool {
    match s {
        ValSrc::Entry(x) => x < d.plans[q as int].entry.len() && d.plans[q as int].entry[x as int]
            == a,
        ValSrc::Out(u2, o) => u2 < c && o < contract_of(d, q, u2 as int).outputs.len()
            && out_stores(d, q, u2 as int, o as int) == a,
    }
}

/// Event `e` writes nothing `a` reads at its own entry memory (single-memory form): wherever its
/// int_pre holds, its write bytes miss `a`'s footprint at that same memory. Core's
/// `writes_disjoint_from_fact` (any memory) implies it; a paged writer that shares a pool with a
/// carried `Stores` needs only this.
#[verifier::opaque]
pub open spec fn writes_miss_at(e: AtomicEvent, args: Args, a: MemAssert) -> bool {
    forall|m: Mem| #[trigger]
        ints_hold(e.int_pre, m, args) ==> views_write_bytes(m, args, e.writes).disjoint(
            footprint(m, args, a),
        )
}

/// The any-memory form gives the single-memory form.
pub proof fn lemma_miss_at(e: AtomicEvent, args: Args, a: MemAssert)
    requires
        writes_disjoint_from_fact(e, args, a),
    ensures
        writes_miss_at(e, args, a),
{  /* reveals */
    reveal(writes_miss_at);
    assert forall|m: Mem| #[trigger] ints_hold(e.int_pre, m, args) implies views_write_bytes(
        m,
        args,
        e.writes,
    ).disjoint(footprint(m, args, a)) by {
        assert(views_write_bytes(m, args, e.writes).disjoint(footprint(m, args, a)));
    }
}

/// No event of units `lo..c` writes `a`'s footprint.
#[verifier::opaque]
pub open spec fn vals_quiet(
    d: Deployment,
    q: nat,
    args: Args,
    lo: int,
    c: int,
    a: MemAssert,
) -> bool {
    forall|u3: int, j3: int|
        lo <= u3 < c && 0 <= j3 < contract_of(d, q, u3).events.len() ==> #[trigger] writes_miss_at(
            contract_of(d, q, u3).events[j3],
            args,
            a,
        )
}

/// A carried fact is assumed at unit `u3` once its source has run: an entry fact always, a posted
/// fact after its unit.
#[verifier::opaque]
pub open spec fn fact_live_at(s: IntFactSource, u3: int) -> bool {
    match s {
        IntFactSource::Entry(_) => true,
        IntFactSource::Post(u2, _, _) => (u2 as int) < u3,
        IntFactSource::Args => false,
    }
}

/// The carried facts live at unit `u3` hold at `m`.
#[verifier::opaque]
pub open spec fn facts_live(
    F: Seq<(MemAssert, IntFactSource)>,
    u3: int,
    m: Mem,
    args: Args,
) -> bool {
    forall|k: int|
        0 <= k < F.len() && fact_live_at(F[k].1, u3) ==> #[trigger] int_fact_holds(m, args, F[k].0)
}

/// Event `e` of unit `u3` writes nothing `a` reads at its own entry memory, wherever its int_pre
/// and the carried facts live at `u3` hold (a paged `Stores`' footprint is bounded only where its
/// page-range facts hold).
#[verifier::opaque]
pub open spec fn writes_miss_live(
    e: AtomicEvent,
    args: Args,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u3: int,
) -> bool {
    forall|m: Mem| #[trigger]
        ints_hold(e.int_pre, m, args) && facts_live(F, u3, m, args) ==> views_write_bytes(
            m,
            args,
            e.writes,
        ).disjoint(footprint(m, args, a))
}

/// No event of units `lo..c` writes `a`'s footprint where the facts live at its unit hold.
#[verifier::opaque]
pub open spec fn vals_quiet_given(
    d: Deployment,
    q: nat,
    args: Args,
    lo: int,
    c: int,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    forall|u3: int, j3: int|
        lo <= u3 < c && 0 <= j3 < contract_of(d, q, u3).events.len()
            ==> #[trigger] writes_miss_live(contract_of(d, q, u3).events[j3], args, a, F, u3)
}

/// No event of units `lo..c` writes integer fact `f`'s footprint, at any memory.
#[verifier::opaque]
pub open spec fn int_quiet(
    d: Deployment,
    q: nat,
    args: Args,
    lo: int,
    c: int,
    f: MemAssert,
) -> bool {
    forall|u3: int, j3: int|
        lo <= u3 < c && 0 <= j3 < contract_of(d, q, u3).events.len()
            ==> #[trigger] writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, f)
}

/// Integer fact `f` has source `s` (an entry fact, or the int_post of the last event of a unit
/// before `c`), and no event between that source and unit `c` writes it.
#[verifier::opaque]
pub open spec fn int_quiet_from(
    d: Deployment,
    q: nat,
    args: Args,
    s: IntFactSource,
    c: int,
    f: MemAssert,
) -> bool {
    &&& !(f is Stores)
    &&& match s {
        IntFactSource::Entry(x) => x < d.plans[q as int].entry.len()
            && d.plans[q as int].entry[x as int] == f && int_quiet(d, q, args, 0, c, f),
        IntFactSource::Post(u2, j2, g) => (u2 as int) < c && (j2 as int) + 1 == contract_of(
            d,
            q,
            u2 as int,
        ).events.len() && g < contract_of(d, q, u2 as int).events[j2 as int].int_post.len()
            && contract_of(d, q, u2 as int).events[j2 as int].int_post[g as int] == f && int_quiet(
            d,
            q,
            args,
            u2 as int + 1,
            c,
            f,
        ),
        IntFactSource::Args => false,
    }
}

/// Every carried fact has its quiet source.
#[verifier::opaque]
pub open spec fn facts_quiet(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    F: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    forall|k: int| 0 <= k < F.len() ==> #[trigger] int_quiet_from(d, q, args, F[k].1, c, F[k].0)
}

/// `a`, read before unit `c`, has source `s` and carried facts `F` with no writer between.
#[verifier::opaque]
pub open spec fn src_carry(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    a: MemAssert,
    s: ValSrc,
    F: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    &&& val_src_ok(d, q, c, a, s)
    &&& facts_quiet(d, q, args, c, F)
    &&& vals_quiet_given(d, q, args, src_lo(s), c, a, F)
}

/// Input port `p` of unit `u` has a source with no writer between.
#[verifier::opaque]
pub open spec fn port_src_found(d: Deployment, q: nat, args: Args, u: int, p: int) -> bool {
    exists|s: ValSrc, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
        src_carry(d, q, args, u, in_stores(d, q, u, p), s, F)
}

/// Exit fact `x` has a source with no writer after it.
#[verifier::opaque]
pub open spec fn exit_val_found(d: Deployment, q: nat, args: Args, x: int) -> bool {
    exists|s: ValSrc, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
        src_carry(d, q, args, d.plans[q as int].units.len() as int, d.plans[q as int].exit[x], s, F)
}

/// The plain form (no carried facts) is a carried form with `F = []`.
pub proof fn lemma_plain_carry(d: Deployment, q: nat, args: Args, c: int, a: MemAssert, s: ValSrc)
    requires
        val_src_ok(d, q, c, a, s),
        vals_quiet(d, q, args, src_lo(s), c, a),
    ensures
        src_carry(d, q, args, c, a, s, Seq::empty()),
{  /* reveals */
    reveal(facts_live);
    reveal(facts_quiet);
    reveal(out_stores);
    reveal(src_carry);
    reveal(src_lo);
    reveal(val_src_ok);
    reveal(vals_quiet);
    reveal(vals_quiet_given);
    reveal(writes_miss_at);
    reveal(writes_miss_live);
    assert forall|u3: int, j3: int|
        src_lo(s) <= u3 < c && 0 <= j3 < contract_of(
            d,
            q,
            u3,
        ).events.len() implies #[trigger] writes_miss_live(
        contract_of(d, q, u3).events[j3],
        args,
        a,
        Seq::empty(),
        u3,
    ) by {
        assert(writes_miss_at(contract_of(d, q, u3).events[j3], args, a));
    }
}

// ---------------------------------------------------------------- Two pieces: a port covered by
// two sources
/// A source, its carried facts, and the verbatim `Stores` it gives.
pub type ValPiece = (ValSrc, Seq<(MemAssert, IntFactSource)>, MemAssert);

/// `a` restricted by one more guard, appended after the view's own guards.
#[verifier::opaque]
pub open spec fn restrict(a: MemAssert, g: Affine) -> MemAssert {
    match a {
        MemAssert::Stores { view, target } => MemAssert::Stores {
            view: View { guards: view.guards.push(g), ..view },
            target,
        },
        _ => a,
    }
}

/// The complementary guard `-g - 1` (for a stride-free `g`; its word terms negated too): every
/// integer `v` has `v >= 0` or `-v - 1 >= 0`, at every memory where `g` evaluates.
#[verifier::opaque]
pub open spec fn neg1(g: Affine) -> Affine {
    Affine {
        linear: Linear {
            constant: -g.linear.constant - 1,
            terms: g.linear.terms.map_values(|t: (int, Var)| (-t.0, t.1)),
            stride_terms: Seq::empty(),
        },
        words: g.words.map_values(|w: (int, Word)| (-w.0, w.1)),
    }
}

/// The piece's `Stores` `b`, with its carried facts live at unit `c`, gives the slice `a2`
/// (identity when `b == a2`).
#[verifier::opaque]
pub open spec fn trans_ok(
    args: Args,
    b: MemAssert,
    a2: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
) -> bool {
    forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a2, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a2, env))
}

/// One piece: its source carries `b` to unit `c`, and `b` gives the slice `a2`.
#[verifier::opaque]
pub open spec fn piece_ok(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    a2: MemAssert,
    pc: ValPiece,
) -> bool {
    src_carry(d, q, args, c, pc.2, pc.0, pc.1) && trans_ok(args, pc.2, a2, pc.1, c)
}

/// **`a`, read before unit `c`, is covered by the pieces `ps`, cut off one after the other.** The
/// first piece gives the slice where the first guard is at least 0; the others give the rest of
/// `a`, where it is negative, in the same way. There is one guard fewer than there are pieces, so
/// one piece without a guard gives the whole read.
#[verifier::opaque]
pub open spec fn parts_found(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    a: MemAssert,
    gs: Seq<Affine>,
    ps: Seq<ValPiece>,
) -> bool
    decreases gs.len(),
{
    &&& a is Stores
    &&& ps.len() == gs.len() + 1
    &&& if gs.len() == 0 {
        piece_ok(d, q, args, c, a, ps[0])
    } else {
        &&& gs[0].linear.stride_terms.len() == 0
        &&& piece_ok(d, q, args, c, restrict(a, gs[0]), ps[0])
        &&& parts_found(d, q, args, c, restrict(a, neg1(gs[0])), gs.skip(1), ps.skip(1))
    }
}

/// One piece for the whole read.
pub proof fn lemma_whole_part(d: Deployment, q: nat, args: Args, c: int, a: MemAssert, p: ValPiece)
    requires
        a is Stores,
        piece_ok(d, q, args, c, a, p),
    ensures
        parts_found(d, q, args, c, a, Seq::empty(), seq![p]),
{
    reveal(parts_found);
}

/// The piece that `g` cuts off, in front of the pieces that cover the rest.
pub proof fn lemma_cut_off(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    a: MemAssert,
    first: (Affine, ValPiece),
    rest: (Seq<Affine>, Seq<ValPiece>),
)
    requires
        a is Stores,
        first.0.linear.stride_terms.len() == 0,
        piece_ok(d, q, args, c, restrict(a, first.0), first.1),
        parts_found(d, q, args, c, restrict(a, neg1(first.0)), rest.0, rest.1),
    ensures
        parts_found(d, q, args, c, a, seq![first.0] + rest.0, seq![first.1] + rest.1),
{
    let (gs, ps) = rest;
    let (all_gs, all_ps) = (seq![first.0] + gs, seq![first.1] + ps);
    assert(all_gs.skip(1) =~= gs && all_ps.skip(1) =~= ps);
    reveal(parts_found);
    assert(parts_found(
        d,
        q,
        args,
        c,
        restrict(a, neg1(all_gs[0])),
        all_gs.skip(1),
        all_ps.skip(1),
    ));
}

// ---------------------------------------------------------------- Names a record ties together
/// Two item keys the record names alike: at every point of the box `bounds` where every guard is
/// `>= 0`, the key `from` and the key `to` (each `(group, index)`, terms of the point) name one
/// step. For example token `t` of request `s`, keyed `(-2, t)` by the row units, and its position,
/// keyed `(s, len[s] - T[s+1] + t)` by the pool.
pub struct NameLink {
    /// The box.
    pub bounds: Seq<Linear>,
    /// The guards, each `>= 0` where the keys are tied.
    pub guards: Seq<Affine>,
    /// The first key.
    pub from: (Affine, Affine),
    /// The second key.
    pub to: (Affine, Affine),
}

/// A `NameLink` as data: the checker builds it from the forms a piece matches, and the names rule
/// decides `links_ok` for it.
pub struct NameLinkData {
    /// The box.
    pub bounds: Vec<LinearData>,
    /// The guards.
    pub guards: Vec<AffineData>,
    /// The first key, `(group, index)`.
    pub from: (AffineData, AffineData),
    /// The second key.
    pub to: (AffineData, AffineData),
}

impl NameLinkData {
    /// The link this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the data; the names rule's lemma unfolds it
    pub open spec fn den(self) -> NameLink {
        NameLink {
            bounds: linears_den(self.bounds@),
            guards: affines_den(self.guards@),
            from: (self.from.0.den(), self.from.1.den()),
            to: (self.to.0.den(), self.to.1.den()),
        }
    }
}

/// At point `pt`, both keys of `l` evaluate, and a step `names` gives `from` it gives `to` as well.
#[verifier::opaque]
pub open spec fn link_at(l: NameLink, m: Mem, args: Args, names: Names, pt: Point) -> bool {
    match (
        eval_affine(m, args, pt, l.from.0),
        eval_affine(m, args, pt, l.from.1),
        eval_affine(m, args, pt, l.to.0),
        eval_affine(m, args, pt, l.to.1),
    ) {
        (Some(g1), Some(i1), Some(g2), Some(i2)) => names.contains_key(
            ItemKey { group: g1, index: i1 },
        ) ==> names.contains_key(ItemKey { group: g2, index: i2 }) && names[ItemKey {
            group: g2,
            index: i2,
        }] == names[ItemKey { group: g1, index: i1 }],
        _ => false,
    }
}

/// Link `l` holds at memory `m` under the names `names`: at every point of its box where its guards
/// hold.
#[verifier::opaque]
pub open spec fn link_holds(l: NameLink, m: Mem, args: Args, names: Names) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, l.bounds.len(), l.bounds) && guards_hold(m, args, pt, l.guards)
            ==> link_at(l, m, args, names, pt)
}

/// Link `l` holds before unit `c` (at `mem_at`) of every record of plan `q` the premises admit
/// (`invocation_names_ok` gives it; the check that shows it is the names rule's).
#[verifier::opaque]
pub open spec fn links_ok(d: Deployment, q: nat, c: int, l: NameLink) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q ==> link_holds(
            l,
            mem_at(st, c),
            st.args,
            st.names,
        )
}

/// `trans_ok` for the names that obey link `l` only: the piece's `Stores` `b`, its carried facts
/// live at unit `c` and `l` holding give the slice `a2`.
#[verifier::opaque]
pub open spec fn trans_named_ok(
    args: Args,
    b: MemAssert,
    a2: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
    l: NameLink,
) -> bool {
    forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a2, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) && link_holds(l, m, args, names) ==> holds(cx, m, args, names, a2, env))
}

/// `a`, read before unit `c`, is covered by two pieces sliced by `g` and its complement, the second
/// read through link `l` (the rows a step writes, keyed by row, read keyed by request and
/// position). The link may lean on the integer half (`reaching_defs_int_ok`, which the soundness
/// theorem has).
#[verifier::opaque]
pub open spec fn two_named(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    a: MemAssert,
    gl: (Affine, NameLink),
    ps: (ValPiece, ValPiece),
) -> bool {
    let (g, l) = gl;
    &&& a is Stores
    &&& g.linear.stride_terms.len() == 0
    &&& piece_ok(d, q, args, c, restrict(a, g), ps.0)
    &&& src_carry(d, q, args, c, ps.1.2, ps.1.0, ps.1.1)
    &&& trans_named_ok(args, ps.1.2, restrict(a, neg1(g)), ps.1.1, c, l)
    &&& (reaching_defs_int_ok(d) ==> links_ok(d, q, c, l))
}

/// `a`, read before unit `c`, has pieces cut off one after the other, or two of which the second is
/// read through a name link.
#[verifier::opaque]
pub open spec fn in_pieces(d: Deployment, q: nat, args: Args, c: int, a: MemAssert) -> bool {
    ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger] parts_found(d, q, args, c, a, gs, ps)
    ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
        two_named(d, q, args, c, a, gl, ps)
}

/// `b` gives `a` wherever the facts `more` hold that are live at unit `c`.
#[verifier::opaque]
pub open spec fn steps_to(
    args: Args,
    b: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
    c: int,
) -> bool {
    forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, b, env) && facts_live(
            more,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env))
}

/// `ba.1`, read before unit `c`, is a part of the read `ba.0`, which has its values in pieces: by
/// the facts `F`, carried to the unit, the one gives the other.
#[verifier::opaque]
pub open spec fn part_ok(
    d: Deployment,
    q: nat,
    args: Args,
    c: int,
    ba: (MemAssert, MemAssert),
    F: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    &&& in_pieces(d, q, args, c, ba.0)
    &&& facts_quiet(d, q, args, c, F)
    &&& steps_to(args, ba.0, ba.1, F, c)
}

/// Input port `p` of unit `u` has one verbatim source, or pieces cut off one after the other (one
/// of them: a source read through `trans_ok`), or two of which the second is read through a name
/// link, or it is a part of a read that has its values in pieces.
#[verifier::opaque]
pub open spec fn port_found_any(d: Deployment, q: nat, args: Args, u: int, p: int) -> bool {
    ||| port_src_found(d, q, args, u, p)
    ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
        parts_found(d, q, args, u, in_stores(d, q, u, p), gs, ps)
    ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
        two_named(d, q, args, u, in_stores(d, q, u, p), gl, ps)
    ||| exists|b: MemAssert, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
        part_ok(d, q, args, u, (b, in_stores(d, q, u, p)), F)
}

/// Exit fact `x` has one verbatim source, or pieces cut off one after the other, or two of which
/// the second is read through a name link.
#[verifier::opaque]
pub open spec fn exit_found_any(d: Deployment, q: nat, args: Args, x: int) -> bool {
    ||| exit_val_found(d, q, args, x)
    ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
        parts_found(
            d,
            q,
            args,
            d.plans[q as int].units.len() as int,
            d.plans[q as int].exit[x],
            gs,
            ps,
        )
    ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
        two_named(
            d,
            q,
            args,
            d.plans[q as int].units.len() as int,
            d.plans[q as int].exit[x],
            gl,
            ps,
        )
}

/// **The value source form**: every input port and every `Stores` exit fact has a source in one of
/// the forms of `port_found_any` and `exit_found_any`, with no writer between, for every argument
/// the plan's frame admits; and no input port has zero points.
#[verifier::opaque]
pub open spec fn values_src_ok(d: Deployment) -> bool {
    &&& forall|q: nat, args: Args, u: int, p: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= u < d.plans[q as int].units.len() && 0 <= p
            < contract_of(d, q, u).inputs.len() ==> #[trigger] port_found_any(d, q, args, u, p)
    &&& forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() ==> (#[trigger] contract_of(d, q, u).inputs[p]).zero.len() == 0
    &&& forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && (
        d.plans[q as int].exit[x] is Stores) ==> #[trigger] exit_found_any(d, q, args, x)
}

/// **Producers first, for every record** the premises admit (`reach_values_order::lemma_prod_ok`
/// proves it from `nodes_ordered`, `reach_values_entry::lemma_prod_ok_entry` from `ports_ordered`).
#[verifier::opaque]
pub open spec fn prod_ok(d: Deployment) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && entry_fresh(d, st) ==> producers_first(d, st)
}

// ---------------------------------------------------------------- Producers first
/// A member a target names is a value of the target's node.
pub proof fn lemma_member_node(
    m: Mem,
    args: Args,
    names: Names,
    t: TargetName,
    i: int,
    j: int,
    id: ValueId,
)
    requires
        member_id(m, args, names, t, i, j) == Some(id),
    ensures
        id.node == t.node,
{
}

proof fn lemma_defines_node(k: KernelContract, b: Binding, ev: UnitEvent, names: Names, id: ValueId)
    requires
        defines(k, b, ev, names, id),
    ensures
        exists|bi: int| 0 <= bi < k.body.len() && b.body_nodes[bi] == id.node,
{
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id);
    assert(b.body_nodes[ib.1] == id.node);
}

// ---------------------------------------------------------------- Carrying a Stores across events
/// An integer fact holds the same under any codecs, names and valuation.
proof fn lemma_int_any(cx: CodecEnv, m: Mem, args: Args, names: Names, a: MemAssert, env: Env)
    requires
        !(a is Stores),
    ensures
        holds(cx, m, args, names, a, env) == int_fact_holds(m, args, a),
{
}

/// An event that met `event_ok`, ran under its `int_pre`, and writes nothing `a` reads keeps `a`
/// (the frame rule).
proof fn lemma_event_keeps(
    cx: CodecEnv,
    names: Names,
    env: Env,
    ce: AtomicEvent,
    args: Args,
    e: EventExecution,
    a: MemAssert,
)
    requires
        event_ok(ce, args, e),
        ints_hold(ce.int_pre, e.m0, args),
        views_write_bytes(e.m0, args, ce.writes).disjoint(footprint(e.m0, args, a)),
        holds(cx, e.m0, args, names, a, env),
    ensures
        holds(cx, e.m1, args, names, a, env),
{
    let fp = footprint(e.m0, args, a);
    assert(agree_on(e.m0, e.m1, fp)) by {
        assert forall|x: Addr| #[trigger] fp.contains(x) implies (e.m0.bytes.contains_key(x)
            <==> e.m1.bytes.contains_key(x)) && (e.m0.bytes.contains_key(x) ==> e.m0.bytes[x]
            == e.m1.bytes[x]) by {
            assert(!e.stores.contains(x));
            assert(e.stores.complement().contains(x));
        }
    }
    lemma_frame(cx, e.m0, e.m1, args, names, a, env);
}

/// Every event of unit `u` of the record ran under its `int_pre` and the carried facts `F`, met
/// `event_ok`, and writes nothing `a` reads.
#[verifier::opaque]
pub open spec fn unit_quiet(
    d: Deployment,
    st: PlanInvocation,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
) -> bool {
    forall|j: int|
        0 <= j < st.units[u].events.len() ==> {
            &&& event_ok(
                contract_of(d, st.plan, u).events[j],
                st.args,
                #[trigger] st.units[u].events[j],
            )
            &&& ints_hold(
                contract_of(d, st.plan, u).events[j].int_pre,
                st.units[u].events[j].m0,
                st.args,
            )
            &&& facts_live(F, u, st.units[u].events[j].m0, st.args)
            &&& writes_miss_live(contract_of(d, st.plan, u).events[j], st.args, a, F, u)
        }
}

/// `a` holds in `m`, for the record: one name for what a carry step only passes on.
#[verifier::opaque]
spec fn stands_in(r: CarryRec, a: MemAssert, m: Mem) -> bool {
    holds(r.cx, m, r.st.args, r.st.names, a, r.env)
}

/// Event `j` of a quiet unit met `event_ok`, ran under its `int_pre`, and writes nothing `a` reads.
proof fn lemma_quiet_event(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
    j: int,
)
    requires
        0 <= u < r.st.units.len() && 0 <= j < r.st.units[u].events.len(),
        unit_quiet(r.d, r.st, a, F, u),
    ensures
        ({
            let (ce, e) = (contract_of(r.d, r.st.plan, u).events[j], r.st.units[u].events[j]);
            event_ok(ce, r.st.args, e) && ints_hold(ce.int_pre, e.m0, r.st.args)
                && views_write_bytes(e.m0, r.st.args, ce.writes).disjoint(
                footprint(e.m0, r.st.args, a),
            )
        }),
{
    reveal(unit_quiet);
    let ce = contract_of(r.d, r.st.plan, u).events[j];
    let e = r.st.units[u].events[j];
    assert(event_ok(ce, r.st.args, e));
    assert(facts_live(F, u, e.m0, r.st.args) && writes_miss_live(ce, r.st.args, a, F, u));
    reveal(writes_miss_live);
}

/// `a` survives event `j` of a quiet unit.
proof fn lemma_event_passes(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
    j: int,
)
    requires
        0 <= u < r.st.units.len() && 0 <= j < r.st.units[u].events.len(),
        unit_quiet(r.d, r.st, a, F, u) && stands_in(r, a, r.st.units[u].events[j].m0),
    ensures
        stands_in(r, a, r.st.units[u].events[j].m1),
{
    lemma_quiet_event(r, a, F, u, j);
    reveal(stands_in);
    lemma_event_keeps(
        r.cx,
        r.st.names,
        r.env,
        contract_of(r.d, r.st.plan, u).events[j],
        r.st.args,
        r.st.units[u].events[j],
        a,
    );
}

/// `a` survives the first `n` events, one after the other.
proof fn lemma_events_pass(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
    n: int,
)
    requires
        0 <= u < r.st.units.len() && event_chain_ok(r.st.units[u]) && 1 <= n
            <= r.st.units[u].events.len(),
        unit_quiet(r.d, r.st, a, F, u) && stands_in(r, a, entry(r.st.units[u])),
    ensures
        stands_in(r, a, r.st.units[u].events[n - 1].m1),
    decreases n,
{
    let ev = r.st.units[u];
    if n > 1 {
        lemma_events_pass(r, a, F, u, n - 1);
        assert(ev.events[n - 2].m1 == ev.events[n - 1].m0);
    }
    lemma_event_passes(r, a, F, u, n - 1);
}

/// `a` held at unit `u`'s entry and survives its first `n` events.
proof fn lemma_events_keep(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
    n: int,
)
    requires
        0 <= u < r.st.units.len(),
        event_chain_ok(r.st.units[u]),
        1 <= n <= r.st.units[u].events.len(),
        unit_quiet(r.d, r.st, a, F, u),
        holds(r.cx, entry(r.st.units[u]), r.st.args, r.st.names, a, r.env),
    ensures
        holds(r.cx, r.st.units[u].events[n - 1].m1, r.st.args, r.st.names, a, r.env),
{
    reveal(stands_in);
    lemma_events_pass(r, a, F, u, n);
}

/// The record's shape at unit `u`: its events chain, and its exit is the next unit's entry.
proof fn lemma_shape_at(d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_shape_ok(d, st),
        0 <= u < st.units.len(),
    ensures
        event_chain_ok(st.units[u]),
        st.units[u].events.len() >= 1,
        u + 1 < st.units.len() ==> exit(st.units[u]) == entry(st.units[u + 1]),
        u + 1 == st.units.len() ==> exit(st.units[u]) == invocation_exit(st),
{
}

/// `a` held at unit `lo`'s entry, and every unit of `lo..c` is quiet, so `a` holds at unit
/// `c - 1`'s exit.
// verus-lint: allow(spinoff-prover-cap): rlimit 503k -> 154k; hides the core assertion definitions this carry step only passes along
#[verifier::spinoff_prover]
proof fn lemma_units_keep(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    lo: int,
    c: int,
)
    requires
        invocation_shape_ok(r.d, r.st),
        0 <= lo < c <= r.st.units.len(),
        forall|u: int| lo <= u < c ==> #[trigger] unit_quiet(r.d, r.st, a, F, u),
        holds(r.cx, entry(r.st.units[lo]), r.st.args, r.st.names, a, r.env),
    ensures
        holds(r.cx, exit(r.st.units[c - 1]), r.st.args, r.st.names, a, r.env),
    decreases c,
{
    hide(holds);
    hide(invocation_shape_ok);
    reveal(unit_quiet);
    let cx = r.cx;
    let env = r.env;
    let d = r.d;
    let st = r.st;
    if c - 1 > lo {
        lemma_units_keep(r, a, F, lo, c - 1);
        lemma_shape_at(d, st, c - 2);
    }
    assert(unit_quiet(d, st, a, F, c - 1));
    lemma_shape_at(d, st, c - 1);
    lemma_events_keep(r, a, F, c - 1, st.units[c - 1].events.len() as int);
}

// ---------------------------------------------------------------- What the premises give each
// event
/// The record's events met `event_ok` and ran under their `int_pre`.
pub proof fn lemma_events_ran(w: EvaluationContext, d: Deployment, st: PlanInvocation, env: Env)
    requires
        reach_premises(d, w, st, env),
        reaching_defs_int_ok(d),
    ensures
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_exit_holds(d, st),
        int_entry_holds(d, st),
{
    let plan = d.plans[st.plan as int];
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies event_ok(
        contract_of(d, st.plan, u).events[j],
        st.args,
        #[trigger] st.units[u].events[j],
    ) by {
        reveal(invocation_framed);
        reveal(meets_frame);
        assert(meets_frame(contract_of(d, st.plan, u), w.codecs, st.units[u]));
        assert(st.units[u].args == st.args);
    }
    assert forall|x: int|
        0 <= x < plan.entry.len() && !((#[trigger] plan.entry[x]) is Stores) implies int_fact_holds(
        invocation_entry(st),
        st.args,
        plan.entry[x],
    ) by {
        lemma_int_any(w.codecs, invocation_entry(st), st.args, st.names, plan.entry[x], env);
    }
}

/// A unit between the source and the consumer is quiet for `a`.
proof fn lemma_unit_quiet(
    d: Deployment,
    st: PlanInvocation,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    lo: int,
    c: int,
    u: int,
)
    requires
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        vals_quiet_given(d, st.plan, st.args, lo, c, a, F),
        forall|j: int|
            0 <= j < st.units[u].events.len() ==> facts_live(
                F,
                u,
                (#[trigger] st.units[u].events[j]).m0,
                st.args,
            ),
        lo <= u < c,
        0 <= u < st.units.len(),
    ensures
        unit_quiet(d, st, a, F, u),
{  /* reveals */
    reveal(facts_live);
    reveal(unit_quiet);
    reveal(vals_quiet_given);
    reveal(writes_miss_live);
    assert forall|j: int| 0 <= j < st.units[u].events.len() implies {
        &&& event_ok(
            contract_of(d, st.plan, u).events[j],
            st.args,
            #[trigger] st.units[u].events[j],
        )
        &&& ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            st.units[u].events[j].m0,
            st.args,
        )
        &&& facts_live(F, u, st.units[u].events[j].m0, st.args)
        &&& writes_miss_live(contract_of(d, st.plan, u).events[j], st.args, a, F, u)
    } by {
        assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
        assert(writes_miss_live(contract_of(d, st.plan, u).events[j], st.args, a, F, u));
    }
}

// ---------------------------------------------------------------- The carried integer facts hold
// in the window
/// A unit of an integer fact's quiet span is quiet for it (no carried facts).
proof fn lemma_int_unit_quiet(
    d: Deployment,
    st: PlanInvocation,
    f: MemAssert,
    lo: int,
    c: int,
    u: int,
)
    requires
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_quiet(d, st.plan, st.args, lo, c, f),
        lo <= u < c,
        0 <= u < st.units.len(),
    ensures
        unit_quiet(d, st, f, Seq::empty(), u),
{  /* reveals */
    reveal(facts_live);
    reveal(int_quiet);
    reveal(unit_quiet);
    reveal(writes_miss_live);
    assert forall|j: int| 0 <= j < st.units[u].events.len() implies {
        &&& event_ok(
            contract_of(d, st.plan, u).events[j],
            st.args,
            #[trigger] st.units[u].events[j],
        )
        &&& ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            st.units[u].events[j].m0,
            st.args,
        )
        &&& facts_live(
            Seq::<(MemAssert, IntFactSource)>::empty(),
            u,
            st.units[u].events[j].m0,
            st.args,
        )
        &&& writes_miss_live(contract_of(d, st.plan, u).events[j], st.args, f, Seq::empty(), u)
    } by {
        assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
        let e = contract_of(d, st.plan, u).events[j];
        assert(writes_disjoint_from_fact(e, st.args, f));
        assert forall|m: Mem| #[trigger]
            ints_hold(e.int_pre, m, st.args) && facts_live(
                Seq::<(MemAssert, IntFactSource)>::empty(),
                u,
                m,
                st.args,
            ) implies views_write_bytes(m, st.args, e.writes).disjoint(
            footprint(m, st.args, f),
        ) by {
            assert(views_write_bytes(m, st.args, e.writes).disjoint(footprint(m, st.args, f)));
        }
    }
}

/// Event `j` begins with the memory that the one before it left.
proof fn lemma_chain_step(ev: UnitEvent, j: int)
    requires
        event_chain_ok(ev) && 0 < j < ev.events.len(),
    ensures
        ev.events[j - 1].m1 == ev.events[j].m0,
{
    reveal(event_chain_ok);
    assert(ev.events[j - 1].m1 == ev.events[(j - 1) + 1].m0);
}

/// The fact holds where unit `u` begins, if every unit from `lo` on is quiet.
proof fn lemma_unit_start(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    lo: int,
    u: int,
)
    requires
        invocation_shape_ok(r.d, r.st),
        0 <= lo <= u < r.st.units.len(),
        forall|v: int| lo <= v <= u ==> #[trigger] unit_quiet(r.d, r.st, a, F, v),
        holds(r.cx, entry(r.st.units[lo]), r.st.args, r.st.names, a, r.env),
    ensures
        holds(r.cx, entry(r.st.units[u]), r.st.args, r.st.names, a, r.env),
{
    if u > lo {
        lemma_units_keep(r, a, F, lo, u);
        lemma_shape_at(r.d, r.st, u - 1);
    }
}

/// `a` held at unit `lo`'s entry and units `lo..=u` are quiet: `a` holds at the entry of event `j`
/// of unit `u`.
proof fn lemma_at_event(
    r: CarryRec,
    a: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    lo: int,
    u: int,
    j: int,
)
    requires
        invocation_shape_ok(r.d, r.st),
        0 <= lo <= u < r.st.units.len(),
        0 <= j < r.st.units[u].events.len(),
        forall|v: int| lo <= v <= u ==> #[trigger] unit_quiet(r.d, r.st, a, F, v),
        holds(r.cx, entry(r.st.units[lo]), r.st.args, r.st.names, a, r.env),
    ensures
        holds(r.cx, r.st.units[u].events[j].m0, r.st.args, r.st.names, a, r.env),
{
    // The memory chain alone carries `a`.
    lemma_unit_start(r, a, F, lo, u);
    lemma_shape_at(r.d, r.st, u);
    if j > 0 {
        assert(unit_quiet(r.d, r.st, a, F, u));
        lemma_events_keep(r, a, F, u, j);
        lemma_chain_step(r.st.units[u], j);
    }
}

/// A carried integer fact holds at the entry of every event of the window.
proof fn lemma_int_at(
    d: Deployment,
    st: PlanInvocation,
    s: IntFactSource,
    c: int,
    f: MemAssert,
    u: int,
    j: int,
)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_entry_holds(d, st),
        int_quiet_from(d, st.plan, st.args, s, c, f),
        fact_live_at(s, u),
        0 <= u < c <= st.units.len(),
        0 <= j < st.units[u].events.len(),
    ensures
        int_fact_holds(st.units[u].events[j].m0, st.args, f),
{  /* reveals */
    reveal(fact_live_at);
    reveal(int_quiet_from);
    reveal(unit_quiet);
    let (q, cx, env) = (st.plan, no_codecs(), IMap::<ValueId, Outcome>::empty());
    let start: int = match s {
        IntFactSource::Entry(_) => 0,
        IntFactSource::Post(u2, _, _) => u2 as int + 1,
        IntFactSource::Args => 0,
    };
    match s {
        IntFactSource::Args => {},
        IntFactSource::Entry(x) => {
            assert(int_fact_holds(
                invocation_entry(st),
                st.args,
                d.plans[q as int].entry[x as int],
            ));
        },
        IntFactSource::Post(u2, j2, g) => {
            let v = u2 as int;
            assert(st.units.len() == d.plans[q as int].units.len());
            assert(st.units[v].events.len() == contract_of(d, q, v).events.len());
            let ce = contract_of(d, q, v).events[j2 as int];
            assert(event_ok(ce, st.args, st.units[v].events[j2 as int]));
            assert(ints_hold(ce.int_pre, st.units[v].events[j2 as int].m0, st.args));
            assert(ints_hold(ce.int_post, st.units[v].events[j2 as int].m1, st.args));
            assert(int_fact_holds(
                st.units[v].events[j2 as int].m1,
                st.args,
                ce.int_post[g as int],
            ));
            lemma_shape_at(d, st, v);
        },
    }
    lemma_int_any(cx, entry(st.units[start]), st.args, st.names, f, env);
    assert forall|v: int| start <= v <= u implies #[trigger] unit_quiet(
        d,
        st,
        f,
        Seq::empty(),
        v,
    ) by {
        lemma_int_unit_quiet(d, st, f, start, c, v);
    }
    lemma_at_event(CarryRec { cx, env, d, st }, f, Seq::empty(), start, u, j);
    lemma_int_any(cx, st.units[u].events[j].m0, st.args, st.names, f, env);
}

/// Every carried fact holds at the entry of every event of the window.
proof fn lemma_facts_at(
    d: Deployment,
    st: PlanInvocation,
    c: int,
    F: Seq<(MemAssert, IntFactSource)>,
    u: int,
    j: int,
)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_entry_holds(d, st),
        facts_quiet(d, st.plan, st.args, c, F),
        0 <= u < c <= st.units.len(),
        0 <= j < st.units[u].events.len(),
    ensures
        facts_live(F, u, st.units[u].events[j].m0, st.args),
{  /* reveals */
    reveal(fact_live_at);
    reveal(facts_live);
    reveal(facts_quiet);
    reveal(int_quiet_from);
    assert forall|k: int|
        0 <= k < F.len() && fact_live_at(F[k].1, u) implies #[trigger] int_fact_holds(
        st.units[u].events[j].m0,
        st.args,
        F[k].0,
    ) by {
        assert(int_quiet_from(d, st.plan, st.args, F[k].1, c, F[k].0));
        lemma_int_at(d, st, F[k].1, c, F[k].0, u, j);
    }
}

/// Output `o` of a unit whose outputs hold.
proof fn lemma_out_holds(h: ReadContext, m: Mem, k: KernelContract, b: Binding, o: int)
    requires
        outputs_hold(h.cx, m, h.args, h.names, k, b, h.env),
        0 <= o < k.outputs.len(),
    ensures
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: k.outputs[o].view, target: b.outputs[o] },
            h.env,
        ),
{
    let cx = h.cx;
    let args = h.args;
    let names = h.names;
    let env = h.env;
}

/// Where the source leaves `a`: at unit `src_lo(s)`'s entry, or at the step's exit when no unit
/// follows the source.
proof fn lemma_src_holds(r: CarryRec, a: MemAssert, s: ValSrc, c: int)
    requires
        invocation_shape_ok(r.d, r.st),
        entry_holds(r.cx, r.d, r.st, r.env),
        s is Out ==> outputs_before(r.cx, r.d, r.st, r.env, c),
        0 <= c <= r.st.units.len(),
        val_src_ok(r.d, r.st.plan, c, a, s),
    ensures
        src_lo(s) <= c,
        src_lo(s) < r.st.units.len() ==> holds(
            r.cx,
            entry(r.st.units[src_lo(s)]),
            r.st.args,
            r.st.names,
            a,
            r.env,
        ),
        src_lo(s) == r.st.units.len() ==> holds(
            r.cx,
            invocation_exit(r.st),
            r.st.args,
            r.st.names,
            a,
            r.env,
        ),
{  /* reveals */
    reveal(out_stores);
    reveal(src_lo);
    reveal(val_src_ok);
    let cx = r.cx;
    let env = r.env;
    let d = r.d;
    let st = r.st;
    let q = st.plan;
    match s {
        ValSrc::Entry(x) => {
            assert(holds(
                cx,
                invocation_entry(st),
                st.args,
                st.names,
                d.plans[q as int].entry[x as int],
                env,
            ));
        },
        ValSrc::Out(u2, o) => {
            let u = u2 as int;
            assert(outputs_hold(
                cx,
                exit(st.units[u]),
                st.args,
                st.names,
                contract_of(d, q, u),
                plan_unit(d, q, u).binding,
                env,
            ));
            lemma_out_holds(
                ReadContext { cx, args: st.args, names: st.names, env },
                exit(st.units[u]),
                contract_of(d, q, u),
                plan_unit(d, q, u).binding,
                o as int,
            );
            lemma_shape_at(d, st, u);
        },
    }
}

/// `a` comes from source `s`, read before unit `c` with no writer between: it holds at unit `c`'s
/// entry (`c` below the unit count) or at the step's exit (`c` the unit count).
// verus-lint: allow(spinoff-prover-cap): rlimit 1.17M -> 293k; hides the core assertion definitions this carry step only passes along
#[verifier::spinoff_prover]
proof fn lemma_from_src(
    r: CarryRec,
    a: MemAssert,
    s: ValSrc,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        invocation_shape_ok(r.d, r.st),
        invocation_args_ok(r.d, r.st),
        entry_holds(r.cx, r.d, r.st, r.env),
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        src_carry(r.d, r.st.plan, r.st.args, c, a, s, F),
        s is Out ==> outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        c < r.st.units.len() ==> holds(r.cx, entry(r.st.units[c]), r.st.args, r.st.names, a, r.env),
        c == r.st.units.len() ==> holds(
            r.cx,
            invocation_exit(r.st),
            r.st.args,
            r.st.names,
            a,
            r.env,
        ),
{
    hide(holds);
    hide(invocation_shape_ok);
    hide(invocation_args_ok);
    hide(entry_holds);
    hide(outputs_before);
    reveal(facts_live);
    reveal(src_carry);
    reveal(src_lo);
    reveal(unit_quiet);
    let cx = r.cx;
    let env = r.env;
    let d = r.d;
    let st = r.st;
    let lo = src_lo(s);
    lemma_src_holds(r, a, s, c);
    if lo < c {
        assert forall|u: int| lo <= u < c implies #[trigger] unit_quiet(d, st, a, F, u) by {
            reveal(invocation_shape_ok);
            reveal(invocation_args_ok);
            assert forall|j: int| 0 <= j < st.units[u].events.len() implies facts_live(
                F,
                u,
                (#[trigger] st.units[u].events[j]).m0,
                st.args,
            ) by {
                lemma_facts_at(d, st, c, F, u, j);
            }
            lemma_unit_quiet(d, st, a, F, lo, c, u);
        }
        lemma_units_keep(r, a, F, lo, c);
        lemma_shape_at(d, st, c - 1);
    }
}

// ---------------------------------------------------------------- Two pieces cover the port
proof fn lemma_neg_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts.map_values(|t: (int, Var)| (-t.0, t.1)), n) == match sum_terms(
            args,
            pt,
            ts,
            n,
        ) {
            Some(r) => Some(-r),
            None => None,
        },
    decreases n,
{
    let nt = ts.map_values(|t: (int, Var)| (-t.0, t.1));
    if n > 0 {
        lemma_neg_terms(args, pt, ts, (n - 1) as nat);
        assert(nt[n - 1] == (-ts[n - 1].0, ts[n - 1].1));
        match var_val(args, pt, ts[n - 1].1) {
            Some(x) => {
                vstd::arithmetic::mul::lemma_mul_unary_negation(ts[n - 1].0, x);
            },
            None => {},
        }
    }
}

proof fn lemma_neg_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
    ensures
        sum_words(m, args, pt, ws.map_values(|w: (int, Word)| (-w.0, w.1)), n) == match sum_words(
            m,
            args,
            pt,
            ws,
            n,
        ) {
            Some(r) => Some(-r),
            None => None,
        },
    decreases n,
{
    let nw = ws.map_values(|w: (int, Word)| (-w.0, w.1));
    if n > 0 {
        lemma_neg_words(m, args, pt, ws, (n - 1) as nat);
        assert(nw[n - 1] == (-ws[n - 1].0, ws[n - 1].1));
        match word_value(m, args, pt, ws[n - 1].1) {
            Some(x) => {
                vstd::arithmetic::mul::lemma_mul_unary_negation(ws[n - 1].0, x);
            },
            None => {},
        }
    }
}

/// The complementary guard evaluates to `-v - 1` where `g` evaluates to `v`, at the same memory.
pub(crate) proof fn lemma_eval_complement_guard(m: Mem, args: Args, pt: Point, g: Affine)
    requires
        g.linear.stride_terms.len() == 0,
        eval_affine(m, args, pt, g) is Some,
    ensures
        eval_affine(m, args, pt, neg1(g)) == Some(-eval_affine(m, args, pt, g)->Some_0 - 1),
{  /* reveals */
    reveal(neg1);
    reveal_with_fuel(sum_strides, 1);
    lemma_neg_terms(args, pt, g.linear.terms, g.linear.terms.len());
    lemma_neg_words(m, args, pt, g.words, g.words.len());
    assert(neg1(g).linear.terms.len() == g.linear.terms.len());
    assert(neg1(g).words.len() == g.words.len());
}

/// A `Stores` that holds: its guards are defined at every box point, and it stores at every guarded
/// one.
pub(crate) proof fn lemma_stores_at_point(h: ReadContext, m: Mem, v: View, t: TargetName, pt: Point)
    requires
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: v, target: t }, h.env),
        in_box(h.args, pt, v.rank, v.bounds),
    ensures
        guards_defined(m, h.args, pt, v.guards),
        guards_hold(m, h.args, pt, v.guards) ==> stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            v,
            t,
            h.env,
            pt,
        ),
{
    let cx = h.cx;
    let args = h.args;
    let names = h.names;
    let env = h.env;
    let a = MemAssert::Stores { view: v, target: t };
    if let MemAssert::Stores { view, target } = a {
        assert(holds(cx, m, args, names, a, env));
        assert(in_box(args, pt, view.rank, view.bounds));
    }
}

/// Two slices by `g` and `-g - 1` that hold give the whole `Stores`.
proof fn lemma_cover(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    a: MemAssert,
    g: Affine,
)
    requires
        a is Stores,
        g.linear.stride_terms.len() == 0,
        holds(cx, m, args, names, restrict(a, g), env),
        holds(cx, m, args, names, restrict(a, neg1(g)), env),
    ensures
        holds(cx, m, args, names, a, env),
{  /* reveals */
    reveal(neg1);
    reveal(restrict);
    let (v, t) = (a->Stores_view, a->Stores_target);
    let (v1, v2) = (
        View { guards: v.guards.push(g), ..v },
        View { guards: v.guards.push(neg1(g)), ..v },
    );
    assert(restrict(a, g) == MemAssert::Stores { view: v1, target: t });
    assert(restrict(a, neg1(g)) == MemAssert::Stores { view: v2, target: t });
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        args,
        pt,
        v.guards,
    ) && (guards_hold(m, args, pt, v.guards) ==> stores_at(cx, m, args, names, v, t, env, pt)) by {
        assert(in_box(args, pt, v1.rank, v1.bounds) && in_box(args, pt, v2.rank, v2.bounds));
        lemma_stores_at_point(ReadContext { cx, args, names, env }, m, v1, t, pt);
        lemma_stores_at_point(ReadContext { cx, args, names, env }, m, v2, t, pt);
        assert forall|k: int| 0 <= k < v.guards.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            v.guards[k],
        )) is Some by {
            assert(v1.guards[k] == v.guards[k]);
        }
        if guards_hold(m, args, pt, v.guards) {
            assert(v1.guards[v.guards.len() as int] == g);
            assert(eval_affine(m, args, pt, g) is Some);
            let x = eval_affine(m, args, pt, g)->Some_0;
            assert(view_scalar(cx, m, args, v1, pt) == view_scalar(cx, m, args, v, pt));
            assert(view_scalar(cx, m, args, v2, pt) == view_scalar(cx, m, args, v, pt));
            if x >= 0 {
                assert forall|k: int|
                    #![trigger eval_affine(m, args, pt, v1.guards[k])]
                    0 <= k < v1.guards.len() implies match eval_affine(m, args, pt, v1.guards[k]) {
                    Some(gg) => gg >= 0,
                    None => false,
                } by {
                    if k < v.guards.len() {
                        assert(v1.guards[k] == v.guards[k]);
                    }
                }
                assert(stores_at(cx, m, args, names, v1, t, env, pt));
            } else {
                lemma_eval_complement_guard(m, args, pt, g);
                assert(guards_defined(m, args, pt, v2.guards));
                assert(v2.guards[v.guards.len() as int] == neg1(g));
                assert forall|k: int|
                    #![trigger eval_affine(m, args, pt, v2.guards[k])]
                    0 <= k < v2.guards.len() implies match eval_affine(m, args, pt, v2.guards[k]) {
                    Some(gg) => gg >= 0,
                    None => false,
                } by {
                    if k < v.guards.len() {
                        assert(v2.guards[k] == v.guards[k]);
                    }
                }
                assert(stores_at(cx, m, args, names, v2, t, env, pt));
            }
        }
    }
}

/// The memory a source carries to: unit `c`'s entry, or the step's exit when `c` is the unit count.
#[verifier::opaque]
pub open spec fn mem_at(st: PlanInvocation, c: int) -> Mem {
    if c < st.units.len() {
        entry(st.units[c])
    } else {
        invocation_exit(st)
    }
}

/// The first unit after an integer fact's source.
#[verifier::opaque]
pub open spec fn src_start(s: IntFactSource) -> int {
    match s {
        IntFactSource::Entry(_) => 0,
        IntFactSource::Post(u2, _, _) => u2 as int + 1,
        IntFactSource::Args => 0,
    }
}

/// An integer fact holds right after its source.
proof fn lemma_int_start(d: Deployment, st: PlanInvocation, s: IntFactSource, c: int, f: MemAssert)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_entry_holds(d, st),
        int_quiet_from(d, st.plan, st.args, s, c, f),
        0 <= c <= st.units.len(),
    ensures
        int_fact_holds(mem_at(st, src_start(s)), st.args, f),
        src_start(s) <= c,
{  /* reveals */
    reveal(int_quiet_from);
    reveal(mem_at);
    reveal(src_start);
    let q = st.plan;
    match s {
        IntFactSource::Args => {},
        IntFactSource::Entry(x) => {
            assert(int_fact_holds(
                invocation_entry(st),
                st.args,
                d.plans[q as int].entry[x as int],
            ));
        },
        IntFactSource::Post(u2, j2, g) => {
            let v = u2 as int;
            assert(st.units.len() == d.plans[q as int].units.len());
            assert(st.units[v].events.len() == contract_of(d, q, v).events.len());
            let ce = contract_of(d, q, v).events[j2 as int];
            assert(event_ok(ce, st.args, st.units[v].events[j2 as int]));
            assert(ints_hold(ce.int_pre, st.units[v].events[j2 as int].m0, st.args));
            assert(ints_hold(ce.int_post, st.units[v].events[j2 as int].m1, st.args));
            assert(int_fact_holds(
                st.units[v].events[j2 as int].m1,
                st.args,
                ce.int_post[g as int],
            ));
            lemma_shape_at(d, st, v);
        },
    }
}

/// Every unit of an integer fact's quiet span is quiet for it.
proof fn lemma_int_units_quiet(d: Deployment, st: PlanInvocation, f: MemAssert, lo: int, c: int)
    requires
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_quiet(d, st.plan, st.args, lo, c, f),
        0 <= lo,
        c <= st.units.len(),
    ensures
        forall|v: int| lo <= v < c ==> #[trigger] unit_quiet(d, st, f, Seq::empty(), v),
{
    assert forall|v: int| lo <= v < c implies #[trigger] unit_quiet(d, st, f, Seq::empty(), v) by {
        lemma_int_unit_quiet(d, st, f, lo, c, v);
    }
}

/// An integer fact's quiet span from its source.
proof fn lemma_src_span(d: Deployment, st: PlanInvocation, s: IntFactSource, c: int, f: MemAssert)
    requires
        int_quiet_from(d, st.plan, st.args, s, c, f),
    ensures
        int_quiet(d, st.plan, st.args, src_start(s), c, f),
        !(f is Stores),
{  /* reveals */
    reveal(int_quiet);
    reveal(int_quiet_from);
    reveal(src_start);
}

/// An integer fact that holds at unit `lo`'s entry and is quiet through unit `c - 1` holds at that
/// unit's exit.
proof fn lemma_int_keep(d: Deployment, st: PlanInvocation, f: MemAssert, lo: int, c: int)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_quiet(d, st.plan, st.args, lo, c, f),
        !(f is Stores),
        0 <= lo < c <= st.units.len(),
        int_fact_holds(entry(st.units[lo]), st.args, f),
    ensures
        int_fact_holds(exit(st.units[c - 1]), st.args, f),
{
    let (cx, env) = (no_codecs(), IMap::<ValueId, Outcome>::empty());
    lemma_int_any(cx, entry(st.units[lo]), st.args, st.names, f, env);
    lemma_int_units_quiet(d, st, f, lo, c);
    lemma_units_keep(CarryRec { cx, env, d, st }, f, Seq::empty(), lo, c);
    lemma_int_any(cx, exit(st.units[c - 1]), st.args, st.names, f, env);
}

/// A carried integer fact live at unit `c` holds where the source carries to.
pub proof fn lemma_int_mem_at(
    d: Deployment,
    st: PlanInvocation,
    s: IntFactSource,
    c: int,
    f: MemAssert,
)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_entry_holds(d, st),
        int_quiet_from(d, st.plan, st.args, s, c, f),
        0 <= c <= st.units.len(),
    ensures
        int_fact_holds(mem_at(st, c), st.args, f),
{
    // Hidden: 846,186 with these five lines, 4,166,586 without (dearest of four seeds).
    hide(invocation_args_ok);
    hide(events_physical_ok);
    hide(events_int_pre);
    hide(int_entry_holds);
    hide(int_fact_holds);
    lemma_int_start(d, st, s, c, f);
    lemma_src_span(d, st, s, c, f);
    let start = src_start(s);
    assert(0 <= start) by {
        reveal(src_start);
    }
    if start < c {
        assert(mem_at(st, start) == entry(st.units[start])) by {
            reveal(mem_at);
        }
        lemma_int_keep(d, st, f, start, c);
        assert(mem_at(st, c) == exit(st.units[c - 1])) by {
            reveal(mem_at);
            lemma_shape_at(d, st, c - 1);
        }
    }
}

/// The carried facts live at unit `c` hold where the source carries to.
proof fn lemma_facts_mem_at(
    d: Deployment,
    st: PlanInvocation,
    c: int,
    F: Seq<(MemAssert, IntFactSource)>,
)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        int_entry_holds(d, st),
        facts_quiet(d, st.plan, st.args, c, F),
        0 <= c <= st.units.len(),
    ensures
        facts_live(F, c, mem_at(st, c), st.args),
{  /* reveals */
    reveal(fact_live_at);
    reveal(facts_live);
    reveal(facts_quiet);
    reveal(int_quiet_from);
    reveal(mem_at);
    assert forall|k: int|
        0 <= k < F.len() && fact_live_at(F[k].1, c) implies #[trigger] int_fact_holds(
        mem_at(st, c),
        st.args,
        F[k].0,
    ) by {
        assert(int_quiet_from(d, st.plan, st.args, F[k].1, c, F[k].0));
        lemma_int_mem_at(d, st, F[k].1, c, F[k].0);
    }
}

/// One piece gives its slice where it is read. A piece of an entry fact asks nothing of the units
/// before.
pub(crate) proof fn lemma_piece(r: CarryRec, a2: MemAssert, pc: ValPiece, c: int)
    requires
        invocation_shape_ok(r.d, r.st),
        invocation_args_ok(r.d, r.st),
        entry_holds(r.cx, r.d, r.st, r.env),
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        piece_ok(r.d, r.st.plan, r.st.args, c, a2, pc),
        pc.0 is Out ==> outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        holds(r.cx, mem_at(r.st, c), r.st.args, r.st.names, a2, r.env),
{  /* reveals */
    reveal(fact_live_at);
    reveal(facts_live);
    reveal(mem_at);
    reveal(piece_ok);
    reveal(src_carry);
    reveal(trans_ok);
    let cx = r.cx;
    let env = r.env;
    let d = r.d;
    let st = r.st;
    lemma_from_src(r, pc.2, pc.0, pc.1, c);
    lemma_facts_mem_at(d, st, c, pc.1);
    assert(holds(cx, mem_at(st, c), st.args, st.names, pc.2, env));
    assert(trans_ok(st.args, pc.2, a2, pc.1, c));
    assert(holds(cx, mem_at(st, c), st.args, st.names, a2, env) || (holds(
        cx,
        mem_at(st, c),
        st.args,
        st.names,
        pc.2,
        env,
    ) && facts_live(pc.1, c, mem_at(st, c), st.args) ==> holds(
        cx,
        mem_at(st, c),
        st.args,
        st.names,
        a2,
        env,
    )));
}

/// Pieces cut off one after the other give the whole `Stores` where it is read.
proof fn lemma_parts(r: CarryRec, a: MemAssert, gs: Seq<Affine>, ps: Seq<ValPiece>, c: int)
    requires
        invocation_shape_ok(r.d, r.st),
        invocation_args_ok(r.d, r.st),
        entry_holds(r.cx, r.d, r.st, r.env),
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        parts_found(r.d, r.st.plan, r.st.args, c, a, gs, ps),
        outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        holds(r.cx, mem_at(r.st, c), r.st.args, r.st.names, a, r.env),
    decreases gs.len(),
{  /* reveals */
    reveal(parts_found);
    if gs.len() == 0 {
        lemma_piece(r, a, ps[0], c);
    } else {
        let g = gs[0];
        lemma_piece(r, restrict(a, g), ps[0], c);
        lemma_parts(r, restrict(a, neg1(g)), gs.skip(1), ps.skip(1), c);
        lemma_cover(r.cx, mem_at(r.st, c), r.st.args, r.st.names, r.env, a, g);
    }
}

/// A read that has its values in pieces has them where it is read.
proof fn lemma_in_pieces(r: CarryRec, w: EvaluationContext, a: MemAssert, c: int)
    requires
        reaching_defs_int_ok(r.d),
        reach_premises(r.d, w, r.st, r.env),
        w.codecs == r.cx,
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        in_pieces(r.d, r.st.plan, r.st.args, c, a),
        outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        holds(r.cx, mem_at(r.st, c), r.st.args, r.st.names, a, r.env),
{
    reveal(in_pieces);
    let (d, q, args) = (r.d, r.st.plan, r.st.args);
    if exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger] parts_found(d, q, args, c, a, gs, ps) {
        let (gs, ps) = choose|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(d, q, args, c, a, gs, ps);
        lemma_parts(r, a, gs, ps, c);
    } else {
        let (gl, ps) = choose|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
            two_named(d, q, args, c, a, gl, ps);
        lemma_two_named(r, w, a, gl, ps, c);
    }
}

/// **A part of a read that has its values has its values**, where the read is: the facts that make
/// it a part are carried there, though an earlier unit left them.
proof fn lemma_part(
    r: CarryRec,
    w: EvaluationContext,
    ba: (MemAssert, MemAssert),
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        reaching_defs_int_ok(r.d),
        reach_premises(r.d, w, r.st, r.env),
        w.codecs == r.cx,
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        part_ok(r.d, r.st.plan, r.st.args, c, ba, F),
        outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        holds(r.cx, mem_at(r.st, c), r.st.args, r.st.names, ba.1, r.env),
{
    reveal(part_ok);
    reveal(steps_to);
    let (m, st) = (mem_at(r.st, c), r.st);
    lemma_in_pieces(r, w, ba.0, c);
    lemma_facts_mem_at(r.d, st, c, F);
    assert(holds(r.cx, m, st.args, st.names, ba.1, r.env) || (holds(
        r.cx,
        m,
        st.args,
        st.names,
        ba.0,
        r.env,
    ) && facts_live(F, c, m, st.args) ==> holds(r.cx, m, st.args, st.names, ba.1, r.env)));
}

/// Two pieces, the second through a name link, give the whole `Stores` where it is read.
proof fn lemma_two_named(
    r: CarryRec,
    w: EvaluationContext,
    a: MemAssert,
    gl: (Affine, NameLink),
    ps: (ValPiece, ValPiece),
    c: int,
)
    requires
        reaching_defs_int_ok(r.d),
        reach_premises(r.d, w, r.st, r.env),
        w.codecs == r.cx,
        events_physical_ok(r.d, r.st),
        events_int_pre(r.d, r.st),
        int_entry_holds(r.d, r.st),
        0 <= c <= r.st.units.len(),
        two_named(r.d, r.st.plan, r.st.args, c, a, gl, ps),
        outputs_before(r.cx, r.d, r.st, r.env, c),
    ensures
        holds(r.cx, mem_at(r.st, c), r.st.args, r.st.names, a, r.env),
{  /* reveals */
    reveal(mem_at);
    reveal(neg1);
    reveal(restrict);
    reveal(two_named);
    reveal(links_ok);
    reveal(trans_named_ok);
    reveal(fact_live_at);
    reveal(facts_live);
    reveal(src_carry);
    let cx = r.cx;
    let env = r.env;
    let st = r.st;
    let (g, l) = gl;
    let (p0, p1) = ps;
    let m = mem_at(st, c);
    lemma_piece(r, restrict(a, g), p0, c);
    lemma_from_src(r, p1.2, p1.0, p1.1, c);
    lemma_facts_mem_at(r.d, st, c, p1.1);
    assert(link_holds(l, m, st.args, st.names));
    assert(holds(cx, m, st.args, st.names, restrict(a, neg1(g)), env) || (holds(
        cx,
        m,
        st.args,
        st.names,
        p1.2,
        env,
    ) && facts_live(p1.1, c, m, st.args) && link_holds(l, m, st.args, st.names) ==> holds(
        cx,
        m,
        st.args,
        st.names,
        restrict(a, neg1(g)),
        env,
    )));
    lemma_cover(cx, m, st.args, st.names, env, a, g);
}

// ---------------------------------------------------------------- Soundness
/// **The value source form, producers first and the integer half give `reaching_values_ok`.**
pub proof fn lemma_values_sound(d: Deployment)
    requires
        values_src_ok(d),
        prod_ok(d),
        reaching_defs_int_ok(d),
    ensures
        reaching_values_ok(d),
{  /* reveals */
    reveal(ports_direct);
    reveal(prod_ok);
    reveal(values_src_but);
    reveal(values_src_ok);
    let none = |q: nat, u: int, p: int| false;
    assert(values_src_but(d, none));
    assert(ports_direct(d, none));
    lemma_values_sound_but(d, none);
}

// ---------------------------------------------------------------- Per-port form
/// Input `p` of unit `u` of plan `q` holds at the unit's entry, proved by hand: for every record of
/// plan `q` the premises admit, once every earlier unit's outputs hold. (`lemma_events_ran` gives
/// the carried int facts there.)
#[verifier::opaque]
pub open spec fn port_direct(d: Deployment, q: nat, u: int, p: int) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && entry_fresh(d, st) && st.plan == q && outputs_before(
            w.codecs,
            d,
            st,
            env,
            u,
        ) ==> port_stored(
            w.codecs,
            entry(st.units[u]),
            st.args,
            st.names,
            contract_of(d, q, u).inputs[p],
            plan_unit(d, q, u).binding.inputs[p],
            env,
        )
}

/// The source form for every input port outside `skip`, and for every `Stores` exit fact.
#[verifier::opaque]
pub open spec fn values_src_but(d: Deployment, skip: spec_fn(nat, int, int) -> bool) -> bool {
    &&& forall|q: nat, args: Args, u: int, p: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= u < d.plans[q as int].units.len() && 0 <= p
            < contract_of(d, q, u).inputs.len() && !skip(q, u, p) ==> #[trigger] port_found_any(
            d,
            q,
            args,
            u,
            p,
        )
    &&& forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() && !skip(q, u, p) ==> (#[trigger] contract_of(d, q, u).inputs[p]).zero.len()
            == 0
    &&& forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && (
        d.plans[q as int].exit[x] is Stores) ==> #[trigger] exit_found_any(d, q, args, x)
}

/// Every input port in `skip` is proved by hand.
#[verifier::opaque]
pub open spec fn ports_direct(d: Deployment, skip: spec_fn(nat, int, int) -> bool) -> bool {
    forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() && #[trigger] skip(q, u, p) ==> port_direct(d, q, u, p)
}

/// **Per-port soundness**: the source form outside `skip`, plus a hand proof for each port in
/// `skip`, gives the value half. (`lemma_values_sound` is the case of no skipped port.)
pub proof fn lemma_values_sound_but(d: Deployment, skip: spec_fn(nat, int, int) -> bool)
    requires
        values_src_but(d, skip),
        ports_direct(d, skip),
        prod_ok(d),
        reaching_defs_int_ok(d),
    ensures
        reaching_values_ok(d),
{
    lemma_values_reach_but(d, skip);
}

/// One unit's inputs, in the per-port form.
proof fn lemma_unit_inputs_but(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    skip: spec_fn(nat, int, int) -> bool,
    u: int,
)
    requires
        values_src_but(d, skip),
        ports_direct(d, skip),
        reaching_defs_int_ok(d),
        reach_premises(d, w, st, env),
        entry_fresh(d, st),
        0 <= u < st.units.len(),
        outputs_before(w.codecs, d, st, env, u),
    ensures
        unit_inputs_stored(w.codecs, d, st, env, u),
{  /* reveals */
    reveal(values_src_but);
    reveal(ports_direct);
    reveal(port_direct);
    reveal(port_found_any);
    reveal(port_src_found);
    reveal(in_stores);
    reveal(mem_at);
    let q = st.plan;
    lemma_events_ran(w, d, st, env);
    let k = contract_of(d, q, u);
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
        w.codecs,
        entry(st.units[u]),
        st.args,
        st.names,
        #[trigger] k.inputs[p],
        plan_unit(d, q, u).binding.inputs[p],
        env,
    ) by {
        let a = in_stores(d, q, u, p);
        if skip(q, u, p) {
            assert(port_direct(d, q, u, p));
        } else {
            assert(k.inputs[p].zero.len() == 0);
            if port_src_found(d, q, st.args, u, p) {
                let (s, F) = choose|s: ValSrc, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
                    src_carry(d, q, st.args, u, a, s, F);
                lemma_from_src(CarryRec { cx: w.codecs, env, d, st }, a, s, F, u);
            } else if in_pieces(d, q, st.args, u, a) {
                lemma_in_pieces(CarryRec { cx: w.codecs, env, d, st }, w, a, u);
            } else {
                assert(port_found_any(d, q, st.args, u, p));
                assert(exists|b: MemAssert, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
                    part_ok(d, q, st.args, u, (b, a), F)) by {
                    reveal(in_pieces);
                }
                let (b, F) = choose|b: MemAssert, F: Seq<(MemAssert, IntFactSource)>| #[trigger]
                    part_ok(d, q, st.args, u, (b, a), F);
                lemma_part(CarryRec { cx: w.codecs, env, d, st }, w, (b, a), F, u);
            }
        }
    }
}

/// The core's clause, from the per-port form (`reach_premises` contains `entry_fresh`).
proof fn lemma_values_reach_but(d: Deployment, skip: spec_fn(nat, int, int) -> bool)
    requires
        values_src_but(d, skip),
        ports_direct(d, skip),
        prod_ok(d),
        reaching_defs_int_ok(d),
    ensures
        reaching_values_ok(d),
{  /* reveals */
    reveal(prod_ok);
    reveal(values_src_but);
    reveal(exit_found_any);
    reveal(exit_val_found);
    reveal(mem_at);
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) implies {
        &&& producers_first(d, st)
        &&& forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                ==> unit_inputs_stored(w.codecs, d, st, env, u)
        &&& outputs_before(w.codecs, d, st, env, st.units.len() as int) ==> exit_holds(
            w.codecs,
            d,
            st,
            env,
        )
    } by {
        let q = st.plan;
        assert(entry_fresh(d, st));
        lemma_events_ran(w, d, st, env);
        assert forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(
                w.codecs,
                d,
                st,
                env,
                u,
            ) implies unit_inputs_stored(w.codecs, d, st, env, u) by {
            lemma_unit_inputs_but(w, d, st, env, skip, u);
        }
        if outputs_before(w.codecs, d, st, env, st.units.len() as int) {
            let plan = d.plans[q as int];
            assert forall|x: int| 0 <= x < plan.exit.len() implies holds(
                w.codecs,
                invocation_exit(st),
                st.args,
                st.names,
                #[trigger] plan.exit[x],
                env,
            ) by {
                let a = plan.exit[x];
                if a is Stores {
                    assert(exit_found_any(d, q, st.args, x));
                    let n = st.units.len() as int;
                    assert(n == d.plans[q as int].units.len());
                    if exit_val_found(d, q, st.args, x) {
                        let (s, F) = choose|s: ValSrc, F: Seq<(MemAssert, IntFactSource)>|
                         #[trigger]
                            src_carry(d, q, st.args, n, a, s, F);
                        lemma_from_src(CarryRec { cx: w.codecs, env, d, st }, a, s, F, n);
                    } else if exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
                        parts_found(d, q, st.args, n, a, gs, ps) {
                        let (gs, ps) = choose|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
                            parts_found(d, q, st.args, n, a, gs, ps);
                        lemma_parts(CarryRec { cx: w.codecs, env, d, st }, a, gs, ps, n);
                    } else {
                        let (gl, ps) = choose|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)|
                         #[trigger]
                            two_named(d, q, st.args, n, a, gl, ps);
                        lemma_two_named(CarryRec { cx: w.codecs, env, d, st }, w, a, gl, ps, n);
                    }
                } else {
                    lemma_int_any(w.codecs, invocation_exit(st), st.args, st.names, a, env);
                }
            }
        }
    }
}

} // verus!
