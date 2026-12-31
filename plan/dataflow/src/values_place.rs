//! Rule::ReachingDefs, value half: **the query of a unit that reads whole groups** (`place_name`).
//!
//! Such a unit names its query by the row's request and position. The unit before stored it under
//! the row's own name, `(-2, t)`. The source is found under that name (`values_same`), and the two
//! names are of one step in every record: the query is read at the item's own step, so the rule on
//! names says it (`place_name::lemma_place_links`), whatever is stored.
//!
//! In the form of a source (`reach_values::two_named`) the read is two pieces of which the first
//! has no point: only the second may go through a link of names.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::own_name::{const_term, dim_term, links_ready};
use crate::own_name::{const_is, dim_is};
use crate::place_link::port_by_place;
#[cfg(verus_keep_ghost)]
use crate::place_name::{by_place, lemma_other_name, lemma_place_links, place_link, PlaceTables};
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::reach_values::*;
use crate::values_pieces::*;
use crate::values_disjoint::*;
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{check_units_disjoint, WriterIndex};
use crate::values_same::*;
use crate::values_src::*;
use crate::same_step_kv_read_check::{affine_no_word_data, constant_data, one_coordinate_data};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_graph_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{lemma_no_words, scaled_param};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- A slice by a number
/// What is stored under one name, sliced by the guard `c`: all of it for `c` from 0 on, and nothing
/// below, whatever its name is then.
proof fn lemma_by_number(h: ReadContext, m: Mem, v: View, ts: (TargetName, TargetName), c: int)
    requires
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: v, target: ts.0 }, h.env),
        c >= 0 ==> ts.0 == ts.1,
    ensures
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            restrict(MemAssert::Stores { view: v, target: ts.1 }, const_term(c)),
            h.env,
        ),
{
    let (args, g, n) = (h.args, const_term(c), v.guards.len() as int);
    let v1 = View { guards: v.guards.push(g), ..v };
    assert(restrict(MemAssert::Stores { view: v, target: ts.1 }, g) == MemAssert::Stores {
        view: v1,
        target: ts.1,
    }) by {
        reveal(restrict);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, v1.rank, v1.bounds) implies guards_defined(
        m,
        args,
        pt,
        v1.guards,
    ) && (guards_hold(m, args, pt, v1.guards) ==> stores_at(
        h.cx,
        m,
        args,
        h.names,
        v1,
        ts.1,
        h.env,
        pt,
    )) by {
        assert(in_box(args, pt, v.rank, v.bounds));
        lemma_stores_at_point(h, m, v, ts.0, pt);
        assert(eval_affine(m, args, pt, g) == Some(c)) by {
            lemma_const_at(args, pt, c);
            lemma_no_words(m, args, pt, lin_c(c));
        }
        assert forall|k: int| 0 <= k < v1.guards.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            v1.guards[k],
        )) is Some by {
            assert(v1.guards[k] == if k < n {
                v.guards[k]
            } else {
                g
            });
        }
        if guards_hold(m, args, pt, v1.guards) {
            assert(v1.guards[n] == g);
            assert(c >= 0);
            assert forall|k: int|
                #![trigger eval_affine(m, args, pt, v.guards[k])]
                0 <= k < n implies match eval_affine(m, args, pt, v.guards[k]) {
                Some(y) => y >= 0,
                None => false,
            } by {
                assert(v1.guards[k] == v.guards[k]);
            }
            assert(view_scalar(h.cx, m, args, v1, pt) == view_scalar(h.cx, m, args, v, pt));
        }
    }
}

// ---------------------------------------------------------------- The query's two names
/// What the unit before stores under the row's name gives both slices of the query: the empty one,
/// and through the link of the two names all of it.
proof fn lemma_query_trans(
    args: Args,
    v: View,
    row: TargetName,
    b: MemAssert,
    by: (u64, PlaceTables),
    c: int,
)
    requires
        same_read(MemAssert::Stores { view: v, target: row }, b),
        v.rank >= 1 && v.bounds.len() >= 1 && v.bounds[0] == scaled_param(1, by.0),
        row.group == const_term(-2) && row.index == dim_term(0),
    ensures
        trans_ok(
            args,
            b,
            restrict(MemAssert::Stores { view: v, target: by_place(row, by.1) }, const_term(-1)),
            Seq::empty(),
            c,
        ),
        trans_named_ok(
            args,
            b,
            restrict(
                MemAssert::Stores { view: v, target: by_place(row, by.1) },
                neg1(const_term(-1)),
            ),
            Seq::empty(),
            c,
            place_link(by.0, by.1),
        ),
{
    let (t, l, none) = (
        by_place(row, by.1),
        place_link(by.0, by.1),
        Seq::<(MemAssert, IntFactSource)>::empty(),
    );
    let (own, all) = (
        MemAssert::Stores { view: v, target: row },
        MemAssert::Stores { view: v, target: t },
    );
    assert(neg1(const_term(-1)) == const_term(0)) by {
        reveal(neg1);
        assert(neg1(const_term(-1)).linear.terms =~= lin_c(0).terms);
        assert(neg1(const_term(-1)).linear.stride_terms =~= lin_c(0).stride_terms);
        assert(neg1(const_term(-1)).words =~= const_term(0).words);
    }
    let (a0, a1) = (restrict(all, const_term(-1)), restrict(all, const_term(0)));
    lemma_same_trans(args, b, own, c);
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env|
        holds(cx, m, args, names, b, env) && facts_live(none, c, m, args) implies #[trigger] holds(
        cx,
        m,
        args,
        names,
        own,
        env,
    ) by {
        reveal(trans_ok);
    }
    assert(trans_ok(args, b, a0, none, c)) by {
        reveal(trans_ok);
        assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, a0, env) || (holds(cx, m, args, names, b, env) && facts_live(
                none,
                c,
                m,
                args,
            ) ==> holds(cx, m, args, names, a0, env)) by {
            if holds(cx, m, args, names, b, env) && facts_live(none, c, m, args) {
                assert(holds(cx, m, args, names, own, env));
                lemma_by_number(ReadContext { cx, args, names, env }, m, v, (row, t), -1);
            }
        }
    }
    assert(trans_named_ok(args, b, a1, none, c, l)) by {
        reveal(trans_named_ok);
        assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, a1, env) || (holds(cx, m, args, names, b, env) && facts_live(
                none,
                c,
                m,
                args,
            ) && link_holds(l, m, args, names) ==> holds(cx, m, args, names, a1, env)) by {
            if holds(cx, m, args, names, b, env) && facts_live(none, c, m, args) && link_holds(
                l,
                m,
                args,
                names,
            ) {
                assert(holds(cx, m, args, names, own, env));
                lemma_other_name(cx, m, args, names, env, (v, row), by);
                lemma_by_number(ReadContext { cx, args, names, env }, m, v, (t, t), 0);
            }
        }
    }
}

/// **The query has a source**: what the unit before stored under the row's name, and the link of
/// the two names, which the rule on names gives.
proof fn lemma_query_found(
    d: Deployment,
    at: (nat, int),
    v: View,
    row: TargetName,
    s: ValSrc,
    b: MemAssert,
    by: (u64, PlaceTables),
)
    requires
        val_src_ok(d, at.0, at.1, b, s),
        forall|args: Args| #[trigger]
            args_ok(d, at.0, args) ==> vals_quiet(d, at.0, args, src_lo(s), at.1, b),
        same_read(MemAssert::Stores { view: v, target: row }, b),
        v.rank >= 1 && v.bounds.len() >= 1 && v.bounds[0] == scaled_param(1, by.0),
        row.group == const_term(-2) && row.index == dim_term(0),
        reaching_defs_int_ok(d) ==> links_ok(d, at.0, at.1, place_link(by.0, by.1)),
    ensures
        pieces_found(d, at.0, at.1, MemAssert::Stores { view: v, target: by_place(row, by.1) }),
{
    let ((q, c), a) = (at, MemAssert::Stores { view: v, target: by_place(row, by.1) });
    let (gl, p): ((Affine, NameLink), ValPiece) = (
        (const_term(-1), place_link(by.0, by.1)),
        (s, Seq::empty(), b),
    );
    reveal(pieces_found);
    assert forall|args: Args| #[trigger] args_ok(d, q, args) implies {
        ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(d, q, args, c, a, gs, ps)
        ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
            two_named(d, q, args, c, a, gl, ps)
    } by {
        assert(vals_quiet(d, q, args, src_lo(s), c, b));
        lemma_plain_carry(d, q, args, c, b, s);
        lemma_query_trans(args, v, row, b, by, c);
        assert(piece_ok(d, q, args, c, restrict(a, gl.0), p)) by {
            reveal(piece_ok);
        }
        assert(gl.0.linear.stride_terms.len() == 0);
        assert(two_named(d, q, args, c, a, gl, (p, p))) by {
            reveal(two_named);
        }
    }
}

// ---------------------------------------------------------------- The check
/// The output of an earlier unit that stores the query under the name `row`, if there is one, and
/// whether every unit between it and the reader leaves it alone.
fn query_source(
    d: &DeploymentData,
    rd: &ReadAt,
    (v, row): (&ViewData, &TargetData),
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Option<Result<Ghost<(ValSrc, MemAssert)>, Refusal>>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r matches Some(Ok(from)) ==> {
            &&& val_src_ok(d.den(), rd.q as nat, rd.c as int, from@.1, from@.0)
            &&& forall|args: Args| #[trigger]
                args_ok(d.den(), rd.q as nat, args) ==> vals_quiet(
                    d.den(),
                    rd.q as nat,
                    args,
                    src_lo(from@.0),
                    rd.c as int,
                    from@.1,
                )
            &&& same_read(stores_den(*v, *row), from@.1)
        },
{
    let (q, c, at) = (rd.q, rd.c, rd.at);
    let f = &d.plans[q].frame;
    let (u, o) = find_same(d, q, c, v, row, steps)?;
    let (vb, tb, lo) = (
        &contract_at(d, q, u).outputs[o].view,
        &d.plans[q].units[u].binding.outputs[o],
        u + 1,
    );
    if !check_view_fits(f, vb, steps) || !name_fits_x(f, vb, tb, steps) {
        return Some(Err(refuse_outside(q, at)));
    }
    if let Err(e) = check_units_disjoint(d, q, wix, (lo, c), (vb, tb), at, steps) {
        return Some(Err(e));
    }
    let ghost from = (ValSrc::Out(u as nat, o as nat), stores_den(*vb, *tb));
    proof {
        reveal(src_lo);
        reveal(stores_den);
        lemma_out_src(*d, q as nat, u as nat, o as nat, c as int, (*vb, *tb));
        lemma_units_disjoint(*d, q as nat, lo as int, c as int, *vb, *tb);
    }
    Some(Ok(Ghost(from)))
}

/// **A query that its unit names by the row's place**: `None` where the read is no such query, or
/// no earlier output stores it under the row's name; else whether every unit between leaves it
/// alone.
pub fn check_query(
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
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r matches Some(Ok(())) ==> pieces_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            stores_den(*v, *t),
        ),
{
    let (q, c) = (rd.q, rd.c);
    let p = rd.at.1;
    match rd.at.0 {
        Some(u) if u == c && c < d.plans[q].units.len() => {},
        _ => return None,
    }
    let (k, bd, f) = (contract_at(d, q, c), &d.plans[q].units[c].binding, &d.plans[q].frame);
    if k.events.is_empty() || p >= k.inputs.len() || p >= bd.inputs.len() || t.pin.is_some()
        || !target_eq(t, &bd.inputs[p]) {
        return None;
    }
    let (x, w, own) = port_by_place(rd.ns, (k, bd), p, f, steps)?;
    if v.rank == 0 || v.bounds.is_empty() || !linear_eq(&v.bounds[0], &k.items.linear) {
        return None;
    }
    let row = TargetData {
        node: NodeIdData { base: NodeIx(t.node.base.0), sub: t.node.sub },
        group: affine_no_word_data(constant_data(-2)),
        index: affine_no_word_data(one_coordinate_data(0, 1, 0)),
        element: affine_no_word_data(one_coordinate_data(0, 1, 2)),
        pin: None,
    };
    if !const_is(&row.group, -2) || !dim_is(&row.index, 0) || !affine_eq(&row.element, &t.element) {
        return None;
    }
    let from = match query_source(d, rd, (v, &row), wix, steps)? {
        Ok(from) => from,
        Err(e) => return Some(Err(e)),
    };
    proof {
        let (dd, s, b, by) = (d.den(), from@.0, from@.1, (x.token_count_param, w));
        reveal(stores_den);
        lemma_unit_den(*d, q as nat, c as int);
        assert(t.den() == by_place(row.den(), w));
        assert(v.den().rank == v.rank && v.den().bounds.len() == v.bounds@.len()
            && v.den().bounds[0] == v.bounds@[0].den()) by {
            reveal(ViewData::den);
        }
        if reaching_defs_int_ok(dd) {
            reveal(links_ready);
            lemma_place_links(
                dd,
                q as nat,
                c as int,
                (x.form(), w),
                (p as int, own.0 as int, own.1 as int),
                (*k, *f),
            );
        }
        lemma_query_found(dd, (q as nat, c as int), v.den(), row.den(), s, b, by);
    }
    Some(Ok(()))
}

} // verus!
