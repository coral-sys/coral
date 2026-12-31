//! The two names of a row at a plan's end. An exit fact states the pool under `(s, j)`, position
//! `j` of request `s`, and the step wrote its new rows under `(-2, t)`, so the exit needs the link
//! between the two (`own_name`) at the memory the plan ends with. An attention unit gives the link
//! where it starts. The link reads only the tables of row starts and lengths, and no unit from the
//! last attention unit on writes them, so it still holds at the end (`lasting`).
//!
//! A unit that reads a value with one row for each closed block of positions gives no link itself.
//! It takes the one of the plan's end: no unit from it on writes the tables, so what holds of them
//! at the end holds before it.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use crate::kept_links::LinkAsked;
use crate::lasting::*;
use crate::own_name::link_at_unit_x;
use crate::own_name_tables::{check_link_in_tables, find_link_in_tables};
use crate::values_alone::check_link_alone;
use crate::values_index::WriterIndex;
use crate::values_pieces::ReadAt;
#[cfg(verus_keep_ghost)]
use crate::{
    fact_spans::spans_ok,
    values_index::{index_ok, lemma_index_links},
};
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
#[cfg(verus_keep_ghost)]
use crate::values_src::contracts_named;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::{Env, EvaluationContext};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Every guard of the link and each of its four key terms lasts from unit `c`.
#[verifier::opaque]
spec fn link_lasts(d: Deployment, q: nat, c: int, l: NameLink) -> bool {
    &&& forall|k: int|
        0 <= k < l.guards.len() ==> term_lasts(d, q, c, l.bounds, #[trigger] l.guards[k])
    &&& term_lasts(d, q, c, l.bounds, l.from.0) && term_lasts(d, q, c, l.bounds, l.from.1)
    &&& term_lasts(d, q, c, l.bounds, l.to.0) && term_lasts(d, q, c, l.bounds, l.to.1)
}

/// **A link whose terms last holds at the plan's end** when it holds before unit `c`.
proof fn lemma_link_lasts(d: Deployment, q: nat, c: int, l: NameLink)
    requires
        links_ok(d, q, c, l),
        link_lasts(d, q, c, l),
        q < d.plans.len(),
    ensures
        links_ok(d, q, d.plans[q as int].units.len() as int, l),
{
    let n = d.plans[q as int].units.len() as int;
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies link_holds(
        l,
        mem_at(st, n),
        st.args,
        st.names,
    ) by {
        let (m0, m1) = (mem_at(st, c), invocation_exit(st));
        assert(mem_at(st, n) == m1) by {
            reveal(mem_at);
        }
        assert(link_holds(l, m0, st.args, st.names)) by {
            reveal(links_ok);
        }
        assert forall|pt: Point| #[trigger]
            in_box(st.args, pt, l.bounds.len(), l.bounds) && guards_hold(
                m1,
                st.args,
                pt,
                l.guards,
            ) implies link_at(l, m1, st.args, st.names, pt) by {
            lemma_same_point(d, q, c, l, (w, st, env), pt);
            assert(link_at(l, m0, st.args, st.names, pt)) by {
                reveal(link_holds);
            }
            reveal(link_at);
        }
        reveal(link_holds);
    }
    reveal(links_ok);
}

/// **A link that holds at the plan's end holds before unit `c`** when its terms last from there.
proof fn lemma_link_before(d: Deployment, q: nat, c: int, l: NameLink)
    requires
        links_ok(d, q, d.plans[q as int].units.len() as int, l),
        link_lasts(d, q, c, l),
        q < d.plans.len(),
    ensures
        links_ok(d, q, c, l),
{
    let n = d.plans[q as int].units.len() as int;
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies link_holds(
        l,
        mem_at(st, c),
        st.args,
        st.names,
    ) by {
        let (m0, m1) = (mem_at(st, c), invocation_exit(st));
        assert(mem_at(st, n) == m1) by {
            reveal(mem_at);
        }
        assert(link_holds(l, m1, st.args, st.names)) by {
            reveal(links_ok);
        }
        assert forall|pt: Point| #[trigger]
            in_box(st.args, pt, l.bounds.len(), l.bounds) && guards_hold(
                m0,
                st.args,
                pt,
                l.guards,
            ) implies link_at(l, m0, st.args, st.names, pt) by {
            lemma_same_point(d, q, c, l, (w, st, env), pt);
            assert(link_at(l, m1, st.args, st.names, pt)) by {
                reveal(link_holds);
            }
            reveal(link_at);
        }
        reveal(link_holds);
    }
    reveal(links_ok);
}

/// At a point of the box, the guards hold at both memories or at neither, and each key term has one
/// value.
proof fn lemma_same_point(
    d: Deployment,
    q: nat,
    c: int,
    l: NameLink,
    r: (EvaluationContext, PlanInvocation, Env),
    pt: Point,
)
    requires
        link_lasts(d, q, c, l),
        reach_premises(d, r.0, r.1, r.2),
        r.1.plan == q,
        in_box(r.1.args, pt, l.bounds.len(), l.bounds),
    ensures
        ({
            let (m0, m1, args) = (mem_at(r.1, c), invocation_exit(r.1), r.1.args);
            &&& guards_hold(m1, args, pt, l.guards) == guards_hold(m0, args, pt, l.guards)
            &&& eval_affine(m0, args, pt, l.from.0) == eval_affine(m1, args, pt, l.from.0)
            &&& eval_affine(m0, args, pt, l.from.1) == eval_affine(m1, args, pt, l.from.1)
            &&& eval_affine(m0, args, pt, l.to.0) == eval_affine(m1, args, pt, l.to.0)
            &&& eval_affine(m0, args, pt, l.to.1) == eval_affine(m1, args, pt, l.to.1)
        }),
{
    reveal(link_lasts);
    reveal(term_lasts);
    let (w, st, env) = r;
    let (m0, m1) = (mem_at(st, c), invocation_exit(st));
    assert(reach_premises(d, w, st, env) && at_box(st.args, pt, l.bounds));
    assert forall|k: int|
        #![trigger eval_affine(m0, st.args, pt, l.guards[k])]
        #![trigger eval_affine(m1, st.args, pt, l.guards[k])]
        0 <= k < l.guards.len() implies eval_affine(m0, st.args, pt, l.guards[k]) == eval_affine(
        m1,
        st.args,
        pt,
        l.guards[k],
    ) by {
        assert(term_lasts(d, q, c, l.bounds, l.guards[k]));
    }
}

/// Every term of the link lasts from unit `c`.
fn check_link_lasts(
    d: &DeploymentData,
    q: usize,
    wix: &Option<WriterIndex>,
    c: usize,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        c < d.plans@[q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> link_lasts(d.den(), q as nat, c as int, l.den()),
{
    let mut k: usize = 0;
    while k < l.guards.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            c < d.plans@[q as int].units@.len(),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
            k <= l.guards@.len(),
            forall|i: int|
                0 <= i < k && reaching_defs_int_ok(d.den()) ==> term_lasts(
                    d.den(),
                    q as nat,
                    c as int,
                    linears_den(l.bounds@),
                    (#[trigger] l.guards@[i]).den(),
                ),
        decreases l.guards@.len() - k,
    {
        if !term_lasts_x(d, q, wix, c, &l.bounds, &l.guards[k], steps) {
            return false;
        }
        k += 1;
    }
    let r = term_lasts_x(d, q, wix, c, &l.bounds, &l.from.0, steps) && term_lasts_x(
        d,
        q,
        wix,
        c,
        &l.bounds,
        &l.from.1,
        steps,
    ) && term_lasts_x(d, q, wix, c, &l.bounds, &l.to.0, steps) && term_lasts_x(
        d,
        q,
        wix,
        c,
        &l.bounds,
        &l.to.1,
        steps,
    );
    proof {
        reveal(link_lasts);
    }
    r
}

/// `link_at_end_x`, asked of the units: the last one that gives the link (`link_at_unit_x`) comes
/// after every write of the tables the link reads.
fn find_link_at_end(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    wix: &Option<WriterIndex>,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ns),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            q as nat,
            d.plans@[q as int].units@.len() as int,
            l.den(),
        ),
{
    let mut c: usize = d.plans[q].units.len();
    while c > 0
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            links_ready(*d, *ns),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
            c <= d.plans@[q as int].units@.len(),
        decreases c,
    {
        *steps = steps.saturating_add(1);
        c -= 1;
        if link_at_unit_x(d, ns, q, c, l, steps) {
            proof {
                reveal(links_ready);
            }
            let r = check_link_lasts(d, q, wix, c, l, steps);
            proof {
                assert(d.den().plans.len() == d.plans@.len() && d.den().plans[q as int].units.len()
                    == d.plans@[q as int].units@.len()) by {
                    reveal(PlanData::den);
                }
                if r && reaching_defs_int_ok(d.den()) {
                    lemma_link_lasts(d.den(), q as nat, c as int, l.den());
                }
            }
            return r;
        }
    }
    false
}

/// **The check of a name link at the plan's end**, sound (`links_ok` at the unit count): as the
/// plan's index was told before (`kept_links`), or as the units give it.
pub fn link_at_end_x(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    wix: &Option<WriterIndex>,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ns),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            q as nat,
            d.plans@[q as int].units@.len() as int,
            l.den(),
        ),
{
    let ix = match wix {
        Some(ix) => ix,
        None => return find_link_at_end(d, ns, q, wix, l, steps),
    };
    proof {
        lemma_index_links(*d, q as int, *ix);
    }
    if let Some(told) = ix.links.told(LinkAsked::Named, Ghost(*d), Ghost(q as int), l, steps) {
        return told;
    }
    let r = find_link_at_end(d, ns, q, wix, l, steps);
    ix.links.keep(LinkAsked::Named, Ghost(*d), Ghost(q as int), l, r);
    r
}

/// **The check of a name link before unit `c`**, or at the plan's end when `c` is the unit count.
/// The unit gives it, or it has it from the end, by the link's own rows ([`check_name_link`] asks
/// the units that read each row alone too). The link speaks of the memory before `c` alone: that
/// the rows still lie where the tables of that memory say is asked of their source.
pub fn link_own_x(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    wix: &Option<WriterIndex>,
    c: usize,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ns),
        c <= d.plans@[q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), q as nat, c as int, l.den()),
{
    if c >= d.plans[q].units.len() {
        return link_at_end_x(d, ns, q, wix, l, steps);
    }
    if link_at_unit_x(d, ns, q, c, l, steps) {
        return true;
    }
    link_at_end_x(d, ns, q, wix, l, steps) && check_link_before(d, ns, q, wix, c, l, steps)
}

/// **A link of the plan's end before unit `c`**: the units from it on write none of its tables.
pub(crate) fn check_link_before(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    wix: &Option<WriterIndex>,
    c: usize,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        links_ready(*d, *ns),
        c < d.plans@[q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
        reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            q as nat,
            d.plans@[q as int].units@.len() as int,
            l.den(),
        ),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), q as nat, c as int, l.den()),
{
    proof {
        reveal(links_ready);
    }
    let r = check_link_lasts(d, q, wix, c, l, steps);
    proof {
        assert(d.den().plans.len() == d.plans@.len() && d.den().plans[q as int].units.len()
            == d.plans@[q as int].units@.len()) by {
            reveal(PlanData::den);
        }
        if r && reaching_defs_int_ok(d.den()) {
            lemma_link_before(d.den(), q as nat, c as int, l.den());
        }
    }
    r
}

/// `link_at_end_x`, from the last unit that reads each row alone over a graph that reads whole
/// groups (`values_alone`).
fn find_link_alone_at_end(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            rd.q as nat,
            d.plans@[rd.q as int].units@.len() as int,
            l.den(),
        ),
{
    let q = rd.q;
    let mut c: usize = d.plans[q].units.len();
    while c > 0
        invariant
            q == rd.q && q < d.plans@.len(),
            contracts_named(*d, q as int),
            links_ready(*d, *rd.ns),
            spans_ok(*d, q as int, *rd.spans),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
            c <= d.plans@[q as int].units@.len(),
        decreases c,
    {
        *steps = steps.saturating_add(1);
        c -= 1;
        if check_link_alone(d, rd, c, l, wix, steps) {
            proof {
                reveal(links_ready);
            }
            let r = check_link_lasts(d, q, wix, c, l, steps);
            proof {
                assert(d.den().plans.len() == d.plans@.len() && d.den().plans[q as int].units.len()
                    == d.plans@[q as int].units@.len()) by {
                    reveal(PlanData::den);
                }
                if r && reaching_defs_int_ok(d.den()) {
                    lemma_link_lasts(d.den(), q as nat, c as int, l.den());
                }
            }
            return r;
        }
    }
    false
}

/// The same, each link asked once a plan: a no has looked at every port of the plan.
fn check_link_alone_at_end(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            rd.q as nat,
            d.plans@[rd.q as int].units@.len() as int,
            l.den(),
        ),
{
    let Some(ix) = wix else {
        return find_link_alone_at_end(d, rd, l, wix, steps);
    };
    let q = rd.q;
    proof {
        lemma_index_links(*d, q as int, *ix);
    }
    if let Some(told) = ix.links.told(LinkAsked::Alone, Ghost(*d), Ghost(q as int), l, steps) {
        return told;
    }
    let r = find_link_alone_at_end(d, rd, l, wix, steps);
    ix.links.keep(LinkAsked::Alone, Ghost(*d), Ghost(q as int), l, r);
    r
}

/// **The check of a name link before unit `rd.c`**, or at the plan's end when that is the unit
/// count: a unit shows it in the tables that it names, or in others that hold the same words there.
pub fn check_name_link(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    // The tables that units name themselves come first: most plans show every link there. A no of
    // the whole plan is kept, as are the answers from other tables. The search at the read itself
    // is for a read before the plan's end alone.
    check_link_known(d, rd, l, wix, steps) || check_link_in_tables(d, rd, l, wix, steps) || (rd.c
        < d.plans[rd.q].units.len() && find_link_in_tables(d, rd, l, wix, steps))
}

/// A name link in the very tables that a unit of the plan reads.
pub(crate) fn check_link_known(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    let (ns, q, c) = (rd.ns, rd.q, rd.c);
    if c < d.plans[q].units.len() {
        link_own_x(d, ns, q, wix, c, l, steps) || check_link_alone(d, rd, c, l, wix, steps)
    } else {
        link_own_x(d, ns, q, wix, c, l, steps) || check_link_alone_at_end(d, rd, l, wix, steps)
    }
}

} // verus!
