//! What lasts to the end of a plan: a buffer that no unit from `c` on writes holds, at the plan's
//! end, the bytes it held before unit `c` (`buffer_lasts`), and a term whose index words lie in
//! such buffers has one value at both (`term_lasts`). The upload's tables of row starts and lengths
//! are such buffers after the first units, so a sentence about them that holds before the last
//! attention unit holds at the plan's exit facts too.
//!
//! `buffer_lasts_x` asks the plan's index of writers whether a unit from `c` on writes a tile of
//! the buffer. Where the index cannot say no, it lists the tiles that each event from `c` on writes
//! against the buffer's, as `only_upload` does for a whole plan. `lemma_untouched` is the record's
//! side: a byte that no event from a unit on stores is the same at the record's exit.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::bounds::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::int_pass::*;
use coral_plan_analysis::lists::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::{lemma_quiet_misses_buffer, lemma_quiet_view};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::order::Access;
use coral_plan_ir::place::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::{den_ok, lemma_den_terms};
#[cfg(verus_keep_ghost)]
use crate::reach_values::{lemma_events_ran, mem_at};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use crate::values_index::{units_skip_x, WriterIndex};
#[cfg(verus_keep_ghost)]
use crate::{
    values_index::{event_skips, index_ok, writes_listed},
    values_src::unit_contract,
};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::model::eval::{Env, EvaluationContext};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- A byte that no event stores
/// No event of unit `from` or a later one stores byte `x`.
#[verifier::opaque]
pub open spec fn untouched_from(st: PlanInvocation, from: int, x: Addr) -> bool {
    forall|w: int, j: int|
        from <= w < st.units.len() && 0 <= j < st.units[w].events.len() ==> !(
        #[trigger] st.units[w].events[j]).stores.contains(x)
}

/// A record whose events each kept to their contract.
#[verifier::opaque]
pub open spec fn record_ran(d: Deployment, st: PlanInvocation) -> bool {
    invocation_shape_ok(d, st) && events_physical_ok(d, st) && events_int_pre(d, st)
}

/// The byte is unchanged over the first `n` events of unit `w`.
proof fn lemma_over_events(d: Deployment, st: PlanInvocation, from: int, w: int, n: int, x: Addr)
    requires
        record_ran(d, st),
        untouched_from(st, from, x),
        0 <= from <= w < st.units.len(),
        1 <= n <= st.units[w].events.len(),
        event_chain_ok(st.units[w]),
    ensures
        agree_on(entry(st.units[w]), st.units[w].events[n - 1].m1, iset![x]),
    decreases n,
{
    let e = st.units[w].events[n - 1];
    assert(event_ok(contract_of(d, st.plan, w).events[n - 1], st.args, e) && ints_hold(
        contract_of(d, st.plan, w).events[n - 1].int_pre,
        e.m0,
        st.args,
    )) by {
        reveal(record_ran);
    }
    assert(e.stores.complement().contains(x)) by {
        reveal(untouched_from);
    }
    if n > 1 {
        lemma_over_events(d, st, from, w, n - 1, x);
        assert(st.units[w].events[n - 2].m1 == e.m0);
        assert(iset![x].contains(x));
    }
}

/// The byte is unchanged from the start of unit `from` to the end of unit `w`.
proof fn lemma_over_units(d: Deployment, st: PlanInvocation, from: int, w: int, x: Addr)
    requires
        record_ran(d, st),
        untouched_from(st, from, x),
        0 <= from <= w < st.units.len(),
    ensures
        agree_on(entry(st.units[from]), exit(st.units[w]), iset![x]),
    decreases w,
{
    assert(event_chain_ok(st.units[w]) && (w > from ==> exit(st.units[w - 1]) == entry(
        st.units[w],
    ))) by {
        reveal(record_ran);
        assert(st.units[w].args == st.args);
        if w > from {
            assert(exit(st.units[w - 1]) == entry(st.units[w - 1 + 1]));
        }
    }
    lemma_over_events(d, st, from, w, st.units[w].events.len() as int, x);
    assert(iset![x].contains(x));
    if w > from {
        lemma_over_units(d, st, from, w - 1, x);
    }
}

/// **Bytes that no event from unit `from` on stores are the same at the record's exit.**
pub proof fn lemma_untouched(d: Deployment, st: PlanInvocation, from: int, s: ISet<Addr>)
    requires
        record_ran(d, st),
        0 <= from < st.units.len(),
        forall|x: Addr| #[trigger] s.contains(x) ==> untouched_from(st, from, x),
    ensures
        agree_on(entry(st.units[from]), invocation_exit(st), s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies {
        let (a, b) = (entry(st.units[from]), invocation_exit(st));
        (a.bytes.contains_key(x) <==> b.bytes.contains_key(x)) && (a.bytes.contains_key(x)
            ==> a.bytes[x] == b.bytes[x])
    } by {
        lemma_over_units(d, st, from, st.units.len() - 1, x);
        assert(iset![x].contains(x));
    }
}

// ---------------------------------------------------------------- What the check gives
/// **Buffer `b` of plan `q` lasts from unit `c`**: in every record of the plan that the premises
/// admit, its bytes before unit `c` are its bytes at the record's exit.
#[verifier::opaque]
pub open spec fn buffer_lasts(d: Deployment, q: nat, c: int, b: BufferId) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q ==> agree_on(
            mem_at(st, c),
            invocation_exit(st),
            buffer_bytes(st.args, d.plans[q as int].frame, b),
        )
}

/// **Term `a` lasts from unit `c`**: at every point of the box `bs` it has one value, or none,
/// before unit `c` and at the record's exit.
#[verifier::opaque]
pub open spec fn term_lasts(d: Deployment, q: nat, c: int, bs: Seq<Linear>, a: Affine) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env, pt: Point|
        #![trigger reach_premises(d, w, st, env), at_box(st.args, pt, bs)]
        reach_premises(d, w, st, env) && st.plan == q && at_box(st.args, pt, bs) ==> eval_affine(
            mem_at(st, c),
            st.args,
            pt,
            a,
        ) == eval_affine(invocation_exit(st), st.args, pt, a)
}

/// No event of unit `c` or a later one writes a tile of `ts`.
#[verifier::opaque]
spec fn quiet_from(d: DeploymentData, q: int, c: int, ts: Seq<usize>) -> bool {
    let p = d.plans@[q];
    forall|u: int, j: int|
        c <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() ==> #[trigger] event_quiet(
            p.frame,
            d.contracts@[p.units@[u].contract.0 as int],
            j,
            ts,
        ) || event_skips(p.frame, d.contracts@[p.units@[u].contract.0 as int], j, ts)
}

/// Units that write on other tiles write none of `ts`.
proof fn lemma_skips_from(d: DeploymentData, q: int, c: int, ts: Seq<usize>)
    requires
        forall|u: int, j: int|
            c <= u < d.plans@[q].units@.len() && 0 <= j < unit_contract(d, q, u).events@.len()
                ==> #[trigger] event_skips(d.plans@[q].frame, unit_contract(d, q, u), j, ts),
    ensures
        quiet_from(d, q, c, ts),
{
    let p = d.plans@[q];
    assert forall|u: int, j: int|
        c <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() implies #[trigger] event_quiet(
    p.frame, d.contracts@[p.units@[u].contract.0 as int], j, ts) || event_skips(
        p.frame,
        d.contracts@[p.units@[u].contract.0 as int],
        j,
        ts,
    ) by {
        assert(event_skips(p.frame, unit_contract(d, q, u), j, ts));
    }
    reveal(quiet_from);
}

/// An event whose write views its own start facts keep in their buffers, and that lie on listed
/// tiles that are none of `ts`, writes no byte of the buffer `b` that `ts` lists.
proof fn lemma_skipped_misses_buffer(
    dx: DeploymentData,
    q: int,
    e: EventData,
    tb: (Seq<usize>, Seq<usize>, int),
    args: Args,
    m: Mem,
)
    requires
        0 <= q < dx.plans@.len(),
        q < dx.den().plans.len(),
        dx.den().plans[q].frame == dx.plans@[q].frame.den(),
        args_ok(dx.den(), q as nat, args),
        0 <= tb.2 < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, tb.1, tb.2),
        writes_listed(dx.plans@[q].frame, e, tb.0),
        apart(tb.0, tb.1),
        ints_hold(e.den().int_pre, m, args),
    ensures
        views_write_bytes(m, args, e.den().writes).disjoint(
            buffer_bytes(args, dx.den().plans[q].frame, BufferId(tb.2 as nat)),
        ),
{
    reveal(writes_listed);
    reveal(views_write_bytes);
    reveal(EventData::den);
    let ((ws, ts, b), c) = (tb, e.den());
    let bb = buffer_bytes(args, dx.den().plans[q].frame, BufferId(b as nat));
    assert forall|x: Addr|
        !(views_write_bytes(m, args, c.writes).contains(x) && bb.contains(x)) by {
        if views_write_bytes(m, args, c.writes).contains(x) && bb.contains(x) {
            let i = choose|i: int|
                0 <= i < c.writes.len() && #[trigger] view_write_bytes(
                    m,
                    args,
                    c.writes[i],
                ).contains(x);
            assert(c.writes[i] == e.writes@[i].den());
            assert(view_fits_pre(dx.plans@[q].frame, e.writes@[i], e.int_pre@));
            lemma_quiet_view(dx, q, (e, i), ws, (ts, b), args, m);
        }
    }
}

/// A byte of the buffer is stored by no event from unit `c` on.
proof fn lemma_quiet_byte(
    dx: DeploymentData,
    q: int,
    c: int,
    ts: Seq<usize>,
    b: int,
    st: PlanInvocation,
    x: Addr,
)
    requires
        den_ok(dx, q),
        0 <= b < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, ts, b),
        quiet_from(dx, q, c, ts),
        0 <= c,
        record_ran(dx.den(), st),
        invocation_args_ok(dx.den(), st),
        st.plan == q,
        buffer_bytes(st.args, dx.den().plans[q].frame, BufferId(b as nat)).contains(x),
    ensures
        untouched_from(st, c, x),
{
    reveal(untouched_from);
    let (d, p) = (dx.den(), dx.plans@[q]);
    assert(st.units.len() == p.units@.len()) by {
        reveal(record_ran);
        reveal(PlanData::den);
    }
    assert forall|w: int, j: int|
        c <= w < st.units.len() && 0 <= j < st.units[w].events.len() implies !(
    #[trigger] st.units[w].events[j]).stores.contains(x) by {
        lemma_den_terms(dx, q, w, j);
        let (k, e) = (dx.contracts@[p.units@[w].contract.0 as int], st.units[w].events[j]);
        let ce = contract_of(d, st.plan, w).events[j];
        assert(st.units[w].events.len() == k.events@.len() && event_ok(ce, st.args, e) && ints_hold(
            ce.int_pre,
            e.m0,
            st.args,
        )) by {
            reveal(record_ran);
            assert(event_chain_ok(st.units[w]));
        }
        assert(event_quiet(p.frame, k, j, ts) || event_skips(p.frame, k, j, ts)) by {
            reveal(quiet_from);
        }
        if event_quiet(p.frame, k, j, ts) {
            reveal(event_quiet);
            lemma_quiet_misses_buffer(dx, q, k.events@[j], ts, b, st.args, e.m0);
        } else {
            reveal(event_skips);
            let ws = choose|ws: Seq<usize>| #[trigger]
                writes_listed(p.frame, k.events@[j], ws) && apart(ws, ts);
            lemma_skipped_misses_buffer(dx, q, k.events@[j], (ws, ts, b), st.args, e.m0);
        }
    }
}

proof fn lemma_buffer_lasts(dx: DeploymentData, q: int, c: int, ts: Seq<usize>, b: int)
    requires
        den_ok(dx, q),
        0 <= b < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, ts, b),
        quiet_from(dx, q, c, ts),
        0 <= c < dx.plans@[q].units@.len(),
        reaching_defs_int_ok(dx.den()),
    ensures
        buffer_lasts(dx.den(), q as nat, c, BufferId(b as nat)),
{
    reveal(den_ok);
    reveal(buffer_lasts);
    let d = dx.den();
    lemma_den_terms(dx, q, c, 0);
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies agree_on(
        mem_at(st, c),
        invocation_exit(st),
        buffer_bytes(st.args, d.plans[q].frame, BufferId(b as nat)),
    ) by {
        lemma_events_ran(w, d, st, env);
        assert(record_ran(d, st)) by {
            reveal(record_ran);
        }
        let s = buffer_bytes(st.args, d.plans[q].frame, BufferId(b as nat));
        assert forall|x: Addr| #[trigger] s.contains(x) implies untouched_from(st, c, x) by {
            lemma_quiet_byte(dx, q, c, ts, b, st, x);
        }
        lemma_untouched(d, st, c, s);
        reveal(mem_at);
    }
}

/// The same of a plan whose bounds were checked.
proof fn lemma_lasts_from(d: DeploymentData, q: int, c: int, ts: Seq<usize>, b: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        0 <= b < d.plans@[q].frame.buffers@.len(),
        run_listed(d.plans@[q].frame, ts, b),
        quiet_from(d, q, c, ts),
        0 <= c < d.plans@[q].units@.len(),
    ensures
        reaching_defs_int_ok(d.den()) ==> buffer_lasts(d.den(), q as nat, c, BufferId(b as nat)),
{
    if reaching_defs_int_ok(d.den()) {
        assert(den_ok(d, q)) by {
            reveal(den_ok);
            assert forall|w: int| 0 <= w < d.plans@[q].units@.len() implies (
            #[trigger] d.plans@[q].units@[w]).contract.0 < d.contracts@.len() by {
                lemma_bounds_unit(d, q, w);
            }
        }
        lemma_buffer_lasts(d, q, c, ts, b);
    }
}

/// A term whose words each lie in a buffer that lasts.
proof fn lemma_term_lasts(dx: DeploymentData, q: int, c: int, bs: Seq<Linear>, a: AffineData)
    requires
        0 <= q < dx.plans@.len(),
        words_fit(dx.plans@[q].frame, a, bs),
        forall|k: int|
            0 <= k < a.words@.len() ==> buffer_lasts(
                dx.den(),
                q as nat,
                c,
                BufferId((#[trigger] a.words@[k]).1.buffer.0 as nat),
            ),
    ensures
        term_lasts(dx.den(), q as nat, c, bs, a.den()),
{
    reveal(term_lasts);
    let (d, f) = (dx.den(), dx.plans@[q].frame);
    assert(d.plans[q].frame == f.den()) by {
        reveal(PlanData::den);
    }
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env, pt: Point|
        #![trigger reach_premises(d, w, st, env), at_box(st.args, pt, bs)]
        reach_premises(d, w, st, env) && st.plan == q && at_box(
            st.args,
            pt,
            bs,
        ) implies eval_affine(mem_at(st, c), st.args, pt, a.den()) == eval_affine(
        invocation_exit(st),
        st.args,
        pt,
        a.den(),
    ) by {
        let (m0, m1) = (mem_at(st, c), invocation_exit(st));
        lemma_frame_params(d, q as nat, st.args, f);
        assert forall|x: Addr| #[trigger] affine_reads(st.args, pt, a.den()).contains(x) implies (
        m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x)
            ==> m0.bytes[x] == m1.bytes[x]) by {
            let k = choose|k: int|
                0 <= k < a.den().words.len() && #[trigger] word_bytes(
                    st.args,
                    pt,
                    a.den().words[k].1,
                ).contains(x);
            let y = a.words@[k].1;
            assert(a.den().words[k].1 == y.den());
            assert(buffer_wf(f, y.buffer.0 as int) && fits(
                f,
                y.buffer.0 as int,
                y.index.den(),
                bs,
                word_width(y.kind.den()) as int,
                word_width(y.kind.den()) as int,
            )) by {
                reveal(words_fit);
            }
            assert(buf_ready(st.args, f, y.buffer.0 as int));
            lemma_word_in(st.args, f, pt, y, bs);
            assert(buffer_lasts(d, q as nat, c, BufferId(y.buffer.0 as nat)));
            reveal(buffer_lasts);
        }
        lemma_affine_agree(m0, m1, st.args, pt, a.den());
    }
}

// ---------------------------------------------------------------- The check
/// **Buffer `b` lasts from unit `c` to the plan's end**, by the integer half of the reaching
/// definitions. False when an event from `c` on may write it.
pub fn buffer_lasts_x(
    d: &DeploymentData,
    q: usize,
    wix: &Option<WriterIndex>,
    c: usize,
    b: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        c < d.plans@[q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> buffer_lasts(
            d.den(),
            q as nat,
            c as int,
            BufferId(b as nat),
        ),
{
    let p = &d.plans[q];
    let f = &p.frame;
    if b >= f.buffers.len() || !buffer_ok(f, b) {
        return false;
    }
    let t = match tile_bases(f) {
        Some((bases, nt)) => Tiles { bases, nt },
        None => return false,
    };
    proof {
        reveal(tiles_ok);
    }
    let mut ts: Vec<usize> = Vec::new();
    list_run(f, &t.bases, t.nt, b, &mut ts, steps);
    if let Some(ix) = wix {
        if units_skip_x(d, q, ix, c, ts.as_slice(), steps) {
            proof {
                lemma_skips_from(*d, q as int, c as int, ts@);
                lemma_lasts_from(*d, q as int, c as int, ts@, b as int);
            }
            return true;
        }
    }
    let listed = d.contracts.len();
    let mut u: usize = c;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            *f == p.frame,
            tiles_ok(*f, t),
            listed == d.contracts@.len(),
            c <= u <= p.units@.len(),
            forall|w: int, j: int|
                c <= w < u && 0 <= j < d.contracts@[p.units@[w].contract.0 as int].events@.len()
                    ==> #[trigger] event_quiet(
                    p.frame,
                    d.contracts@[p.units@[w].contract.0 as int],
                    j,
                    ts@,
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let k = p.units[u].contract.0 as usize;
        assert(k < listed && k as int == p.units@[u as int].contract.0 as int);
        if !contract_quiet(f, &t, &d.contracts[k], &ts, steps) {
            return false;
        }
        u += 1;
    }
    proof {
        assert(quiet_from(*d, q as int, c as int, ts@)) by {
            reveal(quiet_from);
        }
        lemma_lasts_from(*d, q as int, c as int, ts@, b as int);
    }
    true
}

/// No event of the contract writes a tile of `ts`.
fn contract_quiet(
    f: &FrameData,
    t: &Tiles,
    k: &ContractData,
    ts: &Vec<usize>,
    steps: &mut u64,
) -> (r: bool)
    requires
        tiles_ok(*f, *t),
    ensures
        r ==> forall|j: int| 0 <= j < k.events@.len() ==> #[trigger] event_quiet(*f, *k, j, ts@),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            tiles_ok(*f, *t),
            j <= k.events@.len(),
            forall|i: int| 0 <= i < j ==> #[trigger] event_quiet(*f, *k, i, ts@),
        decreases k.events@.len() - j,
    {
        *steps = steps.saturating_add(1);
        let acc = match event_lists(f, t, &k.events[j], steps) {
            Some(acc) => acc,
            None => return false,
        };
        if !check_tile_lists_apart(&acc.writes, ts, steps) {
            return false;
        }
        proof {
            reveal(event_quiet);
            assert(event_listed(*f, acc, k.events@[j as int]));
        }
        j += 1;
    }
    true
}

/// **Term `a` lasts from unit `c` to the plan's end** over the box `bs`: each of its index words
/// stays inside its buffer, and each of those buffers lasts.
pub fn term_lasts_x(
    d: &DeploymentData,
    q: usize,
    wix: &Option<WriterIndex>,
    c: usize,
    bs: &Vec<LinearData>,
    a: &AffineData,
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        c < d.plans@[q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> term_lasts(
            d.den(),
            q as nat,
            c as int,
            linears_den(bs@),
            a.den(),
        ),
{
    if !check_words_fit(&d.plans[q].frame, a, bs, steps) {
        return false;
    }
    let buffers = d.plans[q].frame.buffers.len();
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            c < d.plans@[q as int].units@.len(),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
            buffers == d.plans@[q as int].frame.buffers@.len(),
            k <= a.words@.len(),
            forall|i: int|
                0 <= i < k && reaching_defs_int_ok(d.den()) ==> buffer_lasts(
                    d.den(),
                    q as nat,
                    c as int,
                    BufferId((#[trigger] a.words@[i]).1.buffer.0 as nat),
                ),
        decreases a.words@.len() - k,
    {
        let b = a.words[k].1.buffer.0;
        if b >= buffers as u64 || !buffer_lasts_x(d, q, wix, c, b as usize, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        if reaching_defs_int_ok(d.den()) {
            lemma_term_lasts(*d, q as int, c as int, linears_den(bs@), *a);
        }
    }
    true
}

} // verus!
