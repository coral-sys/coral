//! **A session of a deployment that has read the words of its steps has a run that covers them**,
//! by the plans' data (`lemma_words_can`). Before each host read a plan has the product that makes
//! the logits, the sampler and the copy to the host, one after the other. What the memory has to be
//! before each of them (`aims_of`) goes from one to the next, and ends in a block with the bytes
//! that the session read.
use super::brought::*;
use super::copied_out::*;
use super::bytes::*;
#[cfg(verus_keep_ghost)]
use super::homes::gpus;
use super::frame::*;
use super::last::*;
use super::met::*;
use super::rows::*;
use super::units::*;
use super::wished::*;
use coral_graph_rewrites::derived::*;
use coral_runtime_session::execution_state::serial::build::*;
use coral_runtime_session::execution_state::serial::can::*;
use coral_runtime_session::execution_state::serial::told::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_devices::host_reads::*;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::outputs::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What a step's words are
/// How many tokens the vocabulary of the sampler `s` has: as many as a row has logits.
pub open spec fn vocab_of(s: KernelContract) -> int {
    s.inputs[0].view.bounds[2].constant
}

/// How many rows of words the step of the sampler `s` has, with and without a request.
pub open spec fn rows_of(s: KernelContract) -> int {
    all_rows(s)->0.bounds[0].constant
}

/// How many rows of the step have a request.
pub open spec fn live_of(s: KernelContract, args: Args) -> int {
    match eval_linear(args, Seq::empty(), s.items.linear) {
        Some(n) => n,
        None => 0,
    }
}

/// The contract of the unit that is `back` units before the read of `t`.
pub open spec fn before(d: Deployment, t: Told, back: int) -> KernelContract {
    contract_of(d, t.plan, t.unit - back)
}

/// **What came back is tokens**: one 8-byte word for each row of the step, a token of the
/// vocabulary for each row with a request, and for another row a word that the sampler promises of
/// it, from -2 on.
pub open spec fn tokens_told(d: Deployment) -> spec_fn(Told) -> bool {
    |t: Told|
        {
            let s = before(d, t, 2);
            words_fit(t.bytes, vocab_of(s), rows_of(s), live_of(s, t.args))
        }
}

/// Some memory with the same bytes on the GPUs has all facts that the contract `k` asks.
#[verifier::opaque]
pub open spec fn facts_near(d: Deployment, k: KernelContract, args: Args, m: Mem) -> bool {
    exists|m0: Mem, g: Mem|
        #![trigger gpus_hold(d, m0, g), facts_there(k, args, m0)]
        gpus_hold(d, m, g) && gpus_hold(d, m0, g) && facts_there(k, args, m0)
}

/// **What the memory has to be before unit `u` of the step of the read `t`.** Before the sampler:
/// logits made for the words, where the sampler's facts can hold; elsewhere its contract asks
/// nothing.
pub open spec fn aims_of(d: Deployment) -> Aims {
    |t: Told, u: int|
        {
            let (l, s) = (before(d, t, 3), before(d, t, 2));
            if u == t.unit {
                |m: Mem| holds_at(m, t.src, t.bytes)
            } else if u == t.unit - 1 {
                |m: Mem| words_say(m, t.args, all_rows(s)->0, t.bytes)
            } else if u == t.unit - 2 {
                |m: Mem|
                    facts_near(d, s, t.args, m) ==> logits_say(
                        m,
                        t.args,
                        l.outputs[0].view,
                        vocab_of(s),
                        t.bytes,
                    )
            } else {
                |m: Mem| true
            }
        }
}

// ---------------------------------------------------------------- What the plans' data have shown
/// Unit `u` of plan `q` reads the host's memory for the session.
pub open spec fn reads_host(d: Deployment, q: nat, u: int) -> bool {
    exists|h: DeviceId, v: View| #[trigger] host_read_unit(d, q, u, h, v)
}

/// The last of the first `n` units of plan `q` that reads the host's memory, 0 where none does.
pub open spec fn last_read(d: Deployment, q: nat, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else if reads_host(d, q, n - 1) {
        n - 1
    } else {
        last_read(d, q, (n - 1) as nat)
    }
}

/// The host read of plan `q`.
pub open spec fn read_of(d: Deployment) -> spec_fn(nat) -> int {
    |q: nat| last_read(d, q, d.plans[q as int].units.len())
}

/// A unit that reads the host's memory is one of its plan's.
pub proof fn lemma_read_in_plan(d: Deployment, q: nat, u: int)
    requires
        reads_host(d, q, u),
    ensures
        0 <= u < d.plans[q as int].units.len(),
{
    let (h, v) = choose|h: DeviceId, v: View| #[trigger] host_read_unit(d, q, u, h, v);
    reveal(host_read_unit);
}

/// Where one of the first `n` units reads the host's memory, the last such unit does.
proof fn lemma_last_read(d: Deployment, q: nat, n: nat, u: int)
    requires
        reads_host(d, q, u) && 0 <= u < n,
    ensures
        reads_host(d, q, last_read(d, q, n)),
    decreases n,
{
    if !reads_host(d, q, n - 1) {
        lemma_last_read(d, q, (n - 1) as nat, u);
    }
}

/// **Unit `r` of plan `q` reads the words of a sampler, by the three units before it.**
#[verifier::opaque]
pub open spec fn read_known(sem: Sem, d: DeploymentData, q: int, r: int) -> bool {
    let dd = d.den();
    let (l, s, c, h) = (
        contract_of(dd, q as nat, r - 3),
        contract_of(dd, q as nat, r - 2),
        contract_of(dd, q as nat, r - 1),
        contract_of(dd, q as nat, r),
    );
    let (ps, n, rows) = (d.plans@[q].frame.params@, vocab_of(s), rows_of(s));
    &&& 3 <= r < d.plans@[q].units@.len() && n >= 0 && rows >= 0
    &&& is_gpu_unit(dd, q as nat, r - 3) && is_gpu_unit(dd, q as nat, r - 2) && is_gpu_unit(
        dd,
        q as nat,
        r - 1,
    )
    &&& makes_logits(sem, l, ps, n as nat)
    &&& chooses_words(sem, s, ps, l.outputs[0].view, n as nat, rows as nat)
    &&& s.items.words.len() == 0 && bound_reaches(s.items.linear, lin_c(rows), ps)
    &&& forall|j: int|
        0 <= j < l.events[0].int_pre.len() ==> s.events[0].int_pre.contains(
            #[trigger] l.events[0].int_pre[j],
        )
    &&& brings_block(sem.codecs, c, ps, all_rows(s)->0, h.events[0].reads[0], rows as nat)
}

/// Each host read of the deployment is known, and no plan has two.
#[verifier::opaque]
pub open spec fn reads_known(sem: Sem, d: DeploymentData) -> bool {
    &&& forall|q: nat, u: int|
        q < d.plans@.len() && #[trigger] reads_host(d.den(), q, u) ==> read_known(
            sem,
            d,
            q as int,
            u,
        )
    &&& forall|q: nat, u: int, u2: int|
        q < d.plans@.len() && #[trigger] reads_host(d.den(), q, u) && #[trigger] reads_host(
            d.den(),
            q,
            u2,
        ) ==> u == u2
}

// ---------------------------------------------------------------- From unit to unit
/// How many requests a step has does not depend on the memory.
proof fn lemma_live(m: Mem, args: Args, s: KernelContract)
    requires
        s.items.words.len() == 0,
    ensures
        item_count(m, args, s) == live_of(s, args),
{
    reveal_with_fuel(sum_words, 1);
}

/// And it is no more than the step has rows.
proof fn lemma_live_fits(args: Args, ps: Seq<Ivl>, s: KernelContract, rows: int)
    requires
        bound_reaches(s.items.linear, lin_c(rows), ps) && params_in(args, ps) && rows >= 0,
    ensures
        live_of(s, args) <= rows,
{
    let none: Point = Seq::empty();
    lemma_const_at(args, none, rows);
}

/// Two memories whose GPUs hold the same are alike there.
proof fn lemma_near_alike(d: Deployment, m0: Mem, m: Mem, g: Mem)
    requires
        gpus_hold(d, m0, g) && gpus_hold(d, m, g),
    ensures
        alike(m0, m, gpus(d.devices)),
{
    let near = gpus(d.devices);
    lemma_gpus_agree(d, m0, m, g, near);
    assert(bytes_on(near) =~= ISet::new(|a: Addr| near.contains(a.device)));
}

/// **A unit whose result is written down from a memory `m0` can go on so** from each memory `m`
/// whose GPUs hold the same.
proof fn lemma_gives(
    (d, q, u): (Deployment, nat, int),
    x: Written,
    (m0, m, g): (Mem, Mem, Mem),
    next: spec_fn(Mem) -> bool,
)
    requires
        x.right() && x.g == m0 && x.near == gpus(d.devices) && x.k == contract_of(d, q, u),
        gpus_hold(d, m0, g) && gpus_hold(d, m, g) && next(x.after(m)),
        x.k.events.len() == 1 && x.k.events.last().launches.len() <= 1 && stores_own(x.k),
    ensures
        can_give(x.sem, d, q, u, x.args, m, next),
{
    lemma_written_good(d, x, m0, g);
    assert(left_all(x.event())) by {
        reveal(holds_wanted);
    }
    assert forall|m2: Mem, g2: Mem|
        gpus_hold(d, m, g2) && #[trigger] gpus_hold(d, m2, g2) implies one_is_good(
        x.sem,
        x.k,
        x.args,
        x.event(),
        x.vals,
        m2,
    ) by {
        lemma_one_gpus(d, m, g, g2);
        assert(gpus_hold(d, m2, g));
    }
    lemma_unit_gives(x.sem, (d, q, u), x.args, (m, next), x.event(), x.vals);
}

/// What the lemmas of each unit take: the plans' data, and a read that the session made.
#[verifier::opaque]
spec fn read_there(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData, x: Told) -> bool {
    &&& all_shown(sem, d, ns, t) && outputs_in_writes(d.den()) && 0 <= x.plan < d.plans@.len()
    &&& read_known(sem, d, x.plan as int, x.unit) && args_ok(d.den(), x.plan, x.args)
    &&& tokens_told(d.den())(x) && x.src.len > 0 && x.bytes.len() == x.src.len
    &&& forall|m: Mem|
        x.src.addrs() == #[trigger] view_footprint(
            m,
            x.args,
            before(d.den(), x, 0).events[0].reads[0],
        )
}

/// **The logits' unit** goes on to logits that are made for the words.
proof fn lemma_to_sampler(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData, x: Told, m: Mem)
    requires
        read_there(sem, d, ns, t, x),
    ensures
        can_give(sem, d.den(), x.plan, x.unit - 3, x.args, m, aims_of(d.den())(x, x.unit - 2)),
{
    let (dd, q, u) = (d.den(), x.plan as int, x.unit - 3);
    let (l, s, next) = (before(dd, x, 3), before(dd, x, 2), aims_of(dd)(x, x.unit - 2));
    let (ps, n) = (d.plans@[q].frame.params@, vocab_of(s));
    reveal(read_there);
    assert(makes_logits(sem, l, ps, n as nat) && is_gpu_unit(dd, x.plan, u) && n >= 0 && forall|
        j: int,
    |
        0 <= j < l.events[0].int_pre.len() ==> s.events[0].int_pre.contains(
            #[trigger] l.events[0].int_pre[j],
        )) by {
        reveal(read_known);
    }
    assert(l.events.len() == 1 && l.body.len() > 0) by {
        reveal(makes_logits);
    }
    lemma_no_block(dd, x.plan, u);
    assert(s.events.len() == 1) by {
        reveal(read_known);
        reveal(chooses_words);
    }
    assert(0 <= u < d.plans@[q].units@.len()) by {
        reveal(read_known);
    }
    lemma_all_shown(sem, d, ns, t, q, u);
    lemma_shown_form(sem, d, ns, t, q, u, x.args);
    let g = lemma_gpus_there(dd, m);
    if exists|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(l, x.args, m0) {
        let m0 = choose|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(l, x.args, m0);
        let at = lemma_shown_starts(sem, d, ns, t, q, u, x.args, m0);
        let w = lemma_logits(sem, l, ps, at, gpus(dd.devices), n as nat, x.bytes);
        lemma_near_alike(dd, m0, m, g);
        assert(next(w.after(m)));
        lemma_gives((dd, x.plan, u), w, (m0, m, g), next);
    } else {
        assert(!facts_near(dd, s, x.args, m)) by {
            reveal(facts_near);
            if facts_near(dd, s, x.args, m) {
                let (m0, g0) = choose|m0: Mem, g0: Mem|
                    #![trigger gpus_hold(dd, m0, g0), facts_there(s, x.args, m0)]
                    gpus_hold(dd, m, g0) && gpus_hold(dd, m0, g0) && facts_there(s, x.args, m0);
                lemma_one_gpus(dd, m, g, g0);
                lemma_facts_asked(l, s, x.args, m0);
            }
        }
        lemma_idle_good(sem, dd, l, x.args, g);
        assert forall|m2: Mem, g2: Mem|
            gpus_hold(dd, m, g2) && #[trigger] gpus_hold(dd, m2, g2) implies one_is_good(
            sem,
            l,
            x.args,
            written_idle(),
            IMap::empty(),
            m2,
        ) by {
            lemma_one_gpus(dd, m, g, g2);
            assert(gpus_hold(dd, m2, g));
        }
        assert(apply(m, written_idle()).bytes =~= m.bytes);
        assert(apply(m, written_idle()) == m);
        lemma_unit_gives(sem, (dd, x.plan, u), x.args, (m, next), written_idle(), IMap::empty());
    }
}

/// Where all facts of the sampler hold, so do those of the logits' unit: the sampler asks each of
/// them too.
proof fn lemma_facts_asked(l: KernelContract, s: KernelContract, args: Args, m: Mem)
    requires
        facts_there(s, args, m) && l.events.len() == 1 && s.events.len() == 1,
        forall|j: int|
            0 <= j < l.events[0].int_pre.len() ==> s.events[0].int_pre.contains(
                #[trigger] l.events[0].int_pre[j],
            ),
    ensures
        facts_there(l, args, m),
{
    let (a, b) = (l.events[0].int_pre, s.events[0].int_pre);
    assert(ints_hold(b, m, args));
    assert forall|j: int| 0 <= j < a.len() implies !(a[j] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] a[j],
        IMap::empty(),
    ) by {
        assert(b.contains(a[j]));
        let i = choose|i: int| 0 <= i < b.len() && b[i] == a[j];
        assert(holds(no_codecs(), m, args, IMap::empty(), b[i], IMap::empty()));
    }
    assert(ints_hold(a, m, args));
}

/// **The sampler** goes on to the words that were read, in every row.
proof fn lemma_to_copy(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData, x: Told, m: Mem)
    requires
        read_there(sem, d, ns, t, x) && aims_of(d.den())(x, x.unit - 2)(m),
    ensures
        can_give(sem, d.den(), x.plan, x.unit - 2, x.args, m, aims_of(d.den())(x, x.unit - 1)),
{
    let (dd, q, u) = (d.den(), x.plan as int, x.unit - 2);
    let (l, s, next) = (before(dd, x, 3), before(dd, x, 2), aims_of(dd)(x, x.unit - 1));
    let (ps, n, rows) = (d.plans@[q].frame.params@, vocab_of(s), rows_of(s));
    let v = l.outputs[0].view;
    reveal(read_there);
    assert(chooses_words(sem, s, ps, v, n as nat, rows as nat) && is_gpu_unit(dd, x.plan, u) && n
        >= 0 && rows >= 0 && s.items.words.len() == 0 && bound_reaches(
        s.items.linear,
        lin_c(rows),
        ps,
    ) && 0 <= u < d.plans@[q].units@.len()) by {
        reveal(read_known);
    }
    assert(s.events.len() == 1 && s.body.len() > 0 && all_rows(s) is Some && all_rows(
        s,
    )->0.bounds[0] == lin_c(rows)) by {
        reveal(chooses_words);
    }
    lemma_no_block(dd, x.plan, u);
    lemma_all_shown(sem, d, ns, t, q, u);
    lemma_shown_form(sem, d, ns, t, q, u, x.args);
    lemma_live_fits(x.args, ps, s, rows);
    let g = lemma_gpus_there(dd, m);
    let near = gpus(dd.devices);
    if exists|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(s, x.args, m0) {
        let m0 = choose|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(s, x.args, m0);
        assert(facts_near(dd, s, x.args, m)) by {
            reveal(facts_near);
        }
        lemma_near_alike(dd, m0, m, g);
        lemma_logits_alike(sem, s, ps, x.args, near, v, (n as nat, rows as nat), (m0, m), x.bytes);
        let at = lemma_shown_starts(sem, d, ns, t, q, u, x.args, m0);
        lemma_live(m0, x.args, s);
        let w = lemma_words(sem, s, ps, at, near, v, n as nat, rows as nat, x.bytes);
        assert(next(w.after(m)));
        lemma_gives((dd, x.plan, u), w, (m0, m, g), next);
    } else {
        lemma_words_unasked(sem, (dd, x.plan, u), x.args, (m, g), x.bytes, next);
    }
}

/// Memories that are alike on the GPUs have the same logits there.
proof fn lemma_logits_alike(
    sem: Sem,
    s: KernelContract,
    ps: Seq<Ivl>,
    args: Args,
    near: ISet<DeviceId>,
    v: View,
    (n, rows): (nat, nat),
    (m0, m): (Mem, Mem),
    b: Seq<u8>,
)
    requires
        chooses_words(sem, s, ps, v, n, rows) && contract_on(args, near, s) && alike(m0, m, near),
        logits_say(m, args, v, n as int, b),
    ensures
        logits_say(m0, args, v, n as int, b),
{
    let q = s.inputs[0];
    assert(s.inputs.len() == 3 && q.view.guards == v.guards && q.view.cells == v.cells
        && q.view.bounds == v.bounds && q.view.rank == v.rank && v.cells.len() == 1) by {
        reveal(chooses_words);
    }
    assert(port_on(args, near, q)) by {
        reveal(contract_on);
    }
    reveal(port_on);
    reveal(view_on);
    assert forall|pt: Point| #[trigger] point_ok(m0, args, v, pt) implies cell_value(
        m0,
        args,
        pt,
        v.cells[0],
    ) == Some(logit_at(b, n as int, pt)) by {
        lemma_guards_alike(m0, m, args, near, pt, v.guards);
        lemma_cell_alike(m0, m, args, near, pt, v.cells, 0);
        assert(point_ok(m, args, v, pt));
        reveal(logits_say);
    }
    reveal(logits_say);
}

/// **Where the sampler's facts hold in no memory with these bytes on the GPUs, its contract asks
/// nothing**, and it can store the words all the same.
proof fn lemma_words_unasked(
    sem: Sem,
    (d, q, u): (Deployment, nat, int),
    args: Args,
    (m, g): (Mem, Mem),
    b: Seq<u8>,
    next: spec_fn(Mem) -> bool,
)
    requires
        ({
            let k = contract_of(d, q, u);
            &&& formed(k) && k.events.len() == 1 && k.events.last().launches.len() <= 1
            &&& all_rows(k) is Some && rows_placed(k, args)
            &&& forall|m0: Mem| #[trigger] gpus_hold(d, m0, g) ==> !facts_there(k, args, m0)
            &&& forall|m2: Mem| #[trigger] next(m2) == words_say(m2, args, all_rows(k)->0, b)
        }),
        gpus_hold(d, m, g),
    ensures
        can_give(sem, d, q, u, args, m, next),
{
    let k = contract_of(d, q, u);
    let (w, want) = (all_rows(k)->0, stored_words(b));
    let vs = seq![w];
    assert(k.outputs.len() == 1);
    lemma_out_view(k, 0);
    lemma_rows_apart(m, args, w);
    assert(fits(vs, want)) by {
        assert forall|o: int, pt: Point| 0 <= o < vs.len() implies (#[trigger] want(o, pt)).len()
            == vs[o].cells[0].dtype.width by {
            assert(o == 0);
        }
    }
    let m1 = lemma_bytes_written(m, args, vs, want);
    let x = EventExecution { m0: m, m1, loads: ISet::empty(), stores: all_bytes(m, args, vs) };
    assert forall|m2: Mem, g2: Mem|
        gpus_hold(d, m, g2) && #[trigger] gpus_hold(d, m2, g2) implies one_is_good(
        sem,
        k,
        args,
        x,
        IMap::empty(),
        m2,
    ) by {
        lemma_one_gpus(d, m, g, g2);
        assert(gpus_hold(d, m2, g));
        lemma_rows_anywhere(m, m2, args, w);
        lemma_rows_written(m2, args, w);
        assert(left_all(x)) by {
            reveal(holds_wanted);
        }
        lemma_unasked_good(sem, k, args, x, m2);
    }
    assert(left_all(x)) by {
        reveal(holds_wanted);
    }
    let after = apply(m, x);
    assert(after.bytes =~= m1.bytes) by {
        reveal(holds_wanted);
        assert forall|a: Addr| !x.stores.contains(a) implies (m.bytes.contains_key(a)
            <==> m1.bytes.contains_key(a)) && (m.bytes.contains_key(a) ==> m.bytes[a]
            == m1.bytes[a]) by {
            assert(x.stores.complement().contains(a));
        }
    }
    assert(words_say(after, args, w, b)) by {
        assert forall|pt: Point| #[trigger] point_ok(after, args, w, pt) implies cell_value(
            after,
            args,
            pt,
            w.cells[0],
        ) == Some(row_bytes(b, pt[0])) by {
            lemma_row_point(args, w, pt);
            assert(point_ok(m1, args, vs[0], pt));
            reveal(holds_wanted);
        }
        reveal(words_say);
    }
    lemma_unit_gives(sem, (d, q, u), args, (m, next), x, IMap::empty());
}

/// The rows of words lie at the same bytes whatever the memory holds.
proof fn lemma_rows_anywhere(m: Mem, m2: Mem, args: Args, w: View)
    requires
        word_rows(w),
    ensures
        all_bytes(m, args, seq![w]) == all_bytes(m2, args, seq![w]),
{
    let vs = seq![w];
    assert forall|a: Addr| #[trigger]
        all_bytes(m, args, vs).contains(a) == all_bytes(m2, args, vs).contains(a) by {
        if all_bytes(m, args, vs).contains(a) {
            let at = choose|at: (int, Point)| #[trigger] byte_of(m, args, vs, at, a);
            lemma_row_point(args, w, at.1);
            lemma_row_offset(m, args, at.1, w.cells[0].offset);
            lemma_row_offset(m2, args, at.1, w.cells[0].offset);
            assert(byte_of(m2, args, vs, at, a));
        }
        if all_bytes(m2, args, vs).contains(a) {
            let at = choose|at: (int, Point)| #[trigger] byte_of(m2, args, vs, at, a);
            lemma_row_point(args, w, at.1);
            lemma_row_offset(m, args, at.1, w.cells[0].offset);
            lemma_row_offset(m2, args, at.1, w.cells[0].offset);
            assert(byte_of(m, args, vs, at, a));
        }
    }
    assert(all_bytes(m, args, vs) =~= all_bytes(m2, args, vs));
}

/// An event within the contract's writes is good where the contract's facts do not hold.
proof fn lemma_unasked_good(sem: Sem, k: KernelContract, args: Args, x: EventExecution, m2: Mem)
    requires
        k.events.len() == 1 && k.events[0].launches.len() <= 1 && !facts_there(k, args, m2),
        x.loads == ISet::<Addr>::empty() && left_all(x),
        x.stores.subset_of(views_write_bytes(m2, args, k.events[0].writes)),
    ensures
        one_is_good(sem, k, args, x, IMap::empty(), m2),
{
    let ue = unit_from(k.events.len(), x, args, IMap::empty(), m2);
    let e = ue.events[0];
    lemma_only_stored(x, m2);
    assert(e.m0 == m2 && e.stores == x.stores && e.loads == x.loads);
    assert(!ints_hold(k.events[0].int_pre, m2, args));
    assert(!all_int_pre(k, ue));
    assert(inside(k.events[0], args, e)) by {
        reveal(inside);
    }
    assert(meets(k, sem, ue));
    reveal(one_is_good);
}

/// **The copy** goes on to a block with the bytes that the session read.
proof fn lemma_to_read(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData, x: Told, m: Mem)
    requires
        read_there(sem, d, ns, t, x) && aims_of(d.den())(x, x.unit - 1)(m),
    ensures
        can_give(sem, d.den(), x.plan, x.unit - 1, x.args, m, aims_of(d.den())(x, x.unit)),
{
    let (dd, q, u) = (d.den(), x.plan as int, x.unit - 1);
    let (s, c, h) = (before(dd, x, 2), before(dd, x, 1), before(dd, x, 0));
    let (ps, rows) = (d.plans@[q].frame.params@, rows_of(s));
    reveal(read_there);
    assert(brings_block(sem.codecs, c, ps, all_rows(s)->0, h.events[0].reads[0], rows as nat)
        && is_gpu_unit(dd, x.plan, u) && rows >= 0 && 0 <= u < d.plans@[q].units@.len()) by {
        reveal(read_known);
    }
    assert(to_cell(c).dtype.width == 4) by {
        reveal(brings_block);
    }
    lemma_no_block(dd, x.plan, u);
    lemma_all_shown(sem, d, ns, t, q, u);
    lemma_shown_form(sem, d, ns, t, q, u, x.args);
    lemma_brought(
        sem,
        (dd, x.plan, u),
        ps,
        (all_rows(s)->0, h.events[0].reads[0]),
        rows as nat,
        x.args,
        m,
        x.src,
        x.bytes,
        aims_of(dd)(x, x.unit),
    );
}

/// **The aims lead to each read whose bytes are tokens.**
proof fn lemma_leads(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData, x: Told)
    requires
        read_there(sem, d, ns, t, x),
    ensures
        aims_lead(sem, d.den(), aims_of(d.den()), x),
{
    let (dd, aims) = (d.den(), aims_of(d.den()));
    assert(x.unit >= 3 && is_gpu_unit(dd, x.plan, x.unit - 3) && is_gpu_unit(dd, x.plan, x.unit - 2)
        && is_gpu_unit(dd, x.plan, x.unit - 1)) by {
        reveal(read_there);
        reveal(read_known);
    }
    assert(before(dd, x, 3).events.len() == 1 && before(dd, x, 2).events.len() == 1 && before(
        dd,
        x,
        1,
    ).events.len() == 1) by {
        reveal(read_there);
        reveal(read_known);
        reveal(makes_logits);
        reveal(chooses_words);
        reveal(brings_block);
    }
    assert forall|u: int| 0 <= u < x.unit implies #[trigger] aim_kept(sem, dd, aims, x, u) by {
        if u < x.unit - 3 {
            assert(no_aim(aims, x, u + 1)) by {
                reveal(no_aim);
            }
        } else {
            assert forall|m: Mem| #[trigger] aimed(aims, x, u, m) implies can_give(
                sem,
                dd,
                x.plan,
                u,
                x.args,
                m,
                aims(x, u + 1),
            ) by {
                if u == x.unit - 3 {
                    lemma_to_sampler(sem, d, ns, t, x, m);
                } else if u == x.unit - 2 {
                    lemma_to_copy(sem, d, ns, t, x, m);
                } else {
                    lemma_to_read(sem, d, ns, t, x, m);
                }
            }
        }
        lemma_aim_kept(sem, dd, aims, x, u);
    }
    assert(no_aim(aims, x, 0)) by {
        reveal(no_aim);
    }
    reveal(aims_lead);
}

/// **Of a deployment whose units are shown and whose host reads are known, each session that has
/// read tokens is led to them.**
pub proof fn lemma_words_can(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData)
    requires
        all_shown(sem, d, ns, t) && outputs_in_writes(d.den()) && reads_known(sem, d),
        d.den().plans.len() == d.plans@.len(),
    ensures
        words_can(sem, d.den(), read_of(d.den()), aims_of(d.den()), tokens_told(d.den())),
{
    let dd = d.den();
    assert forall|x: Told| #[trigger] told_right(dd, x) && tokens_told(dd)(x) implies x.unit
        == read_of(dd)(x.plan) && aims_lead(sem, dd, aims_of(dd), x) by {
        assert(before(dd, x, 0) == contract_of(dd, x.plan, x.unit));
        assert(reads_host(dd, x.plan, x.unit) && x.plan < dd.plans.len()) by {
            reveal(told_right);
        }
        let u = read_of(dd)(x.plan);
        assert(reads_host(dd, x.plan, u)) by {
            lemma_read_in_plan(dd, x.plan, x.unit);
            lemma_last_read(dd, x.plan, dd.plans[x.plan as int].units.len(), x.unit);
        }
        assert(u == x.unit && read_known(sem, d, x.plan as int, x.unit)) by {
            reveal(reads_known);
        }
        assert(read_there(sem, d, ns, t, x)) by {
            reveal(told_right);
            reveal(read_there);
        }
        lemma_leads(sem, d, ns, t, x);
    }
    reveal(words_can);
}

} // verus!
