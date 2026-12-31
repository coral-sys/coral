//! **A count that the session saw as 0 was 0 in the host's memory when the read began**
//! (`lemma_count_at_read`). The session looks at four bytes of what a read returned
//! (`readouts::counted::zero_word`), and the plan says which word of the host's block they are
//! (`startup::counts::count_is_read`). The read's op finished and began from those bytes, and what
//! it loaded is what its event of the record holds there.
//!
//! The statement is about the read's unit and a buffer, and not about an exit fact: a record that
//! only proposes has none, and its GPUs may disagree as well.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::{lemma_read_op, read_ran_at};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{
    compared_right, counts_seen, read_zeros, zero_word, zeros_read, zeros_there,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::counts::{
    count_is_read, counted, counts_right, home_word, lemma_named, library_right,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, EventData, TargetData, ViewData, WordData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::holds::{block_holds, lemma_block_form};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::count_reaches_host::{count_reaches_host, count_view, word_on, SeenAt};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::lists_compared::{plan_compared, ListCount, LibrarySaid};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::quiet_words::{bytes_ran, lemma_word_came, WordWay};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_disjoint::event_misses;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::{contracts_named, lemma_unit_den, unit_contract, units_disjoint};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_finished_loads, lemma_finished_invocations};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{SemanticsEnv, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, decode_word, le_u32, word_addr, word_value, word_width, Linear, Word, WordKind,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::EventRef;

verus! {

/// Listed read `n` is the one of record `at.0` at unit `at.1`.
#[verifier::opaque]
spec fn read_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    at: (int, int),
) -> bool {
    &&& 0 <= n < z.path.lists.1.len() && 0 <= at.0 <= z.last_collected && 0 <= at.1
    &&& listed_read(z.path.sides, z.path.lists.1[n]) && z.path.lists.1[n].at == (EventRef {
        step: at.0 as nat,
        unit: at.1 as nat,
        local: 0,
    })
}

/// The memory at the start of the read's event of the record.
spec fn read_entry(r: Run, at: (int, int)) -> Mem {
    r.invocations[at.0].units[at.1].events[0].m0
}

/// **The bytes that a read returned lie at its slot as its event begins.**
proof fn lemma_held_at_entry<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    at: (int, int),
)
    requires
        session_says(z) && world_did(z),
        read_of(z, n, at),
    ensures
        holds_at(
            read_entry(z.run.r, at),
            z.path.lists.1[n].src@,
            read_bytes(z.path.sides, z.path.lists.1[n]),
        ),
{
    reveal(read_of);
    let (p, d, r, s, x) = (z.path, z.run.d, z.run.r, z.path.sides, z.path.lists.1[n]);
    assert(s.inv() && s.logs_are(r.logs) && is_host(d.devices, x.src.device())) by {
        reveal(session_says);
        lemma_path(p, d, r);
        lemma_state(p, d);
        reveal(listed_read);
    }
    assert(read_ran(d, r, s.ran(), x.at, x.src)) by {
        let one = seq![x];
        assert(one[0] == x);
        assert(reads_ran(s, one)) by {
            reveal(reads_ran);
        }
        lemma_read_listed(d, r, s, one, 0);
    }
    reveal(world_did);
    let i = lemma_read_op(d, r, z.last_collected, s.ran(), x.at, x.src);
    let o = r.trace.ops[i];
    lemma_read_held(d, r, z.last_collected, s, x, i);
    lemma_finished_loads(d, r, z.last_collected, i);
    let (m, bytes) = (read_entry(r, at), read_bytes(s, x));
    assert(agree_on(m, o.event.m0, x.src.addrs()));
    assert(bytes.len() == x.src.len()) by {
        reveal(holds_at);
    }
    assert forall|a: Addr| #[trigger] x.src.addrs().contains(a) implies m.bytes.contains_key(a)
        && m.bytes[a] == bytes[a.offset - x.src.base()] by {
        lemma_held_byte(o.event.m0, x.src, bytes, a);
    }
    lemma_held_by_bytes(m, x.src, bytes);
}

/// The buffer that the read's unit reads is the one to which the count is copied on the host.
proof fn lemma_count_buffer(d: DeploymentData, q: int, u: int, s: SeenAt)
    requires
        0 <= q < d.plans@.len() && contracts_named(d, q),
        count_is_read(d, q, u, s),
    ensures
        0 <= u < d.plans@[q].units@.len(),
        contract_of(d.den(), q as nat, u).events[0].reads[0].cells[0].buffer == BufferId(
            s.host as nat,
        ),
{
    reveal(count_is_read);
    lemma_unit_den(d, q as nat, u);
    let k = unit_contract(d, q, u);
    let b = k.events@[0].reads@[0];
    let (z, v, t) = choose|z: WordData, v: ViewData, t: TargetData| #[trigger]
        home_word(z, s) && #[trigger] count_view(z, v, t) && units_disjoint(
            d,
            q,
            s.copy + 1,
            u,
            v,
            t,
        ) && block_holds(d.plans@[q].frame, b, v);
    lemma_block_form(d.plans@[q].frame, b, v);
    assert(v.den().cells[0] == v.cells@[0].den() && v.den().cells.len() == 1) by {
        reveal(ViewData::den);
    }
    assert(z.den().buffer == v.cells@[0].den().buffer);
    assert(k.den().events[0].reads[0] == b.den()) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
}

/// Four bytes of 0 are the number 0.
proof fn lemma_zero_decoded(b: Seq<u8>)
    requires
        b.len() == 4 && b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0,
    ensures
        decode_word(WordKind::I32, b) == 0,
{
    assert(le_u32(b) == 0);
}

/// Word `at` of buffer `b` is 0 if its four bytes are 0. The buffer begins at the slot's first
/// byte, and the memory holds the bytes `all` in the slot.
proof fn lemma_word_held(m: Mem, args: Args, w: Word, held: (DevRange, Seq<u8>), at: u64)
    requires
        holds_at(m, held.0@, held.1),
        args.base.contains_key(w.buffer) && args.base[w.buffer] == held.0.addr(),
        w.kind is I32 && w.index == (Linear {
            constant: at as int,
            terms: seq![],
            stride_terms: seq![],
        }),
        zero_word(held.1, at),
    ensures
        word_value(m, args, seq![], w) == Some(0int),
{
    let (src, all) = held;
    let a = addr_plus(args.base[w.buffer], 4 * at);
    assert(all.len() == src.len()) by {
        reveal(holds_at);
    }
    assert(word_width(w.kind) == 4);
    assert(word_addr(args, seq![], w) == Some(a));
    assert forall|k: int| 0 <= k < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, k))
        && m.bytes[addr_plus(a, k)] == 0 by {
        let y = addr_plus(a, k);
        assert(y.device == src.device() && y.offset == src.base() + 4 * at + k);
        assert(src.addrs().contains(y));
        lemma_held_byte(m, src, all, y);
        assert(all[4 * at + k] == 0);
    }
    let bs = coral_spec::execution::memory::read_bytes(m, a, 4)->0;
    assert(coral_spec::execution::memory::read_bytes(m, a, 4) is Some);
    assert(bs[0] == m.bytes[addr_plus(a, 0)] && bs[1] == m.bytes[addr_plus(a, 1)] && bs[2]
        == m.bytes[addr_plus(a, 2)] && bs[3] == m.bytes[addr_plus(a, 3)]);
    assert(m.bytes.contains_key(addr_plus(a, 0)) && m.bytes.contains_key(addr_plus(a, 1))
        && m.bytes.contains_key(addr_plus(a, 2)) && m.bytes.contains_key(addr_plus(a, 3)));
    lemma_zero_decoded(bs);
}

/// **A count that was seen as 0 is 0 in the memory that the read began with**: `y` is its word in
/// the host's block.
proof fn lemma_count_at_read<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    at: (int, int),
    s: SeenAt,
    y: WordData,
)
    requires
        session_says(z) && world_did(z),
        read_of(z, n, at),
        contracts_named(z.path.opened.1.raw, z.run.r.invocations[at.0].plan as int),
        count_is_read(z.path.opened.1.raw, z.run.r.invocations[at.0].plan as int, at.1, s)
            && home_word(y, s),
        zero_word(read_bytes(z.path.sides, z.path.lists.1[n]), s.at),
    ensures
        word_value(read_entry(z.run.r, at), z.run.r.invocations[at.0].args, seq![], y.den())
            == Some(0int),
{
    let (p, d, r, raw, x) = (z.path, z.run.d, z.run.r, z.path.opened.1.raw, z.path.lists.1[n]);
    let (st, b) = (r.invocations[at.0], BufferId(s.host as nat));
    assert(0 <= at.0 <= z.last_collected) by {
        reveal(read_of);
    }
    lemma_listed_as(z, at.0);
    assert(path_holds(p, d, r) && raw.den() == d && at.0 < r.invocations.len() && st.plan
        < raw.plans@.len()) by {
        reveal(session_says);
        reveal(DeploymentData::den);
    }
    lemma_count_buffer(raw, st.plan as int, at.1, s);
    assert(slot_inside(d, r, at.0, b, x.src)) by {
        reveal(session_says);
        reveal(read_of);
        lemma_read_source(p, d, r, n);
        reveal(slot_inside);
    }
    assert(0 <= n < p.lists.1.len()) by {
        reveal(read_of);
    }
    lemma_outbox_at_base(p, d, r, at.0, n, b);
    lemma_held_at_entry(z, n, at);
    lemma_word_held(read_entry(r, at), st.args, y.den(), (x.src, read_bytes(p.sides, x)), s.at);
}

/// The count that comparison `x` made in the record `st` is 0 at the event that made it.
pub(in crate::execution_state) open spec fn made_zero(st: PlanInvocation, x: ListCount) -> bool {
    word_value(st.units[x.unit as int].events[x.event as int].m1, st.args, seq![], x.word.den())
        == Some(0int)
}

/// Record `k` ran, as far as its bytes go, and its plan is one of the deployment's.
proof fn lemma_record_ran<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, k: int)
    requires
        session_says(z) && world_did(z) && 0 <= k <= z.last_collected,
    ensures
        z.path.opened.1.raw.den() == z.run.d && z.run.r.invocations[k].plan
            < z.path.opened.1.raw.plans@.len(),
        bytes_ran(z.path.opened.1.raw.den(), z.run.r.invocations[k]),
{
    let (d, r) = (z.run.d, z.run.r);
    lemma_listed_as(z, k);
    assert(z.path.opened.1.raw.den() == d && r.invocations[k].plan
        < z.path.opened.1.raw.plans@.len()) by {
        reveal(session_says);
        reveal(DeploymentData::den);
    }
    reveal(world_did);
    lemma_unfinished(d, r, z.last_collected);
    lemma_finished_invocations(d, r, z.last_collected);
    assert(invocation_physical(d, r.invocations[k]));
    reveal(invocation_physical);
    reveal(bytes_ran);
}

/// **A count that the session saw as 0 was 0 when it was made.** Comparison `x` made it, `s` says
/// how it comes to the host, and the listed read `n`, of unit `at.1`, read it there.
proof fn lemma_count_made<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    at: (int, int),
    x: ListCount,
    s: SeenAt,
)
    requires
        session_says(z) && world_did(z),
        read_of(z, n, at),
        contracts_named(z.path.opened.1.raw, z.run.r.invocations[at.0].plan as int),
        count_reaches_host(z.path.opened.1.raw, z.run.r.invocations[at.0].plan as int, x, s)
            && count_is_read(z.path.opened.1.raw, z.run.r.invocations[at.0].plan as int, at.1, s),
        zero_word(read_bytes(z.path.sides, z.path.lists.1[n]), s.at),
    ensures
        made_zero(z.run.r.invocations[at.0], x),
{
    let raw = z.path.opened.1.raw;
    let (st, q) = (z.run.r.invocations[at.0], z.run.r.invocations[at.0].plan as int);
    assert(0 <= at.0 <= z.last_collected) by {
        reveal(read_of);
    }
    lemma_record_ran(z, at.0);
    reveal(count_reaches_host);
    reveal(count_is_read);
    lemma_unit_den(raw, q as nat, x.unit as int);
    assert(st.units.len() == raw.plans@[q].units@.len()) by {
        reveal(bytes_ran);
    }
    let (vx, tx) = choose|v: ViewData, t: TargetData| #[trigger]
        count_view(x.word, v, t) && units_disjoint(raw, q, x.unit + 1, s.copy + 1, v, t) && forall|
            j: int,
        |
            x.event < j < unit_contract(raw, q, x.unit as int).events@.len()
                ==> #[trigger] event_misses(
                raw.plans@[q].frame,
                unit_contract(raw, q, x.unit as int).events@[j],
                v,
                t,
            );
    let (y, vy, ty) = choose|y: WordData, v: ViewData, t: TargetData| #[trigger]
        home_word(y, s) && #[trigger] count_view(y, v, t) && units_disjoint(
            raw,
            q,
            s.copy + 1,
            at.1,
            v,
            t,
        ) && block_holds(raw.plans@[q].frame, unit_contract(raw, q, at.1).events@[0].reads@[0], v);
    lemma_count_at_read(z, n, at, s, y);
    assert(x.event < st.units[x.unit as int].events.len()) by {
        reveal(bytes_ran);
        reveal(ContractData::den);
    }
    let way = WordWay {
        made: (x.unit as int, x.event as int),
        copy: s.copy as int,
        read: at.1,
        at: s.at as int,
    };
    assert(y.den() == word_on(BufferId(s.host as nat), s.at as int));
    lemma_word_came(raw, st, way, (x.word, vx, tx), (y, vy, ty));
}

/// **All that a plan compares was found alike**: `cs` are all the comparisons that the plan of
/// record `st` needs, by what the libraries said (`said`), and each counted 0 places that differ,
/// at the event that counted.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn all_alike(
    raw: DeploymentData,
    pe: SemanticsEnv,
    st: PlanInvocation,
    said: LibrarySaid,
    cs: Seq<ListCount>,
) -> bool {
    &&& plan_compared(raw, st.plan as int, said, cs) && library_right(pe, said)
    &&& forall|i: int| 0 <= i < cs.len() ==> made_zero(st, #[trigger] cs[i])
}

/// Comparison `i` comes to the host at word `xs[i]`.
proof fn lemma_counted_at(
    raw: DeploymentData,
    q: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
    ss: Seq<SeenAt>,
    xs: Seq<u64>,
    i: int,
)
    requires
        counted(raw, q, said, cs, ss, xs) && 0 <= i < cs.len(),
    ensures
        i < ss.len() && i < xs.len() && ss[i].at == xs[i],
        count_reaches_host(raw, q, cs[i], ss[i]),
{
    reveal(counted);
    assert(count_reaches_host(raw, q, cs[i], ss[i]) && ss[i].at == xs[i]);
}

/// **All was found alike in each record whose counts were seen**
/// (`readouts::counted::counts_seen`).
proof fn lemma_record_alike<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, k: int) -> (g:
    (LibrarySaid, Seq<ListCount>))
    requires
        session_says(z) && world_did(z),
        0 <= k <= z.last_collected,
        contracts_named(z.path.opened.1.raw, z.run.r.invocations[k].plan as int),
        counts_seen(z.session, z.run, k),
    ensures
        all_alike(
            z.path.opened.1.raw,
            z.path.opened.1.policy_env,
            z.run.r.invocations[k],
            g.0,
            g.1,
        ),
{
    let (h, raw, pe, st) = (
        z.session,
        z.path.opened.1.raw,
        z.path.opened.1.policy_env,
        z.run.r.invocations[k],
    );
    let q = st.plan as int;
    assert(h.lists == z.path.lists && h.opened == z.path.opened && h.sides == z.path.sides) by {
        reveal(session_says);
    }
    let po = h.opened.0.spec_plans()[q];
    let xs = choose|xs: Seq<u64>| #[trigger]
        counts_right(raw, pe, q, po, xs) && (xs.len() > 0 ==> zeros_read(
            h,
            k,
            po.spec_plan_host_reads()[0].0 as int,
            xs,
        ));
    assert(counts_right(raw, pe, q, po, xs) && (xs.len() > 0 ==> zeros_read(
        h,
        k,
        po.spec_plan_host_reads()[0].0 as int,
        xs,
    ))) by {
        reveal(counts_seen);
    }
    reveal(counts_right);
    let (said, cs, ss) = choose|said: LibrarySaid, cs: Seq<ListCount>, ss: Seq<SeenAt>|
        {
            &&& #[trigger] counted(raw, q, said, cs, ss, xs) && library_right(pe, said)
            &&& forall|i: int|
                0 <= i < ss.len() ==> count_is_read(
                    raw,
                    q,
                    po.spec_plan_host_reads()[0].0 as int,
                    #[trigger] ss[i],
                )
        };
    assert(plan_compared(raw, q, said, cs) && cs.len() == ss.len() && ss.len() == xs.len()) by {
        reveal(counted);
    }
    if xs.len() > 0 {
        reveal(zeros_read);
    }
    assert forall|i: int| 0 <= i < cs.len() implies made_zero(st, #[trigger] cs[i]) by {
        let u = po.spec_plan_host_reads()[0].0 as int;
        let n = choose|n: int| 0 <= n < h.lists.1.len() && read_zeros(h, k, u, xs, n);
        assert(read_of(z, n, (k, u)) && zeros_there(
            read_bytes(z.path.sides, z.path.lists.1[n]),
            xs,
        )) by {
            reveal(read_zeros);
            reveal(read_of);
        }
        lemma_counted_at(raw, q, said, cs, ss, xs, i);
        assert(count_is_read(raw, q, u, ss[i]));
        assert(zero_word(read_bytes(z.path.sides, z.path.lists.1[n]), xs[i])) by {
            reveal(zeros_there);
        }
        lemma_count_made(z, n, (k, u), cs[i], ss[i]);
    }
    reveal(all_alike);
    (said, cs)
}

/// Some list of comparisons shows that all that record `st` compares was found alike.
pub(in crate::execution_state) open spec fn found_alike(
    raw: DeploymentData,
    pe: SemanticsEnv,
    st: PlanInvocation,
) -> bool {
    exists|said: LibrarySaid, cs: Seq<ListCount>| #[trigger] all_alike(raw, pe, st, said, cs)
}

/// **In every record that the session collected, all that its plan compares was found alike.** `k`:
/// the last of them. So this holds of the record of each output, and of all records before it.
pub(in crate::execution_state) proof fn lemma_alike_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
        input_bounds_ok(s.path.view().opened.1.raw),
    ensures
        forall|j: int|
            0 <= j <= k ==> found_alike(
                s.path.view().opened.1.raw,
                s.path.view().opened.1.policy_env,
                #[trigger] w.r.invocations[j],
            ),
{
    let z = OutputProofInputs {
        path: s.path.view(),
        session: s.session(),
        written: s.written(),
        run: w,
        last_collected: k,
    };
    let raw = z.path.opened.1.raw;
    lemma_session_says(s, w, k, ck);
    lemma_ops_met(s, w, k, ck);
    assert(world_did(z)) by {
        reveal(world_did);
    }
    assert(compared_right(z.session, w, (k + 1) as nat) && raw.den() == w.d) by {
        reveal(session_says);
        reveal(emitted_right);
    }
    assert(forall|j: int| 0 <= j <= k ==> #[trigger] counts_seen(z.session, w, j)) by {
        reveal(compared_right);
    }
    assert forall|j: int| 0 <= j <= k implies found_alike(
        raw,
        z.path.opened.1.policy_env,
        #[trigger] w.r.invocations[j],
    ) by {
        lemma_listed_as(z, j);
        assert(w.r.invocations[j].plan < raw.plans@.len()) by {
            reveal(DeploymentData::den);
        }
        lemma_named(raw, w.r.invocations[j].plan as int);
        assert(counts_seen(z.session, w, j));
        let (said, cs) = lemma_record_alike(z, j);
        assert(all_alike(raw, z.path.opened.1.policy_env, w.r.invocations[j], said, cs));
    }
}

} // verus!
