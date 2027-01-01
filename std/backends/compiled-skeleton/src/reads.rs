//! **A read keeps to its event** (`coral_backend_compiled_model::keeps_events::reads_keep_events`):
//! it laid the bytes of the device's range over the host's, whole, and the copy of a checked plan
//! names just these two ranges. What the event says of a word after the copy follows from the bytes
//! that came. Nothing here comes from an assumption about a device.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{history::*, keeps_events::reads_keep_events, laid::*, program::*};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{inside::lemma_frame_params, ranges::params_in};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::{ContractData, DeploymentData},
    facts::lemma_event_den,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    copy::{
        arrives::{arrives, host_facts::lemma_host_copy_facts, lemma_arrives},
        copies_ok, copy_form,
        meets::{
            form_names, lemma_form_move,
            run::{copy_words, lemma_block_facts, lemma_copy_footprint, lemma_form_bits, CopyRun},
            same_byte, CopyMove,
        },
        peer_writes::lemma_peer_one_event,
        upload_in,
    },
    devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::*, memory::*, plan_verifier::*, run::*},
    model::eval::no_codecs,
};
use vstd::prelude::*;

verus! {

/// The contract that unit `u` of plan `q` runs, as plan data.
// verus-lint: allow(no-new-open-spec): a name for a place in the plan data
pub open spec fn contract_data(x: DeploymentData, q: int, u: int) -> ContractData {
    x.contracts@[x.plans@[q].units@[u].contract.0 as int]
}

/// **Call `a` is a read, and copied from `source` on**: its unit runs a copy that is no upload,
/// whose launch named the source, the array's range and its length; every byte of the source was
/// there, and the array has just these bytes.
#[verifier::opaque]
pub open spec fn read_copied(x: DeploymentData, a: BegunCall, source: Addr) -> bool {
    let k = contract_data(x, a.plan as int, a.at.unit as int);
    &&& a.work is Read && k.events@.len() > 0 && k.events@[0].launches@.len() > 0
        && k.events@[0].launches@[0].peer is Some
    &&& !upload_in(x.devices@, x.plans@[a.plan as int].frame, k)
    &&& ({
        let (to, m0) = (a.work->Read_0, mem_of(a.held));
        &&& laid_whole(to) && source.device != to.at.device
        &&& received(k.den().events[0].launches[0], a.args, m0) == copy_words(
            source,
            to.at.addr(),
            to.at.len,
        )
        &&& forall|z: int|
            0 <= z < to.at.len ==> m0.bytes.contains_key(#[trigger] addr_plus(source, z))
                && m0.bytes[addr_plus(source, z)] == to.bytes[z]
    })
}

/// **Every read of the history keeps to its event.** `x`: the plans, whose copies the check passed.
/// `sources`: where each read copied from.
pub proof fn lemma_reads_keep_events(
    x: DeploymentData,
    r: Run,
    h: History,
    sources: spec_fn(int) -> Addr,
)
    requires
        copies_ok(x),
        input_bounds_ok(x),
        tells(x.den(), r, h),
        // One of the engine's duties.
        invocations_args_ok(x.den(), r),
        forall|i: int|
            0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Read
                ==> read_copied(x, h.acts[i], sources(i)),
    ensures
        reads_keep_events(h),
{
    reveal(reads_keep_events);
    assert forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i])
            && h.acts[i].work is Read implies act_keeps_event(h, i) by {
        assert(act_named(x.den(), r, h.acts[i])) by {
            reveal(tells);
        }
        let mv = lemma_read_planned(x, r, h.acts[i], sources(i));
        lemma_read_keeps_event(x, h, i, sources(i), mv);
    }
}

/// What the plan says of a read: its event is the copy's one event, and the arguments are in the
/// frame's ranges.
pub proof fn lemma_read_planned(x: DeploymentData, r: Run, a: BegunCall, source: Addr) -> (mv:
    CopyMove)
    requires
        copies_ok(x),
        input_bounds_ok(x),
        act_named(x.den(), r, a),
        invocations_args_ok(x.den(), r),
        read_copied(x, a, source),
    ensures
        a.plan < x.plans@.len(),
        a.at.unit < x.plans@[a.plan as int].units@.len(),
        x.plans@[a.plan as int].units@[a.at.unit as int].contract.0 < x.contracts@.len(),
        a.event == contract_data(x, a.plan as int, a.at.unit as int).den().events[0],
        copy_form(contract_data(x, a.plan as int, a.at.unit as int)),
        form_names(contract_data(x, a.plan as int, a.at.unit as int), mv),
        params_in(a.args, x.plans@[a.plan as int].frame.params@),
{
    reveal(act_named);
    reveal(read_copied);
    let (q, u) = (a.plan as int, a.at.unit as int);
    let k = contract_data(x, q, u);
    lemma_plan_den(x.plans@[q]);
    assert(x.den().plans[q] == x.plans@[q].den());
    lemma_bounds_unit(x, q, u);
    lemma_unit_contract(x, q, u);
    lemma_contract_den(k);
    lemma_peer_one_event(x, x.plans@[q].units@[u].contract.0 as int, 0, 0);
    assert(a.at.local == 0);
    lemma_host_copy_facts(x, q, u);
    assert(invocation_args_ok(x.den(), r.invocations[a.at.step as int]));
    lemma_frame_params(x.den(), q as nat, a.args, x.plans@[q].frame);
    lemma_form_move(k)
}

/// One read.
proof fn lemma_read_keeps_event(x: DeploymentData, h: History, i: int, s: Addr, mv: CopyMove)
    requires
        copies_ok(x),
        0 <= i < h.acts.len(),
        h.acts[i].plan < x.plans@.len(),
        h.acts[i].at.unit < x.plans@[h.acts[i].plan as int].units@.len(),
        x.plans@[h.acts[i].plan as int].units@[h.acts[i].at.unit as int].contract.0
            < x.contracts@.len(),
        read_copied(x, h.acts[i], s),
        h.acts[i].event == contract_data(
            x,
            h.acts[i].plan as int,
            h.acts[i].at.unit as int,
        ).den().events[0],
        copy_form(contract_data(x, h.acts[i].plan as int, h.acts[i].at.unit as int)),
        form_names(contract_data(x, h.acts[i].plan as int, h.acts[i].at.unit as int), mv),
        params_in(h.acts[i].args, x.plans@[h.acts[i].plan as int].frame.params@),
    ensures
        act_keeps_event(h, i),
{
    reveal(act_keeps_event);
    reveal(handed_over);
    reveal(program_ok);
    reveal(result_keeps);
    reveal(read_copied);
    let a = h.acts[i];
    let (q, u) = (a.plan as int, a.at.unit as int);
    let (k, f) = (contract_data(x, q, u), x.plans@[q].frame);
    let p = run_of_act(a);
    let to = a.work->Read_0;
    let (m0, m1) = (mem_of(p.before), mem_of(p.after()));
    let (t, n) = (to.at.addr(), to.at.len);
    assert(p.given() =~= seq![to]);
    assert(p.after() =~= p.before.push(to));
    lemma_copy_footprint(k, mv, a.args, m0, CopyRun { source: s, destination: t, bytes: n });
    lemma_lay(p.before, to);
    if ints_hold(a.event.int_pre, m0, a.args) {
        assert forall|z: int| 0 <= z < n implies #[trigger] same_byte(
            m1,
            addr_plus(t, z),
            m0,
            addr_plus(s, z),
        ) by {
            assert(covers(to, addr_plus(t, z)));
            assert(m0.bytes.contains_key(addr_plus(s, z)));
        }
        lemma_form_bits(k, mv);
        lemma_block_facts(k, mv, a.args, m0, s, t, n);
        lemma_host_copy_facts(x, q, u);
        lemma_contract_den(k);
        lemma_event_den(k.events@[0]);
        let post = k.events@[0].int_post@;
        assert forall|g: int| 0 <= g < a.event.int_post.len() implies !(
        a.event.int_post[g] is Stores) && holds(
            no_codecs(),
            m1,
            a.args,
            IMap::empty(),
            #[trigger] a.event.int_post[g],
            IMap::empty(),
        ) by {
            assert(a.event.int_post[g] == post[g].den());
            assert(arrives(f, k, post[g]));
            lemma_arrives(f, k, mv, a.args, (m0, m1), (s, t, n), g);
        }
    }
}

} // verus!
