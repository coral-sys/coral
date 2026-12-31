//! The device assumptions about what a call does: which bytes it touches (`device_safe`), and which
//! integer facts and copies it leaves (`device_ok`), with the predicates that their conditions and
//! conclusions name, and `contract_right`, which nothing assumes. The assumptions about what ran
//! and in which order are in `submit`.
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::calls_ran::*;
use crate::execution::run::past_run::*;
use crate::execution::run::*;
use vstd::prelude::*;

verus! {

/// Unit `u` of plan `p` has a launch that no host runs, whatever stands beside it.
#[verifier::opaque]
pub open spec fn launches_off_host(d: Deployment, p: nat, u: int) -> bool {
    let c = contract_of(d, p, u);
    exists|e: int, l: int|
        0 <= e < c.events.len() && 0 <= l < c.events[e].launches.len() && !is_host(
            d.devices,
            (#[trigger] c.events[e].launches[l]).device,
        )
}

/// **Every unit runs a declared contract, as its plan runs it, but one whose launches are all a
/// host's.** The execution assumptions and the kernel assumption are asked behind it
/// (`execution_assumptions`, `kernel_assumption`): a contract that swaps two pointers of a square
/// matmul, or a copy contract whose views name other bytes than its call moves, would make them
/// false with a right kernel or copy engine. `declared`: the pairs of a plan and a contract that
/// the target's own declarations give, and the copies of the checked form
/// (`PinnedStartup::declared`). It is a fact of the deployment and of that set, and of no run. A
/// unit in which work of the host and a kernel's launch stand together is asked too
/// (`launches_off_host`), and so is one that has no launch at all. Opaque: a proof that needs the
/// clause reveals it.
#[verifier::opaque]
pub open spec fn contracts_declared(d: Deployment, declared: ISet<(nat, ContractId)>) -> bool {
    forall|p: int, u: int|
        0 <= p < d.plans.len() && 0 <= u < d.plans[p].units.len() && (!unit_host_built(
            d,
            p as nat,
            u,
        ) || launches_off_host(d, p as nat, u)) ==> declared.contains(
            (p as nat, #[trigger] d.plans[p].units[u].contract),
        )
}

/// What every trusted assumption about bytes and values asks of us (`device_safe`, `device_ok`, the
/// memory halves of `device_trace_wf_ok` and `device_ran_logged_calls`, and the host's
/// `host_memory_truthful`): every entry made so far keeps the rules, the invocations' arguments
/// fit, the plans are sealed, on the copy stream of a GPU run the driver's copies alone
/// (`at_most_two_streams`), and what a collective's launches need of the arguments alone holds
/// (`collective_facts_hold`, which the seal and the arguments give: `lemma_param_facts`). That no
/// two calls race each assumption asks beside it, as far as it speaks
/// (`unordered_ops_apart_before`). That the contracts are declared is no duty here: it is a fact of
/// the deployment, and the assumptions are asked only under it (`contracts_declared`).
pub open spec fn engine_duties(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
    &&& collective_facts_hold(d, r)
    &&& at_most_two_streams(d, r)
}

/// Kernel contracts, physical half only (every bit pattern), Trusted (assumption
/// `kernel-contracts`), for every op the device runs from a kernel contract, at its invocation's
/// arguments, CONDITIONAL on our duties (`engine_duties`): each part's call received what the
/// invocation's arguments give that launch (`calls_match_launches`, `sent_matches`), so a wrong
/// kernel, grid or word fails a duty, never this assumption. Host-built ops and staged uploads are
/// the engine's (`host_built_given`), never this assumption's.
///
/// **What it says, up to a cut.** If no call with a false integer fact started before op `n`, then
/// every part that had to finish before `n` started stayed in its contract (`part_before`; `n` may
/// be the end of the trace, and then that is every part of every op, one still running included).
/// Each op is read on its own past (`past_run`): from the memory that the ops ordered before it
/// left, whose words are what its facts and index words read. And, up to the same cut, a collective
/// ordered before `n` (`op_before`: ordered before, also through the host) loaded and stored only
/// on the devices that take part in it (`collective_on_participants`). That "before" and "started"
/// are read off the trace is a convention of how a run is written down: a call stands in it where
/// its last part started (said at `ops_name_events`). So the proof of an op's integer facts may
/// read this assumption at that op, and needs no word on what ran beside it.
///
/// **Which contracts.** The assumption is asked of a deployment whose units all run declared
/// contracts, or are the host's own work (`contracts_declared`, which stands in front of it in
/// `execution_assumptions`): those that a declaration of the target's own kernels gives, at the
/// sizes that the plan serves, and the copies of the checked form. Of a real server verified
/// startup builds each declared contract itself and holds the whole of the plan's against it, so a
/// plan can change no word of one. That a declaration says what its kernel does is trusted
/// (assumption `kernel-declarations`), and nobody has to have run the kernel, on a card or at the
/// size.
///
/// **What is trusted of a declared kernel** (collectives too), at every size of its declaration's
/// domain and for every bit pattern in the memory that the call is given: (1) A kernel that is no
/// collective does not depend on the rank that runs it, except through its peer and argument words,
/// which are compared exactly. (2) No launch reads a byte that its contract does not name, also
/// where that would change no output, and none writes one, also where it puts back what was there.
/// (3) It does the same beside other running calls whose contracts share no byte with its own that
/// either writes, at other addresses with the same alignment, in a replayed graph, on another card,
/// driver or firmware with the same target string, and whatever an earlier call left in memory that
/// the library keeps for itself, or in registers and the memory that a group of threads shares. (4)
/// Where a later launch of a contract makes an address of a whole number that an earlier launch of
/// it left in scratch, the number lies in the range that the declaration gives it; where it gives
/// none, the earlier launch left one in range. The trust assumption names the served contracts with
/// such numbers. (5) A table that no view names, which only a launch reads, is held by the integer
/// facts that the declaration states of it alone: that these are all that the kernel needs of it.
/// So too of an input element that is an index: that some entry fact bounds it.
///
/// **What a copy gives.** It has no declaration. What we check (`copies_ok`): one launch that names
/// a peer, one block of bytes moved by one shift, arguments that name exactly that block, every
/// port inside it, two different devices, a length that is never negative or a fact after the copy
/// that says so, and an integer fact after it only on an upload, one that loads a word of its
/// source only as a word pair, or on a copy to a host, where each says that one word of the host is
/// the word of its source at the same place, of which a fact before the copy says that it is there.
/// The host stages the bytes of every upload, the weight loads of invocation 0 too
/// (`uploads_staged`, one of our duties), and the engine evaluates an upload's facts on them. The
/// facts of a copy to a host nobody evaluates: they follow from the bytes that it moved
/// (`lemma_arrives` of `coral-plan-devices`). What we
/// trust: the vendor's copy call reads only bytes `src` to `src + len` and writes only bytes `dst` to `dst + len`, also
/// while it still runs. Once finished, the target holds what the source held when the copy started, if nothing else writes either
/// range while it runs, and a byte never written stays one never written. The vendors document which bytes are copied;
/// the rest is our reading. An upload whose bytes the host staged is not promised here: its promise is in
/// `device_ran_logged_calls`. A copy made by the host's own code is host work and not meant here.
///
/// **Calls with a false integer fact.** No declaration and no copy says anything of one: it may
/// write anywhere. The assumption speaks of an op only under that op's own facts (`event_ok`), only
/// up to the first call whose facts were false (`entry_facts_hold_below`), and only of runs in
/// which two calls that nothing orders, and that had both started before `n` (of a collective: a
/// half of it may have), never name a byte that one of them writes (`unordered_ops_apart_before`).
///
/// **Collectives.** One part of a collective may end while another still runs, so an order that
/// goes through one device says nothing of the other part: the assumption speaks of each part alone
/// (`part_run`), and of one only when `n` has a part on the same device. A part may also run before
/// its call is in the trace, where no condition on the trace can see it. What its launches need is
/// over the invocations' arguments alone (`joints_plain` in the seal, `collective_facts_hold`).
/// This is said of logs written by our wrapper, which hands over only an all-reduce sum or an
/// all-gather of at least one element, so no half ends before all have started unless an abort ends
/// it. A collective whose halves need not meet could end on one GPU, and be read there, before its
/// call is in the trace.
///
/// **Limit, of collectives only.** When the half of a collective on this GPU has ended and the
/// other half still runs, this is said of runs in which no call with a false integer fact runs
/// beside that other half: such a call could make it store into this GPU's memory. The formula
/// cannot ask it, since it is used to prove that fact, and the trace does not say which half made
/// an access: a trace that named the GPU of each access would need no such limit. It is also said
/// of runs in which a copy that started after `n` races with that other half, which
/// `unordered_ops_apart_before` does not see: the pointers and sizes of a collective stand in its
/// arguments, so such a copy can spoil values, and not where the half loads and stores.
///
/// **Scope: two streams a GPU**: one for the steps, and one that carries nothing but the driver's
/// copies between this GPU and pinned memory of a host, whose views read no word of memory
/// (`at_most_two_streams`, a duty). `part_before` reads "the part had ended" from an order between
/// ops, which says so because `ordered_parts_have_waits`, a duty, asks a chain of real waits (one
/// stream, an edge of one replayed graph, a wait on an event, an end that the host waited for)
/// between any two ordered parts on one GPU. A replayed graph is one entry of one stream, and it
/// may fork: two of its calls that no path of its edges joins may run at one time. The plan leaves
/// such two unordered, so they do not meet (`events_meet`) and share no byte that one of them
/// writes (`plan_accesses_safe`). That each still does what its contract says is trusted here, as
/// of every call.
#[verifier::opaque]
pub open spec fn device_safe(d: Deployment, r: Run) -> bool {
    let p = past_run(d, r);
    engine_duties(d, r) ==> {
        &&& forall|i: int, n: int| #[trigger]
            op_before(d, r, i, n) && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(
                d,
                p,
                n,
            ) ==> collective_on_participants(d, r, i)
        &&& forall|i: int, dev: DeviceId, n: int| #[trigger]
            part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i])
                && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(d, p, n)
                ==> op_event_ok(d, #[trigger] part_run(d, p, i, dev), i)
    }
}

/// Every op of unit `u` of invocation `k` loaded what its invocation event holds (`op_loads_agree`)
/// and is what its invocation event replays (`op_replayed`): the unit's own facts, whatever other
/// units did.
#[verifier::opaque]
pub open spec fn unit_ops_agree(r: Run, k: int, u: int) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k && r.trace.ops[i].unit == u
            ==> op_loads_agree(r, i) && op_replayed(r, i)
}

/// Every finished unit whose bytes are a kernel's or a copy's (`!unit_engine_built`), in an
/// invocation of the right shape (`invocation_shape_ok`), whose own ops loaded what its invocation
/// holds and are what its invocation replays, kept to its bytes, left its integer facts and copied
/// exactly (`meets_frame`): what `device_ok` gives once every op met its entry facts. Its twin for
/// the units the engine built is `host_built_ok`.
#[verifier::opaque]
pub open spec fn kernel_units_ok(sem: Sem, d: Deployment, r: Run) -> bool {
    forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
            d,
            r,
            k,
            u,
        ) && unit_finished(r, k, u) && unit_ops_agree(r, k, u) && invocation_shape_ok(
            d,
            r.invocations[k],
        ) ==> {
            let asked = meets_frame(
                contract_of(d, r.invocations[k].plan, u),
                sem.codecs,
                r.invocations[k].units[u],
            );
            asked
        }
}

/// Kernel contracts, the half that no wrong result can break (`meets_frame`), Trusted (assumption
/// `kernel-contracts`), per unit: every finished unit whose own ops loaded what its invocation
/// holds and are what its invocation replays (`unit_ops_agree`), in an invocation of the right
/// shape (`invocation_shape_ok`: the unit has the invocation's arguments and its events chain),
/// kept to its contract's bytes, left the integer facts that the contract states, and copied
/// exactly. It does not say that a computed value is right. What a call does depends only on the
/// bytes it loaded, its words and its code, so another unit's bad load is no excuse for this one
/// (`kernel_units_ok` is what the assumption gives). An engine ordering bug (a read before the
/// write) then refutes `loads_agree`, which the proof of `theorem_serve` must show, instead of
/// violating this assumption.
///
/// It is asked of declared contracts alone, only under the same condition as `device_safe`
/// (`contracts_declared`, in `kernel_assumption`); what a declaration or a copy gives, see there.
/// Of values it speaks where one is copied: of every finite number in the float inputs, of any
/// size, and all valid integers inside the checked bounds. What it leaves out of a computed result
/// is said below. `sem` is meant to be the linked library's meaning (`env_matches`): a declaration
/// names its operators by that library and speaks of no other.
///
/// **This assumption says nothing of a wrong value.** No copy changed a finite value, also in an
/// item that faulted elsewhere: a copy that did makes the assumption false for the whole run. That
/// a computed value is right is no premise. The claim (`serve_holds`, which `theorem_serve` gives)
/// has one valuation for all emissions and speaks of those alone that were computed from no item
/// that faulted (`run_faults`) and from none that missed (`item_missed`, `run_misses`). So a miss
/// in one request's values takes nothing from another's, unless the other was computed from them (a
/// shared prefix). An item faulted if an input is missing or not finite, or if a result it stored
/// is not finite, whatever made the result so. The size of a finite number excuses nothing.
///
/// **An expectation, and no part of this assumption: ordinary numbers.** We expect that an item
/// whose inputs and stored results are all finite has an acceptable result, for ordinary numbers
/// alone. The formula does not say it, no proof assumes it and nothing in the server checks it.
/// What it asks, that ordinary text can break it in the MI210's attention, and which kernels can
/// hide an overflow are said in one place: `docs/guarantee/05i-wrong-numbers.md`, "That a token has
/// no miss behind it is expected, for ordinary numbers". Where it fails and an item stores a finite
/// wrong number, the item missed, and the claim says nothing of the emissions computed from it.
///
/// **Finite results are not promised.** This assumption does
/// not say that a kernel gives them: one that copies nothing and stores only NaNs would meet it.
/// Nor does it say that a neighbour cannot make an item fault. Attention gives a later position the
/// weight 0 and still multiplies its value, and 0 times a NaN or an infinity is a NaN, so an
/// earlier item whose own inputs are finite can store a NaN. That is a fault and no miss: nothing
/// is said of the item's emission, and the rest of the run keeps its claim.
///
/// Trusted only for runs in which every call met its integer facts (`entry_facts_hold_below` of the
/// whole past run: a call with a false fact may write outside its contract and spoil a call beside
/// it) and whose contracts are apart (`unordered_ops_apart_before` at its end, which is
/// `contracts_apart`: a kernel that reads a byte twice while another call writes it computes with
/// two values, and `unit_ops_agree` cannot see that). The formula asks both.
///
/// This is said of logs written by our wrapper, which hands over only an all-reduce sum or an
/// all-gather of at least one element, so no half ends before all have started unless an abort ends
/// it.
pub open spec fn device_ok(sem: Sem, d: Deployment, r: Run) -> bool {
    engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        && unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int)
        ==> kernel_units_ok(sem, d, r)
}

/// **Contract `c` is right in the run**: no item of a call under it that ran (`call_ran`) missed
/// (`item_missed`): from inputs that were there, whose copies agree, each stored a result that its
/// operators accept, unless it stored a number that is not finite. Of a call that did not run it
/// asks nothing. **Nothing assumes it.** Whoever has it of a kernel, by a proof of its program or
/// in another way, has it in these words; what follows for the words of a client is
/// `theorem_right_contracts` (coral-theorems, `execution::right_contracts`), and nothing of the
/// server changes.
///
/// It is said of one run. The trace does not fix the values inside a fused kernel, which nobody
/// stores, so several runs fit it; a proof of a program shows this of the run whose inner values
/// are those that the program computed, and the theorem is used on that run.
#[verifier::opaque]
pub open spec fn contract_right(sem: Sem, d: Deployment, r: Run, c: ContractId) -> bool {
    forall|k: int, u: int, i: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && plan_unit(
            d,
            r.invocations[k].plan,
            u,
        ).contract == c && call_ran(sem, d, r, k, u) && 0 <= i < item_count(
            entry(r.invocations[k].units[u]),
            r.invocations[k].units[u].args,
            contract_of(d, r.invocations[k].plan, u),
        ) ==> !#[trigger] item_missed(
            sem,
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
            i,
        )
}

} // verus!
