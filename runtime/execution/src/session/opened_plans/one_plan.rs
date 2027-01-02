//! **Opens one plan**: all that a session keeps of it, made by the checks that [`super`] lists for
//! a plan, one after another. Nothing here looks at another plan, so the plans can be checked in
//! parallel.
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use super::*;

verus! {

/// Each of the host's reads is on a listed host, and only a plan that proposes tokens has a read of
/// bytes.
proof fn lemma_reads_on_hosts<U>(
    d: DeploymentData,
    p: int,
    host: Seq<HostUnits<U>>,
    reads: Seq<PlanRead>,
    host_indices: Seq<usize>,
)
    requires
        reads_named(host, reads, host_indices),
        forall|i: int| 0 <= i < host.len() ==> bytes_proposed(#[trigger] host[i], d, p),
    ensures
        forall|x: int| 0 <= x < host_indices.len() ==> #[trigger] host_indices[x] < host.len(),
        forall|x: int| 0 <= x < reads.len() && (#[trigger] reads[x]).1 is Bytes ==> proposes(d, p),
{
    assert forall|x: int| 0 <= x < reads.len() && (#[trigger] reads[x]).1 is Bytes implies proposes(
        d,
        p,
    ) by {
        reveal(bytes_proposed);
        assert(host_indices[x] < host.len());
        assert(host[host_indices[x] as int].has(reads[x].0 as int, HostWork::Read(reads[x].1)));
    }
}

/// **Opens plan `p`.** `with`: the load plan, the rule's links, the parameter of the buffer parts,
/// whether some plan reads pages, and whether the rule has a token whose ID needs more than 16
/// bits. `lists`: the codecs' formats, the hosts, and the buffers of the library's own stores.
pub(super) fn open_one<
    'a,
    L: SessionLibrary,
    B: Backend,
    I,
    K: HostKernelIn<B, L::Ops, L::Codecs, I>,
>(
    v: &VerifiedDeployment<'a, L>,
    k: &K,
    p: usize,
    with: (usize, &Links, Option<u64>, bool, bool),
    lists: (&[FormatData], &[u64], &CellBuffers),
    steps: &mut u64,
) -> (r: Result<PlanOpened<K::Unit>, OpenRefusal>)
    requires
        p < v.raw().plans@.len() && v.raw().den() == v.d() && v.pe() == L::env(v.raw())
            && readout_facts(v.raw()) && proposals_apart(v.raw()) && closed_blocks_stored(v.raw())
            && reads_filled(v.raw()),
        coral_plan_ir::plugin::library::formats_ok(L::env(v.raw()).codecs, lists.0@),
        lists.2@ == <L::Kinds as PlacedList>::cells(v.raw(), v.keys().parts),
        with.3 == pool_read(v.raw()) && buffer_part_named(v.raw(), with.2),
    ensures
        r matches Ok(po) ==> plan_opened::<L, B, K>(po, *v, *k, with.1@, lists.1@, p as int)
            && po.spec_plan_invocation_kind() == opened_kind(
            v.raw(),
            p as int,
            p == with.0,
            po.spec_one_request(),
        ) && hosts_own(po.spec_host_units()) && (po.spec_plain_writer() matches Some(w)
            ==> w.tokens_exceed_16_bits == with.4),
{
    proof {
        lemma_reads_filled(v.raw(), p as int);
    }
    let d = v.data();
    let (load, links, buffer_part, pool, wide) = with;
    let leaves = match open_plan(
        d.plans[p].entry.as_slice(),
        &d.reference_graph,
        lists.0,
        Ghost(v.pe().codecs),
    ) {
        Ok(o) => o,
        Err(x) => return Err(OpenRefusal::Leaves { plan: p, fact: x }),
    };
    let host = open_plan_hosts::<L, B, I, K>(v, k, p, lists.1)?;
    let (reads, read_rows) = host_reads_of(host.as_slice(), d.plans[p].units.len());
    let (events, launches) = open_events(d, p, reads.as_slice())?;
    let Some(one_request) = runs_last_step(&d.plans[p]) else {
        return Err(OpenRefusal::Names { plan: p });
    };
    if let Err(buffer) = check_staged(&d.plans[p], events.events.as_slice()) {
        return Err(OpenRefusal::Staged { plan: p, buffer });
    }
    let kind = match open_kind(d, &v.key_forms().parts, p, load, one_request) {
        Ok(k) => k,
        Err(why) => return Err(OpenRefusal::Kind { plan: p, why }),
    };
    // Who writes a buffer of the plan, and by which copies: found once, for all that open its
    // tables.
    let mut cs = CopyChains::of_plan(d, p);
    let places = open_tables::<L>(v, p, kind, lists.2, &mut cs, steps)?;
    // A copy names steps by its record's numbers, and what it brings to the host is for a later
    // record. The session ensures both when it submits the record.
    let copies = matches!(kind, InvocationKind::Copies);
    check_readback_rules::<B, K>(
        d,
        p,
        reads.as_slice(),
        &events,
        (host.as_slice(), Ghost(*k)),
        copies,
    )?;
    check_no_word_said(d, p, copies)?;
    if copies {
        if let Err(unit) = check_olds(d, p) {
            return Err(OpenRefusal::CopyOlds { plan: p, unit });
        }
    }
    check_kind_stores(d, p, links, kind, places.recurrent_states.as_slice(), &places.copies)?;
    let params = open_numbers(d, &v.key_forms().parts, p, &places, kind, buffer_part)?;
    open_pages(d, Ghost(v.keys().parts), p, &places, kind, pool, &params)?;
    if let Err(unit) = check_host_free(d, p) {
        return Err(OpenRefusal::HostPre { plan: p, unit });
    }
    let output = open_output(d, links, p, kind);
    check_outputs(d, links, p, kind, &places.picks, v.key_forms().parts.token_count_param)?;
    let (uploads, plain) = open_plan_block(
        d,
        p,
        &places,
        (kind, params.is_some()),
        (links.input_node, wide),
        &mut cs,
        steps,
    )?;
    let keeps = plan_keeps_outputs(d, p, steps);
    let makes = open_makes(d, p, kind, keeps)?;
    let po = PlanOpened {
        entry_facts: leaves,
        host,
        places,
        uploads,
        params,
        events,
        launches,
        reads,
        read_rows,
        one_request,
        kind,
        output,
        keeps,
        computed_value_kind: makes,
        plain,
    };
    proof {
        reveal(plan_opened);
        assert(po.spec_plan_invocation_kind() is Proposes ==> plain_opened(v.raw(), po, p as int))
            by {
            reveal(plain_opened);
        }
        assert(readbacks_read_or_copied(po)) by {
            reveal(readbacks_read_or_copied);
        }
        assert(tables_opened::<L::Kinds, K::Unit>(v.raw(), v.keys().parts, po, p as int)) by {
            reveal(tables_opened);
        }
        lemma_reads_on_hosts(
            v.raw(),
            p as int,
            po.spec_host_units(),
            po.spec_plan_host_reads(),
            po.spec_read_hosts(),
        );
        assert(plan_opened::<L, B, K>(po, *v, *k, links@, lists.1@, p as int));
        assert(hosts_own(po.spec_host_units())) by {
            reveal(hosts_own);
        }
    }
    Ok(po)
}

} // verus!
