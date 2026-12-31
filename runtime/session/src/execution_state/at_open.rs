//! **What a session works out of its startup before a device is asked for anything**: the step
//! schema that the rule's links and the deployment's graph give, how many buffer parts the plans of
//! one request name, and the requests of the largest record.
use coral_runtime_session_tables::lineage::{keys::ledger_for_kinds, DeviceFeed, AuxValueKind};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::keys::value_links;
use coral_runtime_execution::session::control::{
    StepInputForm, RuleStages, StepEdge, StepSchema, StepRule, StepWindow, StoreId,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::plans_opened;
use coral_runtime_execution::session::startup::VerifiedStartup;
use coral_runtime_execution::session::path::open::TableSizes;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, lemma_step_graph_links};
use super::calls::StepSchemaRefused;
use super::read_stores::{outside_pages, store_at};
use coral_runtime_table_checks::staged_facts::record_states::StoreTables;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_cache_writes::{caches_of, PagedCacheLayoutData};
use coral_spec::model::value::{TensorCodec, WordKindData};
use coral_plan_ir::plugin::links::Links;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;
use coral_plan_ir::data::kind_width;

verus! {

/// The place of edge `id` in `edges`.
fn edge_at(edges: &[StepEdge], id: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < edges@.len() && edges@[i as int].id == id,
        r is None ==> forall|i: int| 0 <= i < edges@.len() ==> (#[trigger] edges@[i]).id != id,
{
    let mut i: usize = 0;
    while i < edges.len()
        invariant
            i <= edges@.len() && forall|j: int| 0 <= j < i ==> (#[trigger] edges@[j]).id != id,
        decreases edges@.len() - i,
    {
        if edges[i].id == id {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Adds edge `id`, unless it is there.
fn add_edge(edges: &mut Vec<StepEdge>, id: u64, chains: bool, kept: bool)
    ensures
        old(edges)@.is_prefix_of(final(edges)@) && exists|i: int|
            0 <= i < final(edges)@.len() && (#[trigger] final(edges)@[i]).id == id,
{
    match edge_at(edges.as_slice(), id) {
        Some(i) => {
            proof {
                assert(edges@[i as int].id == id);
            }
        },
        None => {
            let ghost n = edges@.len() as int;
            edges.push(StepEdge { id, chains, kept });
            proof {
                assert(edges@[n].id == id);
            }
        },
    }
}

/// The parent edges of a step, as the rule's links name them. An input step follows the one before
/// it on the input edge. The steps inside a record do so on the edge for steps inside it. The edges
/// on which later steps keep the input's parent are kept edges.
fn edges_of(l: &Links) -> (r: Vec<StepEdge>) {
    let mut edges: Vec<StepEdge> = Vec::with_capacity(4);
    let mut kept = false;
    let mut k: usize = 0;
    while k < l.kept.len()
        invariant
            k <= l.kept@.len(),
        decreases l.kept@.len() - k,
    {
        kept = kept || l.kept[k] == l.input_edge;
        k += 1;
    }
    // A graph may not have a kept edge that chains beside another chain edge. The chain edge is the
    // one between records.
    add_edge(&mut edges, l.input_edge, true, kept);
    add_edge(&mut edges, l.across, l.across == l.within && l.across == l.input_edge, false);
    add_edge(&mut edges, l.within, false, false);
    k = 0;
    while k < l.kept.len()
        invariant
            k <= l.kept@.len(),
        decreases l.kept@.len() - k,
    {
        // The edge of an auxiliary input kind is none of these: the key of a batch token says what
        // it reads there, and no link names it.
        if !is_aux_input_edge(l, l.kept[k]) {
            add_edge(&mut edges, l.kept[k], false, true);
        }
        k += 1;
    }
    if let Some(f) = &l.feed {
        add_edge(&mut edges, f.edge, false, false);
    }
    edges
}

/// `e` is the edge of a kind of auxiliary input.
fn is_aux_input_edge(l: &Links, e: u64) -> (b: bool) {
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
        decreases l.aux_input_kinds@.len() - k,
    {
        if l.aux_input_kinds[k].edge == e {
            return true;
        }
        k += 1;
    }
    false
}

/// The kinds of auxiliary input of the rule's links, as the steps read them. `None`: one is for the
/// whole request, whose number needs a longer key than a batch token has, or a place token is past
/// 32 bits.
fn value_edges(l: &Links) -> (r: Option<Vec<AuxValueKind>>)
    ensures
        r matches Some(v) ==> v@.len() == l@.aux_input_kinds.len() && forall|k: int|
            0 <= k < v@.len() ==> (#[trigger] v@[k]).link() == value_links(l@)[k],
{
    let mut out: Vec<AuxValueKind> = Vec::new();
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len() && out@.len() == k,
            forall|i: int| 0 <= i < k ==> (#[trigger] out@[i]).link() == value_links(l@)[i],
        decreases l.aux_input_kinds@.len() - k,
    {
        let b = &l.aux_input_kinds[k];
        let Some(p) = &b.places else {
            return None;
        };
        if p.first > u32::MAX as u64 || p.rows > u32::MAX as u64 {
            return None;
        }
        out.push(
            AuxValueKind {
                id: b.edge,
                stage: b.stage,
                first: p.first as u32,
                tokens: p.rows as u32,
                together: p.together,
            },
        );
        proof {
            assert(out@[k as int].link() == value_links(l@)[k as int]);
        }
        k += 1;
    }
    Some(out)
}

/// The reads across steps of the deployment's graph, each of the store that keeps its source
/// (`store_at`): a window over a parent edge that reaches back from the step. The feed's and the
/// load's edge reach no store, and neither does a read of a value that is kept in no page: no page
/// waits for it. `stores`: how many there are, and the store of each of `caches`.
fn windows_of(
    d: &DeploymentData,
    l: &Links,
    edges: &[StepEdge],
    caches: &[PagedCacheLayoutData],
    stores: (usize, &[usize]),
) -> (r: Result<Vec<StepWindow>, StepSchemaRefused>) {
    let mut out: Vec<StepWindow> = Vec::new();
    let mut n: usize = 0;
    while n < d.reference_graph.nodes.len()
        invariant
            n <= d.reference_graph.nodes@.len(),
        decreases d.reference_graph.nodes@.len() - n,
    {
        let inputs = &d.reference_graph.nodes[n].inputs;
        let mut i: usize = 0;
        while i < inputs.len()
            invariant
                i <= inputs@.len(),
            decreases inputs@.len() - i,
        {
            let x = &inputs[i];
            let refused = StepSchemaRefused::Read { node: n, input: i };
            let fed = match &l.feed {
                Some(f) => f.edge == x.edge,
                None => false,
            };
            let here = x.lo == 0 && x.hi == Some(1u64) && x.pick.is_each();
            if x.edge != l.load_edge && !fed && !here && !is_aux_input_edge(l, x.edge) {
                let Some(edge) = edge_at(edges, x.edge) else {
                    return Err(refused);
                };
                let hi = match x.hi {
                    Some(h) if h <= u32::MAX as u64 => Some(h as u32),
                    Some(_) => return Err(refused),
                    None => None,
                };
                if x.lo > u32::MAX as u64 {
                    return Err(refused);
                }
                if !outside_pages(d, &x.source) {
                    let Some(store) = store_at(d, &x.source, caches, stores) else {
                        return Err(refused);
                    };
                    out.push(StepWindow { store: StoreId(store), edge, lo: x.lo as u32, hi });
                }
            }
            i += 1;
        }
        n += 1;
    }
    Ok(out)
}

/// The place in `edges` of the edge `id`, over which the rule goes on.
fn edge_of(edges: &[StepEdge], id: u64) -> (r: Result<usize, StepSchemaRefused>)
    ensures
        r matches Ok(i) ==> i < edges@.len() && edges@[i as int].id == id,
{
    match edge_at(edges, id) {
        Some(i) => Ok(i),
        None => Err(StepSchemaRefused::Edge { edge: id }),
    }
}

/// The form of one token of a request's input.
fn step_input_form(kind: WordKindData, row_shape: &[u64]) -> (r: Option<StepInputForm>)
    ensures
        r matches Some(f) ==> f.codec == TensorCodec::Int(kind) && f.shape@ == row_shape@,
{
    let mut width = kind_width(&kind);
    let mut shape: Vec<u64> = Vec::with_capacity(row_shape.len());
    let mut i: usize = 0;
    while i < row_shape.len()
        invariant
            i <= row_shape@.len() && shape@ == row_shape@.take(i as int),
        decreases row_shape@.len() - i,
    {
        width = width.checked_mul(row_shape[i])?;
        shape.push(row_shape[i]);
        proof {
            assert(row_shape@.take(i + 1) =~= row_shape@.take(i as int).push(row_shape@[i as int]));
        }
        i += 1;
    }
    proof {
        assert(row_shape@.take(i as int) =~= row_shape@);
    }
    if width > usize::MAX as u64 {
        return None;
    }
    Some(StepInputForm { codec: TensorCodec::Int(kind), shape, width: width as usize })
}

/// The input token that the input leaf of a step holds where only the GPU has its token: the
/// largest signed number in each four bytes, which `u32` and `i32` read alike. That it is no token
/// of the rule is asked of the rule (`opened_rule::check_filler`).
// verus-lint: allow(bytes): one row, as the host writes it into the leaf
fn filler_token(width: usize) -> (r: Vec<u8>)
    ensures
        r@.len() == width,
{
    let mut r: Vec<u8> = Vec::with_capacity(width);
    let mut i: usize = 0;
    while i < width
        invariant
            i <= width && r@.len() == i,
        decreases width - i,
    {
        r.push(
            if i % 4 == 3 {
                0x7f
            } else {
                0xff
            },
        );
        i += 1;
    }
    r
}

/// **The step schema of a session**: the rule's links over the deployment's graph, with input rows
/// of `row_shape` words of kind `kind` each. `stores`: how many stores keep values between steps,
/// and the store of each kept cache. A refusal names a read across steps whose source no store or
/// more than one keeps, a window over an edge that the rule does not name, or numbers too large. A
/// rule with a feed edge gets it, and the token that a leaf holds where only the GPU has the real
/// one (`filler_token`). `kept`: how many values are remembered after the requests that had them.
pub(in crate::execution_state) fn step_schema(
    d: &DeploymentData,
    l: &Links,
    stores: (usize, &[usize]),
    kind: WordKindData,
    row_shape: &[u64],
    kept: usize,
) -> (g: Result<StepSchema, StepSchemaRefused>)
    ensures
        g matches Ok(g) ==> schema_links(g) == step_graph_links(l@) && g.input_form.codec
            == TensorCodec::Int(kind) && g.input_form.shape@ == row_shape@,
{
    let edges = edges_of(l);
    let mut steps: u64 = 0;
    // One store keeps every value, so there is nothing to look up.
    let caches = if stores.0 > 1 {
        match caches_of(d, &mut steps) {
            Ok(cs) => cs,
            Err(_) => return Err(StepSchemaRefused::Caches),
        }
    } else {
        Vec::new()
    };
    let windows = if stores.0 == 0 {
        Vec::new()
    } else {
        windows_of(d, l, edges.as_slice(), caches.as_slice(), stores)?
    };
    let (input, across, within) = (
        edge_of(edges.as_slice(), l.input_edge)?,
        edge_of(edges.as_slice(), l.across)?,
        edge_of(edges.as_slice(), l.within)?,
    );
    let Some(input_form) = step_input_form(kind, row_shape) else {
        return Err(StepSchemaRefused::RowWidth);
    };
    let feed = match &l.feed {
        Some(f) => Some(
            DeviceFeed {
                at: edge_of(edges.as_slice(), f.edge)?,
                filler: filler_token(input_form.width),
            },
        ),
        None => None,
    };
    let rule = RuleStages {
        stage: l.stage,
        input_stage: l.input_stage,
        first_stage: l.first_stage,
        input_first: l.input_first,
        fed: l.fed,
        across,
        within,
        feed,
    };
    let Some(values) = value_edges(l) else {
        return Err(StepSchemaRefused::Places);
    };
    let numbers = ledger_for_kinds(values.as_slice(), kept);
    let g = StepSchema {
        rule,
        edges,
        input,
        chain: across,
        windows,
        load_edge: l.load_edge,
        load_stage: l.load_stage,
        input_form,
        values,
        numbers,
    };
    proof {
        reveal(schema_links);
        lemma_step_graph_links(l@);
        assert(g.links() =~= value_links(l@));
        assert(schema_links(g) =~= step_graph_links(l@));
    }
    Ok(g)
}

/// How many buffer parts of the devices' memory hold what requests keep between records: as many as
/// the plans of one request name.
pub(in crate::execution_state) fn count_buffer_parts<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>) -> (n: u32)
    requires
        o.spec_opened_plans().spec_plans().len() == o.served().raw().plans@.len(),
{
    let d = o.deployment().data();
    let mut n: u32 = 0;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            *d == o.served().raw() && o.spec_opened_plans().spec_plans().len() == d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        let p = o.plans().plan(q);
        if let (true, Some(x)) = (p.one_request(), p.params()) {
            let ranges = &d.plans[q].frame.params;
            // A plan that names no buffer part has one.
            let top = if x.names.buffer_part < ranges.len() as u64 {
                ranges[x.names.buffer_part as usize].1
            } else {
                0
            };
            if top >= 0 && top < u32::MAX as i64 && top as u32 + 1 > n {
                n = top as u32 + 1;
            }
        }
        q += 1;
    }
    n
}

/// The parameter of a plan that counts the requests of its records: the one that bounds the batched
/// requests (`request_count_param`), or else the one that a store's kernels run by
/// (`recurrent_states`: the plan's tables of each store). Where a store's parameter counts batch
/// tokens, each request has one batch token there. `None`: the plan names neither.
fn requests_param(request_count_param: Option<u64>, recurrent_states: &[Option<StoreTables>]) -> (r:
    Option<u64>) {
    if request_count_param.is_some() {
        return request_count_param;
    }
    let mut g: usize = 0;
    while g < recurrent_states.len()
        decreases recurrent_states@.len() - g,
    {
        if let Some(t) = &recurrent_states[g] {
            return Some(t.live);
        }
        g += 1;
    }
    None
}

/// The rows of the block table that has the fewest: a request has a row in each of them. `None`:
/// there is no table.
pub(in crate::execution_state) fn fewest_rows(tables: &[TableSizes]) -> (r: Option<usize>)
    ensures
        r is None ==> tables@.len() == 0,
        r matches Some(n) ==> forall|t: int|
            0 <= t < tables@.len() ==> n <= (#[trigger] tables@[t]).size.0,
{
    let mut least: Option<usize> = None;
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables@.len(),
            least is None ==> i == 0,
            least matches Some(n) ==> forall|t: int|
                0 <= t < i ==> n <= (#[trigger] tables@[t]).size.0,
        decreases tables@.len() - i,
    {
        let rows = tables[i].size.0;
        least =
        match least {
            Some(n) if n <= rows => Some(n),
            _ => Some(rows),
        };
        i += 1;
    }
    least
}

/// The most requests that one record of the plans holds, but no more than `slots`, the rows that
/// every block table has. A batcher that fills its records admits that many requests at once.
pub(in crate::execution_state) fn largest_record<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>, slots: Option<usize>) -> (n: u64) {
    o.facts();
    let d = o.deployment().data();
    proof {
        assert(o.spec_opened_plans().spec_plans().len() == d.plans@.len()) by {
            reveal(plans_opened);
        }
    }
    let mut n: u64 = 0;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            *d == o.served().raw() && o.spec_opened_plans().spec_plans().len() == d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        let ranges = &d.plans[q].frame.params;
        let places = o.plans().plan(q).table_places();
        if let Some(p) = requests_param(places.requests_param, places.recurrent_states.as_slice()) {
            if p < ranges.len() as u64 && ranges[p as usize].1 > 0 && ranges[p as usize].1 as u64
                > n {
                n = ranges[p as usize].1 as u64;
            }
        }
        q += 1;
    }
    match slots {
        Some(s) if (s as u64) < n => s as u64,
        _ => n,
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{edges_of, windows_of};
    use coral_graph_ir::data::*;
    use coral_plan_ir::data::*;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::ids::BufferIx;
    use coral_plan_ir::plugin::links::Links;
    use coral_plan_dataflow::kept_cache_writes::caches_of;
    use coral_spec::model::value::WordKindData;

    fn node(n: u64) -> NodeIdData {
        NodeIdData {
            base: NodeIx(n),
            sub: 0,
        }
    }

    fn lin(terms: &[(i64, u64)]) -> LinearData {
        let terms = terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect();
        LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        }
    }

    fn number(n: i64) -> LinearData {
        LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        }
    }

    /// What a plan reads of value `n` at its start: two rows of two numbers in each page of buffer
    /// `pool`, found through a block table.
    fn kept(n: u64, pool: u64) -> AssertData {
        let none = || AffineData {
            linear: lin(&[]),
            words: vec![],
        };
        let page = WordData {
            buffer: BufferIx(9),
            index: lin(&[(3, 2), (1, 3)]),
            kind: WordKindData::I32,
        };
        let offset = AffineData {
            linear: lin(&[(8, 4), (4, 1)]),
            words: vec![(64, page)],
        };
        AssertData::Stores {
            view: ViewData {
                rank: 5,
                bounds: [6, 2, 1, 3, 2].map(number).to_vec(),
                guards: vec![],
                cells: vec![CellData {
                    buffer: BufferIx(pool),
                    offset,
                    width: 4,
                }],
                write_units: vec![],
                codec: 0,
                lane: lin(&[]),
            },
            target: TargetData {
                node: node(n),
                group: none(),
                index: none(),
                element: none(),
                pin: None,
            },
        }
    }

    /// The links of a chain of single tokens on edge 0, with the load step on edge 1.
    fn links() -> Links {
        Links {
            across: 0,
            within: 0,
            kept: vec![],
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 1,
            first_stage: 1,
            stage: 1,
            fed: true,
            feed: None,
            output: NodeIx(5),
            leaves: vec![],
            load_edge: 1,
            load_stage: 0,
            aux_input_kinds: Vec::new(),
        }
    }

    /// Two values, 0 and 1. One node reads the first up to 4 steps back, another reads the second
    /// back to the first step, and a third reads a value of its own step and a weight. Each plan
    /// has the entry facts (value, pool) of its list.
    fn two_layers(plans: &[&[(u64, u64)]]) -> DeploymentData {
        let read = |n, edge, lo, hi| InputData {
            source: node(n),
            edge,
            lo,
            hi,
            pick: PickData::Each,
        };
        let of = |inputs| NodeData { op: 0, inputs };
        let nodes = vec![
            of(vec![]),
            of(vec![]),
            of(vec![read(0, 0, 0, Some(4))]),
            of(vec![read(1, 0, 0, None)]),
            of(vec![read(2, 0, 0, Some(1)), read(3, 1, 1, Some(2))]),
        ];
        let plan = |facts: &&[(u64, u64)]| PlanData {
            units: vec![],
            streams: 1,
            entry: facts.iter().map(|&(n, pool)| kept(n, pool)).collect(),
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![],
                buffers: vec![],
            },
            captured: None,
            hints: vec![],
        };
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphData {
                nodes,
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![],
            plans: plans.iter().map(plan).collect(),
        }
    }

    /// The store and the reach of each read across steps. There are `stores` stores, and `of` gives
    /// the store of each cache, in the order in which the plans first name the caches.
    fn windows(
        plans: &[&[(u64, u64)]],
        stores: usize,
        of: &[usize],
    ) -> Option<Vec<(u32, Option<u32>)>> {
        let (d, l) = (two_layers(plans), links());
        let caches = caches_of(&d, &mut 0)
            .unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
        let found = windows_of(&d, &l, &edges_of(&l), &caches, (stores, of)).ok()?;
        Some(found.iter().map(|w| (w.store.0, w.hi)).collect())
    }

    /// Two layers whose values lie in two stores: each read counts for the store of its own layer.
    #[test]
    fn a_read_counts_for_the_store_that_keeps_its_source() {
        let plans: &[&[(u64, u64)]] = &[&[(0, 0), (1, 1)], &[(1, 1), (0, 0)]];
        assert_eq!(
            windows(plans, 2, &[0, 1]),
            Some(vec![(0, Some(4)), (1, None)])
        );
        assert_eq!(
            windows(plans, 2, &[1, 0]),
            Some(vec![(1, Some(4)), (0, None)])
        );
        assert_eq!(
            windows(plans, 2, &[1, 1]),
            Some(vec![(1, Some(4)), (1, None)])
        );
    }

    /// A read of the ends of blocks reaches back whatever its range is, so it counts. The same
    /// range with each of its steps covers only the step itself and does not count.
    #[test]
    fn a_read_of_the_ends_of_blocks_counts_though_its_range_is_one_step() {
        let found = |pick| {
            let (mut d, l) = (two_layers(&[&[(0, 0), (1, 1)]]), links());
            d.reference_graph.nodes[2].inputs[0] = InputData {
                hi: Some(1),
                pick,
                ..d.reference_graph.nodes[2].inputs[0].clone()
            };
            let caches = caches_of(&d, &mut 0)
                .unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
            let found = windows_of(&d, &l, &edges_of(&l), &caches, (2, &[0, 1])).ok()?;
            Some(found.iter().map(|w| (w.store.0, w.hi)).collect::<Vec<_>>())
        };
        assert_eq!(
            found(PickData::Ends(4)),
            Some(vec![(0, Some(1)), (1, None)])
        );
        assert_eq!(found(PickData::Each), Some(vec![(1, None)]));
    }

    #[test]
    fn with_one_store_every_read_is_of_it() {
        assert_eq!(
            windows(&[&[(0, 0), (1, 1)]], 1, &[0, 0]),
            Some(vec![(0, Some(4)), (0, None)])
        );
        assert_eq!(
            windows(&[&[]], 1, &[]),
            Some(vec![(0, Some(4)), (0, None)]),
            "also of a value in no cache"
        );
    }

    /// A value whose place is a number of its own, such as a request's buffer part, has no page. So
    /// a read of it counts for no store, whether there is one store or two.
    #[test]
    fn a_read_of_a_value_outside_the_pages_counts_for_no_store() {
        let found = |stores: usize, of: &[usize], paged_too: bool| {
            let (mut d, l) = (two_layers(&[&[(1, 0)], &[(1, 0)]]), links());
            let mut fact = kept(0, 7);
            let AssertData::Stores { view, .. } = &mut fact else {
                panic!("a kept value")
            };
            view.cells[0].offset.words.clear();
            d.plans[1].entry.push(fact);
            if paged_too {
                d.plans[0].entry.push(kept(0, 0));
            }
            let caches = caches_of(&d, &mut 0)
                .unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
            let found = windows_of(&d, &l, &edges_of(&l), &caches, (stores, of)).ok()?;
            Some(found.iter().map(|w| (w.store.0, w.hi)).collect::<Vec<_>>())
        };
        assert_eq!(found(1, &[0], false), Some(vec![(0, None)]));
        assert_eq!(found(2, &[1], false), Some(vec![(1, None)]));
        // One plan that finds the value in a page is enough: the other reads alone may not decide
        // that old pages leave.
        assert_eq!(found(1, &[0], true), Some(vec![(0, Some(4)), (0, None)]));
        assert_eq!(found(2, &[1], true), Some(vec![(1, Some(4)), (1, None)]));
    }

    #[test]
    fn a_source_of_no_store_or_of_two_is_refused() {
        assert_eq!(
            windows(&[&[(0, 0)]], 2, &[0]),
            None,
            "no fact keeps the second value"
        );
        assert_eq!(
            windows(&[&[(0, 0), (1, 1)]], 2, &[0]),
            None,
            "a cache without a store"
        );
        assert_eq!(
            windows(&[&[(0, 0), (1, 1)]], 2, &[0, 2]),
            None,
            "a store that is not there"
        );
        // Each of two GPUs keeps its part of a value in a pool of its own. One store has both
        // parts, or verified startup refuses.
        let parts: &[&[(u64, u64)]] = &[&[(0, 0), (0, 2), (1, 1)]];
        assert_eq!(
            windows(parts, 2, &[0, 0, 1]),
            Some(vec![(0, Some(4)), (1, None)])
        );
        assert_eq!(windows(parts, 2, &[0, 1, 1]), None);
    }
}

#[cfg(test)]
mod requests_counted {
    use super::requests_param;
    use coral_runtime_table_checks::staged_facts::record_states::{StoreTableSet, StoreTables};
    use coral_plan_units::paged_read::TableAt;
    use coral_spec::model::value::WordKindData;

    /// A plan whose store is counted by batch tokens names no parameter for its batched requests:
    /// the store's own parameter says how many requests a record holds.
    #[test]
    fn a_plan_that_counts_by_its_store_is_not_passed_over() {
        let word = TableAt { buf: 0, at: 0 };
        let kind = WordKindData::I32;
        let at = StoreTableSet {
            from: word,
            to: word,
            has: word,
            cell: None,
            kind,
            has_kind: kind,
            requests: 8,
            keeps: 1,
            cut: None,
        };
        let store = StoreTables {
            inbox: at,
            live: 7,
            starts: None,
            pieces: false,
        };
        assert_eq!(
            requests_param(Some(3), &[Some(store)]),
            Some(3),
            "the batch rows' own comes first"
        );
        assert_eq!(requests_param(None, &[None, Some(store)]), Some(7));
        assert_eq!(
            requests_param(None, &[None]),
            None,
            "a plan of one request, the load or an update"
        );
    }
}
