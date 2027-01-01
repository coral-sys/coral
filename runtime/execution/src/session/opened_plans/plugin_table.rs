//! **Finds a plugin's own table of a plan, and refuses the plan where a contract finds a place by
//! one of its words** ([`table_of`]), once when the session opens.
//!
//! The plugin is handed the plan's numbers (`TablePlan`) and names its columns. Its table lies in
//! each part of the block that holds a byte of a column, and in each buffer that an upload copies
//! such a part into, with the slot that it goes through. Then the plan is refused where a place
//! could be found by one of its words (`check_isolated`): what a plugin's words mean is judged by
//! the facts stated of them, and no fact says who owns a place. No step repeats the check.
use super::launches_bound::{events_with_launches, WriterRefused};
use coral_runtime_table_checks::staged_facts::kept_block::kept::BlockColumns;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::{
    PluginBlockTable, PLUGIN_APART, PLUGIN_OUTSIDE, PLUGIN_ROWS,
};
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUpload, BlockUploads};
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_plan_dataflow::block_table::{BlockTable, TablePlan};
use coral_plan_dataflow::plugin_words::{
    by_memory, check_no_plugin_index, check_reader, is_in, real_formats, TableBytes,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::plugin_words::{
    closed_by_memory, contract_clear, event_gives_results, event_reads_none, formats_are,
    lemma_pushed, runs_on_none,
};
use coral_plan_units::bindings::node_eq;
use coral_plan_dataflow::table_writer::CopiedPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::{
    lemma_in_span, lemma_spans_len, spans_are,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::block_table::Column;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{
    AssertData, BindingData, ContractData, DeploymentData, DeviceKindData, EventData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;

verus! {

/// Where each upload leaves its part, for the plugin.
fn copies_of(list: &[BlockUpload]) -> (r: Vec<CopiedPart>) {
    let mut r: Vec<CopiedPart> = Vec::with_capacity(list.len());
    let mut i: usize = 0;
    while i < list.len()
        decreases list@.len() - i,
    {
        r.push(CopiedPart { dev: list[i].dev, start: list[i].part.start, end: list[i].part.end });
        i += 1;
    }
    r
}

/// `x - from` in a buffer's bytes, or `None` where it does not fit.
fn less(x: usize, from: usize) -> (r: Option<i64>)
    ensures
        r matches Some(v) ==> v == x - from,
{
    if x > i64::MAX as usize || from > i64::MAX as usize {
        return None;
    }
    Some(x as i64 - from as i64)
}

/// Byte `o` of buffer `b` is on the list `ts`.
pub closed spec fn on_list(ts: Seq<TableBytes>, b: u64, o: int) -> bool {
    exists|t: int| 0 <= t < ts.len() && (#[trigger] ts[t]).0 == b && ts[t].1 <= o < ts[t].2
}

/// Byte `j` of the block is on `ts` in each of the first `n` parts that hold it.
pub closed spec fn parts_on(
    parts: Seq<(BufferIx, usize, usize)>,
    ts: Seq<TableBytes>,
    j: int,
    n: int,
) -> bool {
    forall|p: int|
        0 <= p < n && (#[trigger] parts[p]).1 <= j < parts[p].2 ==> on_list(
            ts,
            parts[p].0.0,
            j - parts[p].1,
        )
}

/// Byte `j` of the block is on `ts` for each of the first `n` uploads whose part holds it: in the
/// part, in the host's slot and in the GPU's copy.
pub closed spec fn uploads_on(list: Seq<BlockUpload>, ts: Seq<TableBytes>, j: int, n: int) -> bool {
    forall|u: int|
        0 <= u < n && (#[trigger] list[u]).part.start <= j < list[u].part.end ==> {
            &&& on_list(ts, list[u].part.buffer.0, j - list[u].part.start)
            &&& on_list(ts, list[u].slot.0, j - list[u].part.start)
            &&& on_list(ts, list[u].dev.0, j - list[u].part.start)
        }
}

/// **Every place of a table with the columns `columns` is on `ts`**: for each byte of each word,
/// the byte of each part of the host's block that holds it, and for each upload of such a part the
/// same byte of the part, of the host's slot and of the GPU's copy.
pub closed spec fn places_on(
    columns: Seq<Column>,
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    ts: Seq<TableBytes>,
) -> bool {
    forall|k: int, i: int, j: int|
        0 <= k < columns.len() && #[trigger] columns[k].has(i, j) ==> parts_on(
            parts,
            ts,
            j,
            parts.len() as int,
        ) && uploads_on(list, ts, j, list.len() as int)
}

/// The bytes of the span `s` are on `ts` in the first `np` parts and for the first `nu` uploads.
spec fn span_on(
    s: (usize, usize),
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    ts: Seq<TableBytes>,
    np: int,
    nu: int,
) -> bool {
    forall|j: int|
        #![trigger parts_on(parts, ts, j, np)]
        #![trigger uploads_on(list, ts, j, nu)]
        s.0 <= j < s.1 ==> parts_on(parts, ts, j, np) && uploads_on(list, ts, j, nu)
}

/// A longer list has what a shorter one has.
proof fn lemma_span_stays(
    s: (usize, usize),
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    (a, b): (Seq<TableBytes>, Seq<TableBytes>),
    np: int,
    nu: int,
)
    requires
        a.is_prefix_of(b) && span_on(s, parts, list, a, np, nu),
    ensures
        span_on(s, parts, list, b, np, nu),
{
    assert forall|x: u64, o: int| on_list(a, x, o) implies #[trigger] on_list(b, x, o) by {
        let t = choose|t: int| 0 <= t < a.len() && (#[trigger] a[t]).0 == x && a[t].1 <= o < a[t].2;
        assert(b[t] == a[t]);
    }
    assert forall|j: int|
        #![trigger parts_on(parts, b, j, np)]
        #![trigger uploads_on(list, b, j, nu)]
        s.0 <= j < s.1 implies parts_on(parts, b, j, np) && uploads_on(list, b, j, nu) by {
        assert(parts_on(parts, a, j, np) && uploads_on(list, a, j, nu));
    }
}

/// **Where a plugin's table lies in each buffer**, for columns at `spans` (first byte, byte after
/// the last) of the block: in each part of the block that holds a byte of one of them, and in each
/// buffer that an upload copies such a part into, from the part's first byte on. `None`: a place
/// that does not fit.
fn table_bytes(
    spans: &[(usize, usize)],
    parts: &[(BufferIx, usize, usize)],
    list: &[BlockUpload],
) -> (r: Option<Vec<TableBytes>>)
    ensures
        r matches Some(ts) ==> forall|k: int|
            0 <= k < spans@.len() ==> span_on(
                #[trigger] spans@[k],
                parts@,
                list@,
                ts@,
                parts@.len() as int,
                list@.len() as int,
            ),
{
    let mut ts: Vec<TableBytes> = Vec::new();
    let ghost (np, nu) = (parts@.len() as int, list@.len() as int);
    let mut k: usize = 0;
    while k < spans.len()
        invariant
            k <= spans@.len() && np == parts@.len() && nu == list@.len(),
            forall|x: int| 0 <= x < k ==> span_on(#[trigger] spans@[x], parts@, list@, ts@, np, nu),
        decreases spans@.len() - k,
    {
        let s = spans[k];
        let more = span_bytes(s, parts, list)?;
        let ghost before = ts@;
        let mut m: usize = 0;
        while m < more.len()
            invariant
                m <= more@.len() && ts@ == before + more@.subrange(0, m as int),
            decreases more@.len() - m,
        {
            ts.push(more[m]);
            m += 1;
            assert(more@.subrange(0, m as int) =~= more@.subrange(0, m - 1).push(more@[m - 1]));
        }
        proof {
            assert(more@.subrange(0, more@.len() as int) =~= more@);
            assert(ts@ == before + more@);
            lemma_one_more_span(spans@, parts@, list@, k as int, (before, more@), np, nu);
        }
        k += 1;
    }
    Some(ts)
}

/// What the list `b` has, it has behind `a` too.
proof fn lemma_span_behind(
    s: (usize, usize),
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    (a, b): (Seq<TableBytes>, Seq<TableBytes>),
    np: int,
    nu: int,
)
    requires
        span_on(s, parts, list, b, np, nu),
    ensures
        span_on(s, parts, list, a + b, np, nu),
{
    assert forall|x: u64, o: int| on_list(b, x, o) implies #[trigger] on_list(a + b, x, o) by {
        let t = choose|t: int| 0 <= t < b.len() && (#[trigger] b[t]).0 == x && b[t].1 <= o < b[t].2;
        assert((a + b)[a.len() + t] == b[t]);
    }
    assert forall|j: int|
        #![trigger parts_on(parts, a + b, j, np)]
        #![trigger uploads_on(list, a + b, j, nu)]
        s.0 <= j < s.1 implies parts_on(parts, a + b, j, np) && uploads_on(list, a + b, j, nu) by {
        assert(parts_on(parts, b, j, np) && uploads_on(list, b, j, nu));
    }
}

/// The first `k + 1` spans are on `before + more`: those before by `before`, span `k` by `more`.
proof fn lemma_one_more_span(
    spans: Seq<(usize, usize)>,
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    k: int,
    (before, more): (Seq<TableBytes>, Seq<TableBytes>),
    np: int,
    nu: int,
)
    requires
        0 <= k < spans.len() && span_on(spans[k], parts, list, more, np, nu),
        forall|x: int| 0 <= x < k ==> span_on(#[trigger] spans[x], parts, list, before, np, nu),
    ensures
        forall|x: int|
            0 <= x < k + 1 ==> span_on(#[trigger] spans[x], parts, list, before + more, np, nu),
{
    assert forall|x: int| 0 <= x < k + 1 implies span_on(
        #[trigger] spans[x],
        parts,
        list,
        before + more,
        np,
        nu,
    ) by {
        if x < k {
            lemma_span_stays(spans[x], parts, list, (before, before + more), np, nu);
        } else {
            lemma_span_behind(spans[x], parts, list, (before, more), np, nu);
        }
    }
}

/// Part `p` is done: where it holds a byte of `s`, `ts` has the span behind `before`, from the
/// part's first byte on.
proof fn lemma_next_part(
    s: (usize, usize),
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    (before, ts): (Seq<TableBytes>, Seq<TableBytes>),
    p: int,
)
    requires
        0 <= p < parts.len() && before.is_prefix_of(ts),
        span_on(s, parts, list, before, p, 0),
        parts[p].1 < s.1 && s.0 < parts[p].2 ==> before.len() < ts.len() && is_place(
            ts[before.len() as int],
            parts[p].0,
            s,
            parts[p].1,
        ),
    ensures
        span_on(s, parts, list, ts, p + 1, 0),
{
    lemma_span_stays(s, parts, list, (before, ts), p, 0);
    assert forall|j: int|
        #![trigger parts_on(parts, ts, j, p + 1)]
        #![trigger uploads_on(list, ts, j, 0)]
        s.0 <= j < s.1 implies parts_on(parts, ts, j, p + 1) && uploads_on(list, ts, j, 0) by {
        assert(parts_on(parts, ts, j, p));
        if parts[p].1 <= j < parts[p].2 {
            assert(ts[before.len() as int].0 == parts[p].0.0);
            assert(on_list(ts, parts[p].0.0, j - parts[p].1));
        }
    }
}

/// Upload `u` is done: where its part holds a byte of `s`, `ts` has the span behind `before` in the
/// part, in the host's slot and in the GPU's copy.
proof fn lemma_next_upload(
    s: (usize, usize),
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    (before, ts): (Seq<TableBytes>, Seq<TableBytes>),
    np: int,
    u: int,
)
    requires
        0 <= u < list.len() && before.is_prefix_of(ts),
        span_on(s, parts, list, before, np, u),
        list[u].part.start < s.1 && s.0 < list[u].part.end ==> {
            let m = before.len() as int;
            &&& m + 2 < ts.len()
            &&& is_place(ts[m], list[u].part.buffer, s, list[u].part.start)
            &&& is_place(ts[m + 1], list[u].slot, s, list[u].part.start)
            &&& is_place(ts[m + 2], list[u].dev, s, list[u].part.start)
        },
    ensures
        span_on(s, parts, list, ts, np, u + 1),
{
    let part = list[u].part;
    lemma_span_stays(s, parts, list, (before, ts), np, u);
    assert forall|j: int|
        #![trigger parts_on(parts, ts, j, np)]
        #![trigger uploads_on(list, ts, j, u + 1)]
        s.0 <= j < s.1 implies parts_on(parts, ts, j, np) && uploads_on(list, ts, j, u + 1) by {
        assert(parts_on(parts, ts, j, np) && uploads_on(list, ts, j, u));
        if part.start <= j < part.end {
            let m = before.len() as int;
            assert(ts[m].0 == part.buffer.0 && ts[m + 1].0 == list[u].slot.0 && ts[m + 2].0
                == list[u].dev.0);
            assert(on_list(ts, part.buffer.0, j - part.start));
            assert(on_list(ts, list[u].slot.0, j - part.start));
            assert(on_list(ts, list[u].dev.0, j - part.start));
        }
    }
}

/// `t` is the span `s` of the block in buffer `b`, which holds the block from byte `start` on.
spec fn is_place(t: TableBytes, b: BufferIx, s: (usize, usize), start: usize) -> bool {
    t.0 == b.0 && t.1 == s.0 - start && t.2 == s.1 - start
}

/// The places of the bytes `s` of the block.
fn span_bytes(s: (usize, usize), parts: &[(BufferIx, usize, usize)], list: &[BlockUpload]) -> (r:
    Option<Vec<TableBytes>>)
    ensures
        r matches Some(ts) ==> span_on(
            s,
            parts@,
            list@,
            ts@,
            parts@.len() as int,
            list@.len() as int,
        ),
{
    let (first, end) = s;
    let mut ts: Vec<TableBytes> = Vec::new();
    let mut p: usize = 0;
    while p < parts.len()
        invariant
            p <= parts@.len() && s == (first, end) && span_on(s, parts@, list@, ts@, p as int, 0),
        decreases parts@.len() - p,
    {
        let (buffer, start, stop) = parts[p];
        let ghost before = ts@;
        if start < end && first < stop {
            ts.push((buffer.0, less(first, start)?, less(end, start)?));
        }
        proof {
            lemma_next_part(s, parts@, list@, (before, ts@), p as int);
        }
        p += 1;
    }
    let mut u: usize = 0;
    while u < list.len()
        invariant
            u <= list@.len() && s == (first, end) && span_on(
                s,
                parts@,
                list@,
                ts@,
                parts@.len() as int,
                u as int,
            ),
        decreases list@.len() - u,
    {
        let part = &list[u].part;
        let ghost before = ts@;
        if part.start < end && first < part.end {
            let (lo, hi) = (less(first, part.start)?, less(end, part.start)?);
            ts.push((part.buffer.0, lo, hi));
            ts.push((list[u].slot.0, lo, hi));
            ts.push((list[u].dev.0, lo, hi));
        }
        proof {
            lemma_next_upload(s, parts@, list@, (before, ts@), parts@.len() as int, u as int);
        }
        u += 1;
    }
    Some(ts)
}

/// `hosts` are the devices of `d` that are hosts: those, and no other.
pub closed spec fn hosts_are(d: DeploymentData, hosts: Seq<u64>) -> bool {
    forall|x: u64| #[trigger]
        hosts.contains(x) <==> x < d.devices@.len() && d.devices@[x as int].kind is Host
}

/// The devices of the table that are hosts.
fn hosts_of(d: &DeploymentData) -> (r: Vec<u64>)
    ensures
        hosts_are(*d, r@),
{
    let mut r: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < d.devices.len()
        invariant
            i <= d.devices@.len(),
            forall|x: u64| #[trigger]
                r@.contains(x) <==> x < i && d.devices@[x as int].kind is Host,
        decreases d.devices@.len() - i,
    {
        let ghost before = r@;
        if let DeviceKindData::Host = &d.devices[i].kind {
            r.push(i as u64);
            proof {
                lemma_pushed(before, i as u64);
            }
        }
        i += 1;
    }
    r
}

/// `b` is the slot of one of the uploads.
pub closed spec fn slot_of(list: Seq<BlockUpload>, b: u64) -> bool {
    exists|i: int| 0 <= i < list.len() && (#[trigger] list[i]).slot.0 == b
}

/// Event `e` runs on hosts alone and writes into slots of the uploads alone.
pub closed spec fn fills_slots(list: Seq<BlockUpload>, e: EventData, hosts: Seq<u64>) -> bool {
    &&& forall|l: int|
        0 <= l < e.launches@.len() ==> hosts.contains((#[trigger] e.launches@[l]).device)
    &&& forall|v: int, u: int|
        #![trigger e.writes@[v].write_units@[u]]
        0 <= v < e.writes@.len() && 0 <= u < e.writes@[v].write_units@.len() ==> slot_of(
            list,
            e.writes@[v].write_units@[u].buffer.0,
        )
}

/// **Unit `x`, with contract `k`, is the engine's own way of the block to a GPU**: an upload, or
/// the host's copy of a part into the slot of one. The host runs no kernel of a plugin.
pub closed spec fn way_of_block(
    list: Seq<BlockUpload>,
    x: int,
    k: ContractData,
    hosts: Seq<u64>,
) -> bool {
    ||| exists|i: int| 0 <= i < list.len() && (#[trigger] list[i]).unit == x
    ||| forall|e: int|
        0 <= e < k.events@.len() ==> fills_slots(list, #[trigger] k.events@[e], hosts)
}

/// `slot_of`, decided.
fn is_slot(list: &[BlockUpload], b: u64) -> (r: bool)
    ensures
        r ==> slot_of(list@, b),
{
    let mut i: usize = 0;
    while i < list.len()
        decreases list@.len() - i,
    {
        if list[i].slot.0 == b {
            assert(list@[i as int].slot.0 == b);
            return true;
        }
        i += 1;
    }
    false
}

/// `fills_slots`, decided.
fn is_filling_slots(list: &[BlockUpload], e: &EventData, hosts: &[u64]) -> (r: bool)
    ensures
        r ==> fills_slots(list@, *e, hosts@),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len() && forall|y: int|
                0 <= y < l ==> hosts@.contains((#[trigger] e.launches@[y]).device),
        decreases e.launches@.len() - l,
    {
        if !is_in(hosts, e.launches[l].device) {
            return false;
        }
        l += 1;
    }
    let mut v: usize = 0;
    while v < e.writes.len()
        invariant
            v <= e.writes@.len(),
            forall|w: int, u: int|
                #![trigger e.writes@[w].write_units@[u]]
                0 <= w < v && 0 <= u < e.writes@[w].write_units@.len() ==> slot_of(
                    list@,
                    e.writes@[w].write_units@[u].buffer.0,
                ),
        decreases e.writes@.len() - v,
    {
        let units = &e.writes[v].write_units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                v < e.writes@.len() && *units == e.writes@[v as int].write_units,
                u <= units@.len() && forall|y: int|
                    0 <= y < u ==> slot_of(list@, (#[trigger] units@[y]).buffer.0),
            decreases units@.len() - u,
        {
            if !is_slot(list, units[u].buffer.0) {
                return false;
            }
            u += 1;
        }
        v += 1;
    }
    true
}

/// `way_of_block`, decided.
fn is_way_of_block(list: &[BlockUpload], x: usize, k: &ContractData, hosts: &[u64]) -> (r: bool)
    ensures
        r ==> way_of_block(list@, x as int, *k, hosts@),
{
    let mut i: usize = 0;
    while i < list.len()
        decreases list@.len() - i,
    {
        if list[i].unit == x {
            assert(list@[i as int].unit == x);
            return true;
        }
        i += 1;
    }
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len() && forall|y: int|
                0 <= y < e ==> fills_slots(list@, #[trigger] k.events@[y], hosts@),
        decreases k.events@.len() - e,
    {
        if !is_filling_slots(list, &k.events[e], hosts) {
            return false;
        }
        e += 1;
    }
    true
}

/// The contract of unit `x` of plan `q`, or a refusal.
fn contract_at(d: &DeploymentData, q: usize, x: usize) -> (r: Result<&ContractData, WriterRefused>)
    requires
        q < d.plans@.len() && x < d.plans@[q as int].units@.len(),
    ensures
        r matches Ok(k) ==> {
            let c = d.plans@[q as int].units@[x as int].contract.0;
            c < d.contracts@.len() && *k == d.contracts@[c as int]
        },
{
    let c = d.plans[q].units[x].contract.0;
    if c >= d.contracts.len() as u64 {
        return Err(WriterRefused { unit: Some(x), why: "a unit has no contract" });
    }
    Ok(&d.contracts[c as usize])
}

/// **No unit of plan `q` finds a place by a word on `ts`** (`contract_clear`).
pub closed spec fn plan_clear(d: DeploymentData, q: int, ts: Seq<TableBytes>) -> bool {
    forall|x: int|
        0 <= x < d.plans@[q].units@.len() ==> {
            let c = (#[trigger] d.plans@[q].units@[x]).contract.0;
            c < d.contracts@.len() && contract_clear(d.plans@[q].frame, d.contracts@[c as int], ts)
        }
}

/// Each buffer of `made` is on the list `ts`, whole.
pub closed spec fn whole_on(made: Seq<u64>, ts: Seq<TableBytes>) -> bool {
    forall|b: u64| #[trigger] made.contains(b) ==> ts.contains((b, 0i64, i64::MAX))
}

/// What `check_reader` says of contract `k`, with the buffers `made` of the results.
pub closed spec fn reader_right(
    f: FrameData,
    k: ContractData,
    bytes: Seq<TableBytes>,
    hosts: Seq<u64>,
    formats: Seq<u64>,
    made: Seq<u64>,
) -> bool {
    forall|e: int|
        0 <= e < k.events@.len() ==> event_reads_none(f, #[trigger] k.events@[e], bytes)
            || event_gives_results(k, k.events@[e], formats, made) && runs_on_none(
            k.events@[e],
            hosts,
        )
}

/// Unit `x` of plan `q` is the block's own way to a GPU, or each event of it that may read the
/// table at `bytes` gives results of real numbers alone, whose buffers are on `ts`.
pub closed spec fn unit_gives_results(
    d: DeploymentData,
    q: int,
    x: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    ts: Seq<TableBytes>,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[x].contract.0 as int];
    way_of_block(list, x, k, numbers.0) || exists|made: Seq<u64>| #[trigger]
        reader_right(d.plans@[q].frame, k, bytes, numbers.0, numbers.1, made) && whole_on(made, ts)
}

/// `unit_gives_results` of a unit whose results are `made`.
proof fn lemma_unit_gives(
    d: DeploymentData,
    q: int,
    x: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    ts: Seq<TableBytes>,
    made: Seq<u64>,
)
    requires
        reader_right(
            d.plans@[q].frame,
            d.contracts@[d.plans@[q].units@[x].contract.0 as int],
            bytes,
            numbers.0,
            numbers.1,
            made,
        ),
        whole_on(made, ts),
    ensures
        unit_gives_results(d, q, x, bytes, list, numbers, ts),
{
}

/// `unit_gives_results` of a unit that is the engine's own way of the block to a GPU.
proof fn lemma_way_gives(
    d: DeploymentData,
    q: int,
    x: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    ts: Seq<TableBytes>,
)
    requires
        way_of_block(list, x, d.contracts@[d.plans@[q].units@[x].contract.0 as int], numbers.0),
    ensures
        unit_gives_results(d, q, x, bytes, list, numbers, ts),
{
}

/// **Plan `q`, whose plugin's table lies at `bytes`, goes by none of its words.** There is a list
/// `ts` of bytes, the table's own among them, by which no contract of the plan finds a place; and
/// whatever a launch that reads the table writes is a result of real numbers that is on that list.
pub closed spec fn plan_isolated(
    d: DeploymentData,
    q: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    ts: Seq<TableBytes>,
) -> bool {
    &&& bytes.is_prefix_of(ts) && plan_clear(d, q, ts)
    &&& forall|x: int|
        0 <= x < d.plans@[q].units@.len() ==> #[trigger] unit_gives_results(
            d,
            q,
            x,
            bytes,
            list,
            numbers,
            ts,
        )
}

/// **Plan `q` goes by no word of a plugin's table with the columns `columns`.** The lists of
/// `plan_isolated` are the plan's own: its hosts, the formats of real numbers, and every place of
/// the table, in the parts `parts` of the host's block and by the uploads `list`, with every other
/// number of the same memory.
pub closed spec fn table_isolated(
    d: DeploymentData,
    q: int,
    columns: Seq<Column>,
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
) -> bool {
    exists|hosts: Seq<u64>, formats: Seq<u64>, bytes: Seq<TableBytes>, ts: Seq<TableBytes>|
        {
            &&& #[trigger] plan_isolated(d, q, bytes, list, (hosts, formats), ts)
            &&& hosts_are(d, hosts) && formats_are(d.policy.codecs@, formats)
            &&& exists|at: Seq<TableBytes>| #[trigger]
                places_on(columns, parts, list, at) && closed_by_memory(
                    d.plans@[q].frame,
                    at,
                    bytes,
                )
        }
}

/// A longer list holds what a shorter one does.
proof fn lemma_units_stay(
    d: DeploymentData,
    q: int,
    n: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    a: Seq<TableBytes>,
    b: Seq<TableBytes>,
)
    requires
        a.is_prefix_of(b),
        forall|x: int|
            0 <= x < n ==> #[trigger] unit_gives_results(d, q, x, bytes, list, numbers, a),
    ensures
        forall|x: int|
            0 <= x < n ==> #[trigger] unit_gives_results(d, q, x, bytes, list, numbers, b),
{
    assert forall|x: int| 0 <= x < n implies #[trigger] unit_gives_results(
        d,
        q,
        x,
        bytes,
        list,
        numbers,
        b,
    ) by {
        assert(unit_gives_results(d, q, x, bytes, list, numbers, a));
        let k = d.contracts@[d.plans@[q].units@[x].contract.0 as int];
        if !way_of_block(list, x, k, numbers.0) {
            let made = choose|made: Seq<u64>| #[trigger]
                reader_right(d.plans@[q].frame, k, bytes, numbers.0, numbers.1, made) && whole_on(
                    made,
                    a,
                );
            lemma_whole_stays(made, a, b);
            assert(reader_right(d.plans@[q].frame, k, bytes, numbers.0, numbers.1, made));
        }
    }
}

/// One more unit is asked: those before it held by the list `a`, and it holds by the longer `b`.
proof fn lemma_one_more_unit(
    d: DeploymentData,
    q: int,
    n: int,
    bytes: Seq<TableBytes>,
    list: Seq<BlockUpload>,
    numbers: (Seq<u64>, Seq<u64>),
    a: Seq<TableBytes>,
    b: Seq<TableBytes>,
)
    requires
        a.is_prefix_of(b) && unit_gives_results(d, q, n, bytes, list, numbers, b),
        forall|x: int|
            0 <= x < n ==> #[trigger] unit_gives_results(d, q, x, bytes, list, numbers, a),
    ensures
        forall|x: int|
            0 <= x < n + 1 ==> #[trigger] unit_gives_results(d, q, x, bytes, list, numbers, b),
{
    lemma_units_stay(d, q, n, bytes, list, numbers, a, b);
    assert forall|x: int| 0 <= x < n + 1 implies #[trigger] unit_gives_results(
        d,
        q,
        x,
        bytes,
        list,
        numbers,
        b,
    ) by {
        if x >= n {
            assert(x == n);
        }
    }
}

proof fn lemma_whole_stays(made: Seq<u64>, a: Seq<TableBytes>, b: Seq<TableBytes>)
    requires
        a.is_prefix_of(b) && whole_on(made, a),
    ensures
        whole_on(made, b),
{
    assert forall|x: u64| #[trigger] made.contains(x) implies b.contains((x, 0i64, i64::MAX)) by {
        let i = choose|i: int| 0 <= i < a.len() && a[i] == (x, 0i64, i64::MAX);
        assert(b[i] == a[i]);
    }
}

/// `plan_clear`, or a refusal by the unit.
fn check_plan_clear(d: &DeploymentData, q: usize, ts: &[TableBytes]) -> (r: Result<
    (),
    WriterRefused,
>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_clear(*d, q as int, ts@),
{
    let mut x: usize = 0;
    while x < d.plans[q].units.len()
        invariant
            q < d.plans@.len() && x <= d.plans@[q as int].units@.len(),
            forall|y: int|
                0 <= y < x ==> {
                    let c = (#[trigger] d.plans@[q as int].units@[y]).contract.0;
                    c < d.contracts@.len() && contract_clear(
                        d.plans@[q as int].frame,
                        d.contracts@[c as int],
                        ts@,
                    )
                },
        decreases d.plans@[q as int].units@.len() - x,
    {
        let k = contract_at(d, q, x)?;
        if let Err(why) = check_no_plugin_index(k, &d.plans[q].frame, ts) {
            return Err(WriterRefused { unit: Some(x), why });
        }
        x += 1;
    }
    Ok(())
}

/// Buffer `i` of `made` is put on the list `before`, which has those in front of it.
proof fn lemma_one_more_on(made: Seq<u64>, before: Seq<TableBytes>, i: int)
    requires
        0 <= i < made.len(),
        forall|x: int| 0 <= x < i ==> before.contains((#[trigger] made[x], 0i64, i64::MAX)),
    ensures
        forall|x: int|
            0 <= x < i + 1 ==> before.push((made[i], 0i64, i64::MAX)).contains(
                (#[trigger] made[x], 0i64, i64::MAX),
            ),
{
    let after = before.push((made[i], 0i64, i64::MAX));
    assert(after[before.len() as int] == (made[i], 0i64, i64::MAX));
    assert forall|x: int| 0 <= x < i + 1 implies after.contains(
        (#[trigger] made[x], 0i64, i64::MAX),
    ) by {
        if x < i {
            let y = choose|y: int| 0 <= y < before.len() && before[y] == (made[x], 0i64, i64::MAX);
            assert(after[y] == before[y]);
        }
    }
}

/// Adds each buffer of `made`, whole, to `ts`.
fn add_buffers(ts: &mut Vec<TableBytes>, made: &[u64])
    ensures
        old(ts)@.is_prefix_of(final(ts)@),
        whole_on(made@, final(ts)@),
{
    let mut i: usize = 0;
    while i < made.len()
        invariant
            i <= made@.len() && old(ts)@.is_prefix_of(ts@),
            forall|x: int| 0 <= x < i ==> ts@.contains((#[trigger] made@[x], 0i64, i64::MAX)),
        decreases made@.len() - i,
    {
        let ghost before = ts@;
        ts.push((made[i], 0, i64::MAX));
        proof {
            lemma_one_more_on(made@, before, i as int);
        }
        i += 1;
    }
}

/// The nodes whose values the outputs of `k` that store into one of `made` are, by unit `x`'s
/// binding.
fn add_nodes(nodes: &mut Vec<NodeIdData>, k: &ContractData, b: &BindingData, made: &[u64]) {
    let mut o: usize = 0;
    while o < k.outputs.len() && o < b.outputs.len()
        decreases k.outputs@.len() - o,
    {
        let units = &k.outputs[o].view.write_units;
        let mut u: usize = 0;
        let mut of_these = false;
        while u < units.len()
            decreases units@.len() - u,
        {
            of_these = of_these || is_in(made, units[u].buffer.0);
            u += 1;
        }
        if of_these {
            nodes.push(b.outputs[o].node.clone());
        }
        o += 1;
    }
}

/// The buffers in which plan `p` begins with a kept value of one of `nodes`.
fn kept_buffers(d: &DeploymentData, p: usize, nodes: &[NodeIdData]) -> (r: Vec<u64>)
    requires
        p < d.plans@.len(),
{
    let mut r: Vec<u64> = Vec::new();
    let facts = d.plans[p].entry.as_slice();
    let mut f: usize = 0;
    while f < facts.len()
        decreases facts@.len() - f,
    {
        if let AssertData::Stores { view, target } = &facts[f] {
            let mut n: usize = 0;
            while n < nodes.len()
                decreases nodes@.len() - n,
            {
                if node_eq(&nodes[n], &target.node) {
                    let mut c: usize = 0;
                    while c < view.cells.len()
                        decreases view.cells@.len() - c,
                    {
                        r.push(view.cells[c].buffer.0);
                        c += 1;
                    }
                }
                n += 1;
            }
        }
        f += 1;
    }
    r
}

/// **Refuses plan `q`, whose plugin's table lies at `bytes`, where a place could be found by one of
/// its words**: by the word itself, or by the result of a launch that reads it.
///
/// A launch that reads the table gives results of real numbers alone (`check_reader`); the engine's
/// own way of the block to a GPU is free (`is_way_of_block`). No contract of this plan finds a
/// place by a word of the table or of such a result. And where a plan begins with such a result
/// that was kept, as rows in the pages are, no contract of that plan finds a place by it.
fn check_isolated(
    d: &DeploymentData,
    q: usize,
    bytes: Vec<TableBytes>,
    uploads: &[BlockUpload],
) -> (r: Result<(), WriterRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> exists|hosts: Seq<u64>, formats: Seq<u64>, ts: Seq<TableBytes>| #[trigger]
            plan_isolated(*d, q as int, bytes@, uploads@, (hosts, formats), ts) && hosts_are(
                *d,
                hosts,
            ) && formats_are(d.policy.codecs@, formats),
{
    let hosts = hosts_of(d);
    let formats = real_formats(d.policy.codecs.as_slice());
    let mut ts = bytes;
    let bytes = copy_bytes(ts.as_slice());
    let ghost numbers = (hosts@, formats@);
    let mut nodes: Vec<NodeIdData> = Vec::new();
    let mut x: usize = 0;
    while x < d.plans[q].units.len()
        invariant
            q < d.plans@.len() && bytes@.is_prefix_of(ts@),
            x <= d.plans@[q as int].units@.len() && numbers == (hosts@, formats@),
            forall|y: int|
                0 <= y < x ==> #[trigger] unit_gives_results(
                    *d,
                    q as int,
                    y,
                    bytes@,
                    uploads@,
                    numbers,
                    ts@,
                ),
        decreases d.plans@[q as int].units@.len() - x,
    {
        let k = contract_at(d, q, x)?;
        let ghost before = ts@;
        if !is_way_of_block(uploads, x, k, hosts.as_slice()) {
            let made = match check_reader(
                k,
                &d.plans[q].frame,
                bytes.as_slice(),
                hosts.as_slice(),
                formats.as_slice(),
            ) {
                Ok(made) => made,
                Err(why) => return Err(WriterRefused { unit: Some(x), why }),
            };
            add_buffers(&mut ts, made.as_slice());
            add_nodes(&mut nodes, k, &d.plans[q].units[x].binding, made.as_slice());
            proof {
                let c = d.plans@[q as int].units@[x as int].contract.0;
                assert(*k == d.contracts@[c as int]);
                lemma_unit_gives(*d, q as int, x as int, bytes@, uploads@, numbers, ts@, made@);
            }
        } else {
            proof {
                let c = d.plans@[q as int].units@[x as int].contract.0;
                assert(*k == d.contracts@[c as int]);
                lemma_way_gives(*d, q as int, x as int, bytes@, uploads@, numbers, ts@);
            }
        }
        proof {
            lemma_one_more_unit(*d, q as int, x as int, bytes@, uploads@, numbers, before, ts@);
        }
        x += 1;
    }
    check_plan_clear(d, q, ts.as_slice())?;
    assert(plan_isolated(*d, q as int, bytes@, uploads@, (hosts@, formats@), ts@));
    if nodes.is_empty() {
        return Ok(());
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        decreases d.plans@.len() - p,
    {
        let kept = kept_buffers(d, p, nodes.as_slice());
        if !kept.is_empty() {
            let mut of_plan: Vec<TableBytes> = Vec::new();
            add_buffers(&mut of_plan, kept.as_slice());
            check_plan_clear(d, p, of_plan.as_slice())?;
        }
        p += 1;
    }
    Ok(())
}

/// The same bytes once more.
fn copy_bytes(ts: &[TableBytes]) -> (r: Vec<TableBytes>)
    ensures
        r@ == ts@,
{
    let mut r: Vec<TableBytes> = Vec::with_capacity(ts.len());
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() && r@ == ts@.subrange(0, i as int),
        decreases ts@.len() - i,
    {
        r.push(ts[i]);
        i += 1;
        assert(ts@.subrange(0, i as int) =~= ts@.subrange(0, i - 1).push(ts@[i - 1]));
    }
    assert(ts@.subrange(0, ts@.len() as int) =~= ts@);
    r
}

/// The places of the spans are those of the columns' words.
proof fn lemma_places_on(
    columns: Seq<Column>,
    spans: Seq<(usize, usize)>,
    parts: Seq<(BufferIx, usize, usize)>,
    list: Seq<BlockUpload>,
    ts: Seq<TableBytes>,
)
    requires
        spans_are(columns, spans),
        forall|k: int|
            0 <= k < spans.len() ==> span_on(
                #[trigger] spans[k],
                parts,
                list,
                ts,
                parts.len() as int,
                list.len() as int,
            ),
    ensures
        places_on(columns, parts, list, ts),
{
    assert forall|k: int, i: int, j: int|
        0 <= k < columns.len() && #[trigger] columns[k].has(i, j) implies parts_on(
        parts,
        ts,
        j,
        parts.len() as int,
    ) && uploads_on(list, ts, j, list.len() as int) by {
        lemma_spans_len(columns, spans);
        lemma_in_span(columns, spans, k, i, j);
        assert(span_on(spans[k], parts, list, ts, parts.len() as int, list.len() as int));
        assert(parts_on(parts, ts, j, parts.len() as int));
    }
}

/// **Finds the plugin's table of plan `q`**, for its engine's tables `w`, its uploads `u` and the
/// parameter `steps` that counts its batch tokens, and refuses the plan where a contract goes by
/// one of its words (`check_isolated`). `Ok(None)`: the plan has none of the plugin's kernels.
pub fn table_of<T: BlockTable>(
    d: &DeploymentData,
    q: usize,
    w: &PlanBlockWriter,
    u: &BlockUploads<'_>,
    steps: u64,
) -> (r: Result<Option<PluginBlockTable<T>>, WriterRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(Some(t)) ==> t.fits(w.block_len as int) && table_isolated(
            *d,
            q as int,
            t.columns@,
            w.part_starts@,
            u.list@,
        ),
{
    let events = events_with_launches(d, q);
    let copies = copies_of(u.list);
    let p = TablePlan {
        len: w.block_len,
        parts: w.part_starts.as_slice(),
        copies: copies.as_slice(),
        events: events.as_slice(),
    };
    let found = match T::find(&p) {
        Ok(Some(t)) => t,
        Ok(None) => return Ok(None),
        Err(why) => return Err(WriterRefused { unit: None, why }),
    };
    let t = PluginBlockTable::of(found, Ghost(w.block_len as int));
    // Its columns share no byte with the engine's tables, and lie in the block. The check of the
    // plan's block asks it again with all its tables (`BlockBuilder::open`); here it comes before
    // the check of what the plan reads, which would refuse such a plan by another name.
    if let Some(engine) = BlockColumns::open(w) {
        if !t.lies_inside(engine.len) {
            return Err(WriterRefused { unit: None, why: PLUGIN_OUTSIDE });
        }
        if !t.is_beside(engine.tables.as_slice(), engine.len) {
            return Err(WriterRefused { unit: None, why: PLUGIN_APART });
        }
    }
    // A word for each batch token that the plan can have, and nothing between two words.

    let ranges = &d.plans[q].frame.params;
    if steps >= ranges.len() as u64 || !t.has_rows(ranges[steps as usize].1) {
        return Err(WriterRefused { unit: None, why: PLUGIN_ROWS });
    }
    let spans = t.spans(Ghost(w.block_len as int));
    let Some(at) = table_bytes(spans.as_slice(), w.part_starts.as_slice(), u.list) else {
        return Err(
            WriterRefused { unit: None, why: "a plugin's table lies too far into a buffer" },
        );
    };
    let ghost places = at@;
    proof {
        lemma_places_on(t.columns@, spans@, w.part_starts@, u.list@, places);
    }
    let bytes = by_memory(&d.plans[q].frame, at);
    let ghost all = bytes@;
    check_isolated(d, q, bytes, u.list)?;
    proof {
        assert(places_on(t.columns@, w.part_starts@, u.list@, places) && closed_by_memory(
            d.plans@[q as int].frame,
            places,
            all,
        ));
    }
    Ok(Some(t))
}

} // verus!
