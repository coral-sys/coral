//! **Two records in flight on separate buffers** (`run --slots`), the served depth-2 form. A second
//! record slot has its own activation and metadata regions; the weights and the KV pool are shared.
//! One graph is captured per slot.
//!
//! Ping-pong over `--depth2` steps: step k is slot k mod 2, every graph on stream 0 in record
//! order. Before step k, after step k - 2 (the same slot) has completed and while step k - 1 (the
//! other slot) may still run, that slot's results are read and its metadata is refilled on stream
//! 1, with new tokens and lengths. Every step's results are compared bit for bit with an eager pass
//! of the same sequence from the same KV pool:
//! - the writes of the calls from the last collective on (head, gather, permute);
//! - the picks and the error word;
//! - the KV cells the step writes.
//!
//! Two forms: disjoint (each slot its own requests and pages) and `--chain` (one continuing
//! sequence: each step reads the KV row its parent, the other slot's step still in flight, wrote).
//!
//! Control: after the run, a slot whose graph writes slot 0's activation copy must change slot 0's
//! results.

use super::*;

/// One slot's state, swapped into the rank while the slot runs: program, kernel arguments,
/// metadata, compared ranges, reference bytes.
struct Slot {
    prog: Program,
    args: Vec<Option<Vec<Arg>>>,
    meta: Vec<u8>,
    outs: Vec<(u32, u64, u64)>,
    reference: Vec<u8>,
}

fn swap(r: &mut Rank, s: &mut Slot) {
    std::mem::swap(&mut r.prog, &mut s.prog);
    std::mem::swap(&mut r.args, &mut s.args);
    std::mem::swap(&mut r.meta, &mut s.meta);
    std::mem::swap(&mut r.outs, &mut s.outs);
    std::mem::swap(&mut r.reference, &mut s.reference);
}

/// The slot for program `prog`: its kernel arguments, and its regions allocated where the rank has
/// none of that key (zero; the metadata is written at each refill).
fn make_slot(r: &mut Rank, cat: &Catalog, prog: Program) -> Result<Slot, String> {
    for (&i, (_, bytes)) in &prog.regions {
        if r.regions.contains_key(&i) {
            continue;
        }
        let n = usize::try_from(*bytes).map_err(|_| "region size")?;
        r.regions.insert(i, r.hip.malloc(n).map_err(err("malloc"))?);
        r.upload_with(i, 0, *bytes, &mut |_, c| c.fill(0))?;
        tick();
    }
    let mut args = Vec::new();
    for c in &prog.calls {
        args.push(match c.kind {
            CallKind::Kernel => Some(program::kernel_args(
                &prog,
                c,
                cat.manifests.get(&c.entry).ok_or("no manifest")?,
            )?),
            _ => None,
        });
    }
    Ok(Slot {
        prog,
        args,
        meta: Vec::new(),
        outs: Vec::new(),
        reference: Vec::new(),
    })
}

/// The ranges one step of `p` with metadata `meta` is compared on.
fn step_ranges(p: &Program, cat: &Catalog, meta: &[u8]) -> Vec<(u32, u64, u64)> {
    let last = p
        .calls
        .iter()
        .rposition(|c| matches!(c.kind, CallKind::AllReduce | CallKind::AllGather))
        .unwrap_or(0);
    let act = |reg: u32| p.regions.get(&reg).map(|x| x.0.as_str()) == Some("Activation");
    let mut v: Vec<(u32, u64, u64)> = writes(p, &cat.families)
        .into_iter()
        .filter(|w| w.call >= last && act(w.region))
        .map(|w| (w.region, w.off, w.end - w.off))
        .collect();
    if let Some(m) = program::meta_region(p) {
        for f in p
            .meta
            .values()
            .filter(|f| f.kind == "Picks" || f.kind == "ErrorWord")
        {
            v.push((m, f.offset, f.bytes));
        }
    }
    v.extend(program::kv_ranges(p, meta));
    v
}

/// Write slot `s`'s metadata for `step` into the swapped-in slot's metadata region, and set its
/// compared ranges.
fn refill(
    r: &mut Rank,
    cat: &Catalog,
    slot: usize,
    step: usize,
    chain: bool,
) -> Result<(), String> {
    let meta = if chain {
        program::metadata_chain(&r.prog, step)?
    } else {
        program::metadata_step(&r.prog, slot, step)?
    };
    let reg = program::meta_region(&r.prog).ok_or("no metadata region")?;
    let n = r.prog.regions.get(&reg).map_or(0, |x| x.1);
    let m = meta.clone();
    r.upload_with(reg, 0, n, &mut |at, c| {
        let a = at as usize;
        c.copy_from_slice(&m[a..a + c.len()]);
    })?;
    r.outs = step_ranges(&r.prog, cat, &meta);
    r.meta = meta;
    Ok(())
}

/// The digest of the swapped-in slot's compared ranges.
fn digest(r: &mut Rank) -> Result<[u8; 32], String> {
    let v = r.read_outputs()?;
    Ok(manifest::sha256(&v))
}

/// The KV pool back to its seeded bytes (as `open_rank` wrote it), so both passes start from the
/// same state.
fn reset_pool(r: &mut Rank) -> Result<(), String> {
    let pools: Vec<(u32, u64)> = r
        .prog
        .regions
        .iter()
        .filter(|(_, (k, _))| k == "State")
        .map(|(i, (_, b))| (*i, *b))
        .collect();
    for (i, b) in pools {
        let seed = (r.k as u64 + 1) * 1000 + u64::from(i);
        r.upload_with(i, 0, b, &mut |at, c| bf16_fill(seed, at, c))?;
    }
    tick();
    Ok(())
}

/// The two-slot ping-pong; returns whether every step matched and the control was caught.
pub(crate) fn run(
    r: &mut Rank,
    cat: &Catalog,
    o: &Opts,
    bar: &Barrier,
    tag: &str,
) -> Result<bool, String> {
    let base = 100;
    let n = o.depth2.max(4) & !1;
    // Slot 0 is the rank's own program; slot 1 a copy on its own activation and metadata regions;
    // the control's slot runs slot 1's metadata but writes slot 0's activation copy.
    let mut s1 = make_slot(
        r,
        cat,
        program::slot_copy(&r.prog, base, &["Activation", "Meta"]),
    )?;
    let mut sx = make_slot(r, cat, program::slot_copy(&r.prog, base, &["Meta"]))?;
    let saved_outs = r.outs.clone();
    println!(
        "SLOTS {tag} form={}",
        if o.chain {
            "chain: one continuing sequence, each step one position longer, reading the KV row its parent (the other slot's step, in flight) wrote"
        } else {
            "disjoint: each slot its own requests and pages; no step reads the other slot's rows"
        }
    );
    println!(
        "SLOTS {tag} graphs of both slots on stream 0 (one stream per GPU, record order); refills and reads on stream 1 after the slot's own completion; eager reference = the same interleaving"
    );
    // The eager pass: the same sequence, one step at a time, each step's digest kept.
    reset_pool(r)?;
    let mut want = Vec::with_capacity(n);
    for k in 0..n {
        let s = k % 2;
        if s == 1 {
            swap(r, &mut s1);
        }
        refill(r, cat, s, k, o.chain)?;
        bar.wait();
        r.issue()?;
        r.hip.stream_sync().map_err(err("sync"))?;
        want.push(digest(r)?);
        if s == 1 {
            swap(r, &mut s1);
        }
        tick();
    }
    // The graph pass, from the same pool: one graph per slot, then ping-pong.
    reset_pool(r)?;
    bar.wait();
    let (g0, _, _) = r.capture()?;
    swap(r, &mut s1);
    let (g1, _, _) = r.capture()?;
    swap(r, &mut s1);
    swap(r, &mut sx);
    let (gx, _, _) = r.capture()?;
    swap(r, &mut sx);
    let done = [
        r.hip.event_create(0).map_err(err("event"))?,
        r.hip.event_create(0).map_err(err("event"))?,
    ];
    let mut equal = 0usize;
    let mut first_bad = None;
    let t0 = Instant::now();
    r.copy_stream = 1;
    for k in 0..n + 2 {
        let s = k % 2;
        if s == 1 {
            swap(r, &mut s1);
        }
        // The same slot's previous step (k - 2) has completed: read and compare it, then refill for
        // step k.
        if k >= 2 {
            r.hip.event_sync(done[s]).map_err(err("event_sync"))?;
            let d = digest(r)?;
            if d == want[k - 2] {
                equal += 1;
            } else if first_bad.is_none() {
                first_bad = Some(k - 2);
            }
        }
        if k < n {
            refill(r, cat, s, k, o.chain)?;
            bar.wait();
            r.hip
                .graph_launch(if s == 0 { g0 } else { g1 })
                .map_err(err("graph_launch"))?;
            r.hip.event_record(done[s]).map_err(err("event_record"))?;
        }
        if s == 1 {
            swap(r, &mut s1);
        }
        tick();
    }
    r.copy_stream = 0;
    r.hip.stream_sync().map_err(err("sync"))?;
    let per = elapsed_ms(t0, Instant::now()) / n as f64;
    println!(
        "SLOTS {tag} steps={n} bit_equal={equal}/{n} first_mismatch={} ms_per_step={per:.3} (each step: final writes, picks, KV cells)",
        first_bad.map_or("none".to_string(), |k| k.to_string())
    );
    // Control: slot 0 with fresh metadata, its digest; then the slot writing slot 0's activations;
    // slot 0's digest must change.
    refill(r, cat, 0, n, o.chain)?;
    bar.wait();
    r.hip.graph_launch(g0).map_err(err("graph_launch"))?;
    r.hip.stream_sync().map_err(err("sync"))?;
    let d0 = digest(r)?;
    swap(r, &mut sx);
    refill(r, cat, 1, n + 1, o.chain)?;
    swap(r, &mut sx);
    bar.wait();
    r.hip.graph_launch(gx).map_err(err("graph_launch"))?;
    r.hip.stream_sync().map_err(err("sync"))?;
    let caught = digest(r)? != d0;
    tick();
    println!(
        "CONTROL {tag} two-slot shared-activation (a second slot writing slot 0's copy changes slot 0's results) {}",
        if caught { "CAUGHT" } else { "MISSED" }
    );
    r.outs = saved_outs;
    Ok(equal == n && caught)
}
