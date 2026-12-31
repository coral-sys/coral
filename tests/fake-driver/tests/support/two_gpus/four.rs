//! **A small Gemma 3 for four fake GPUs**: two layers, one with a sliding window and one that sees
//! all words, with twice the heads, feed-forward columns and tokens that the kernels of two GPUs
//! are cut for. So a quarter of it is a half of what they serve, and each part of a plan for four
//! is asked of the served entry for one of two.
//!
//! The joins alone are not: the served sum and the served join of the logits are over two ranks.
//! [`wider`] makes them over four. **No card ever ran these two**, no list but this model's own has
//! them, and they are in no catalog but [`catalog`]'s, which a served build cannot reach. The
//! collectives have the launch digests of a group of four under the made-up band table
//! (`coral_fake_driver::BANDS_MADE_UP`).
use super::widths::{as_of_two, build_changed, Cut, GEMMA, VOCAB};
use super::{
    collectives, config_of, constants, keep, small_whole, with_files, zeros, Built, Collective,
    Small, CLASSES, PAGES,
};
use coral_backend_hip::rccl::{library_set_digest, settings, TUNER_SHA256};
use coral_fake_driver::{BANDS_MADE_UP, TABLE_MADE_UP};
use coral_backend_gpu::device::comm::coll_code;
use coral_backend_gpu::key::coll_code_key;
use coral_backend_gpu::launch_digest::launch_digest;
use coral_backend_gpu_init::Pins;
use coral_gemma3_mi210::MI210_GEMMA3;
use coral_driver_ffi::gpu::CollOp;
use coral_gemma3_mi210::kernels;
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::data::{
    ArgWire, AssertWire, CellWire, EventWire, LaunchWire, LinearWire, OperandWire, PolicyWire,
    TargetWire, ViewWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, KernelCatalogWire, KernelEntryWire, NeedWire, PartPatternWire,
    WordRuleWire,
};
use coral_plan_schema::open::OpenConfig;
use coral_plan_schema::token_step::{ops, TokenFamily as _};
use coral_test_plans::config as read_config;
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// The rows of the four GPUs in the device table, rank 0 first.
pub const FOUR: [u64; 4] = [1, 2, 3, 4];
const RANKS: usize = FOUR.len();
/// What the served entries of two are cut from: for a part, a model of half of the tokens; for what
/// a GPU computes whole, one of all of them.
const PART: Cut = GEMMA;
const WHOLE: Cut = GEMMA.of_tokens(2 * VOCAB);

static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(kernels::text);

/// The published configuration of Gemma 3 27B with two layers and the sizes of [`self`].
///
/// # Errors
/// It says one of them in other words.
fn config() -> Result<String, String> {
    let mut text = coral_test_plans::gemma3_27b::TWENTY_SEVEN_B.to_string();
    let sizes: [(&str, u64, u64); 6] = [
        ("num_hidden_layers", 62, 2),
        ("sliding_window_pattern", 6, 2),
        ("vocab_size", 262_208, 2 * VOCAB),
        ("intermediate_size", 21_504, 43_008),
        ("num_attention_heads", 32, 64),
        ("num_key_value_heads", 16, 32),
    ];
    for (key, served, small) in sizes {
        let from = format!("\"{key}\": {served}");
        match text.matches(&from).count() {
            1 => text = text.replace(&from, &format!("\"{key}\": {small}")),
            n => return Err(format!("the configuration says {from} {n} times")),
        }
    }
    Ok(text)
}

/// The launch digests of the collectives of the kernel table, in a group of two, each with its call
/// and the digest in a group of four.
type Digests = BTreeMap<Vec<u8>, Collective>;

static IN_FOUR: LazyLock<Result<Digests, String>> = LazyLock::new(|| {
    let (pin, of_two) = collectives()?;
    let under = settings(RANKS as u32, &TABLE_MADE_UP).ok_or("no settings for four ranks")?;
    let library = library_set_digest(pin, TUNER_SHA256);
    let of = |((op, dtype), two): Collective| {
        let call = [
            CollOp::AllReduceSum,
            CollOp::AllGather,
            CollOp::Broadcast { root: 0 },
        ];
        let call = call
            .into_iter()
            .nth(op.into())
            .ok_or("an operation that no device is asked for")?;
        let code = coll_code(call, dtype, &under).ok_or("an element type without a collective")?;
        Ok((
            two.to_vec(),
            ((op, dtype), launch_digest(&library, &coll_code_key(&code))),
        ))
    };
    of_two.into_iter().map(of).collect()
});

fn build_part(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build_changed(PART, &SERVED, &as_of_two(need), Ok)
}

fn build_whole(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build_changed(WHOLE, &SERVED, &as_of_two(need), Ok)
}

/// A quarter of the look-up of the tokens' rows: what the served entry builds for the first half
/// (the first quarter) or the second (the others), with the launch told this quarter's first row
/// and its bound on tokens raised to the vocabulary of this model.
fn build_rows(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut policy: PolicyWire = need.policy.clone();
    let op = need.ops.first().ok_or("a need without an operator")?.op;
    let words =
        &mut policy.ops[usize::try_from(op).map_err(|_| "an operator without a row")?].attributes;
    let [_, rows, _, first] = words[..] else {
        return Err("the words are not those of a part of a look-up");
    };
    words[3] = first.min(rows);
    let mut built = build_changed(
        PART,
        &SERVED,
        &NeedWire {
            policy: &policy,
            ..as_of_two(need)
        },
        Ok,
    )?;
    let [event] = &mut built.contract.events[..] else {
        return Err("a look-up is one launch");
    };
    let last = |vocab: u64| i64::try_from(vocab - 1).map_err(|_| "a token that does not fit");
    let (of_two, of_four) = (last(VOCAB)?, last(2 * VOCAB)?);
    for fact in &mut event.int_pre {
        if let AssertWire::AllHold { conclusion, .. } = fact {
            if conclusion.linear.constant == of_two {
                conclusion.linear.constant = of_four;
            }
        }
    }
    // `tok, held, out, rows, n, first, rows_held`.
    let Some(ArgWire::Scalar { value, .. }) =
        event.launches.first_mut().and_then(|l| l.args.get_mut(5))
    else {
        return Err("the look-up is not told its first row");
    };
    value.linear.constant = i64::try_from(first).map_err(|_| "a row that does not fit")?;
    Ok(built)
}

/// A join of four, made of the served join of the first two of its parts.
fn build_join(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let [op] = &need.ops[..] else {
        return Err("a join is of one node");
    };
    let parts = op.inputs.iter().map(|n| (n.base, n.sub));
    if need.ranks.len() != RANKS || !parts.eq((1..=RANKS as u64).map(|sub| (op.node.base, sub))) {
        return Err("the combine does not join the four parts of its node");
    }
    let mut policy: PolicyWire = need.policy.clone();
    let mut two = op.clone();
    two.inputs.truncate(2);
    let words = &mut policy.ops[usize::try_from(op.op).map_err(|_| "an operator without a row")?]
        .attributes;
    match words[..] {
        [_, 4, _] => words[1] = 2,
        [1, ..] if words.len() == 1 + RANKS => {
            words.truncate(3);
            two.len /= 2;
        }
        _ => return Err("the words are not those of a join of four"),
    }
    let asked = NeedWire {
        policy: &policy,
        ops: vec![two],
        ranks: need.ranks[..2].to_vec(),
        ..need.clone()
    };
    build_changed(PART, &SERVED, &asked, |built| wider(built, need))
}

/// Every number of `v` as `f` says.
fn renumbered(v: &mut ViewWire, f: &impl Fn(i64) -> i64) {
    let linear = |l: &mut LinearWire| {
        l.constant = f(l.constant);
        l.terms.iter_mut().for_each(|(k, _)| *k = f(*k));
    };
    v.bounds.iter_mut().for_each(linear);
    let cells = |c: &mut CellWire| linear(&mut c.offset.linear);
    v.cells.iter_mut().chain(&mut v.write_units).for_each(cells);
}

/// **The join `b` of two ranks, over four.** What rank 1 has, ranks 2 and 3 have too, in buffers of
/// their own. In a join of the logits each rank's gathered copy has the four shards one after
/// another, and a row of the result is twice as long.
fn wider(mut b: BuiltWire, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let digests = IN_FOUR.as_ref().map_err(|_| "no digests for four ranks")?;
    // Rank 1's buffers, and for each its number on ranks 2 and 3.
    let own: Vec<_> = b
        .buffers
        .iter()
        .filter(|r| r.rank == Some(1))
        .cloned()
        .collect();
    let mut next = b
        .buffers
        .iter()
        .map(|r| r.buffer.0)
        .max()
        .ok_or("a join without a buffer")?
        + 1;
    let mut on: [BTreeMap<u64, u64>; RANKS] = Default::default();
    for (r, on) in on.iter_mut().enumerate().skip(2) {
        for role in &own {
            on.insert(role.buffer.0, next);
            b.buffers.push(coral_plan_schema::kernel::BufferRoleWire {
                buffer: BufferIxWire(next),
                rank: Some(r as u64),
                ..role.clone()
            });
            next += 1;
        }
    }
    let is_rank_1s = |v: &ViewWire| {
        v.cells
            .iter()
            .any(|c| own.iter().any(|r| r.buffer == c.buffer))
    };
    let view = |v: &ViewWire, r: usize| {
        let mut v = v.clone();
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        cells.for_each(|c| c.buffer.0 = on[r].get(&c.buffer.0).copied().unwrap_or(c.buffer.0));
        v
    };
    let views = |all: &mut Vec<ViewWire>| {
        let more: Vec<_> = all.iter().filter(|v| is_rank_1s(v)).cloned().collect();
        all.extend(
            (2..RANKS)
                .flat_map(|r| more.iter().map(move |v| (r, v)))
                .map(|(r, v)| view(v, r)),
        );
    };
    let launch = |l: &LaunchWire, r: usize| {
        let mut l = LaunchWire {
            rank: r as u64,
            device: need.ranks[r],
            ..l.clone()
        };
        for a in &mut l.args {
            if let ArgWire::Ptr { buffer, .. } = a {
                buffer.0 = on[r].get(&buffer.0).copied().unwrap_or(buffer.0);
            }
        }
        l
    };
    let mut events: Vec<EventWire> = vec![];
    for mut e in std::mem::take(&mut b.contract.events) {
        let several = e.launches.len() == 2;
        if !several && e.launches.first().map(|l| l.rank) != Some(1) {
            events.push(e);
            continue;
        }
        let of_1 = e
            .launches
            .last()
            .cloned()
            .ok_or("an event without a launch")?;
        if several {
            views(&mut e.reads);
            views(&mut e.writes);
            e.launches.extend((2..RANKS).map(|r| launch(&of_1, r)));
            for l in &mut e.launches {
                l.digest = digests
                    .get(&l.digest)
                    .ok_or("a collective that is not in the kernel table")?
                    .1
                    .to_vec();
            }
            events.push(e);
        } else {
            for r in 1..RANKS {
                events.push(EventWire {
                    launches: vec![launch(&of_1, r)],
                    reads: e.reads.iter().map(|v| view(v, r)).collect(),
                    writes: e.writes.iter().map(|v| view(v, r)).collect(),
                    ..e.clone()
                });
            }
        }
    }
    let node = need.ops[0].node.clone();
    let c = &mut b.contract;
    let (port, input) = c
        .inputs
        .last()
        .cloned()
        .zip(b.binding.inputs.last().cloned())
        .ok_or("a join without an input")?;
    let (out, output) = c
        .outputs
        .last()
        .cloned()
        .zip(b.binding.outputs.last().cloned())
        .ok_or("a join without an output")?;
    for r in 2..RANKS {
        c.inputs.push(coral_plan_schema::data::PortWire {
            view: view(&port.view, r),
            ..port.clone()
        });
        let mut from = input.clone();
        from.node.sub = r as u64 + 1;
        b.binding.inputs.push(from);
        c.outputs.push(coral_plan_schema::data::OutputWire {
            view: view(&out.view, r),
            ..out.clone()
        });
        b.binding.outputs.push(TargetWire {
            node: output.node.clone(),
            ..output.clone()
        });
    }
    let [body] = &mut c.body[..] else {
        return Err("a join computes one node");
    };
    body.args = (0..RANKS as u64).map(OperandWire::Input).collect();
    let row = body.len.linear.constant;
    c.events = events;
    if need
        .policy
        .ops
        .get(need.ops[0].op as usize)
        .is_some_and(|o| o.attributes.len() == 1 + RANKS)
    {
        longer(&mut b, row)?;
    }
    b.binding.body_nodes = vec![node];
    Ok(b)
}

/// The logits' join `b` with rows of four shards, where `row` says how many numbers a row of two
/// has.
fn longer(b: &mut BuiltWire, row: i64) -> Result<(), &'static str> {
    let c = &mut b.contract;
    c.body[0].len.linear.constant = 2 * row;
    let bytes = 2 * row;
    let long = |x: i64| if x == row || x == bytes { 2 * x } else { x };
    let mut whole = vec![];
    for e in &mut c.events {
        if e.launches.len() > 1 {
            // On each rank two shards more, as far after the second one as that is after the first.
            let second: Vec<_> = e
                .writes
                .iter()
                .filter(|v| v.cells[0].offset.linear.constant != 0)
                .cloned()
                .collect();
            if second.len() != RANKS {
                return Err("the gather does not write a second shard on each rank");
            }
            for times in 2..RANKS as i64 {
                for v in &second {
                    let mut v = v.clone();
                    let from = v.cells[0].offset.linear.constant;
                    let cells = v.cells.iter_mut().chain(&mut v.write_units);
                    cells.for_each(|c| c.offset.linear.constant += (times - 1) * from);
                    e.writes.push(v);
                }
            }
            continue;
        }
        for v in e.reads.iter_mut().chain(&mut e.writes) {
            whole.extend(v.cells.iter().map(|c| c.buffer));
            renumbered(v, &long);
        }
        for l in &mut e.launches {
            let ranks = |x: &mut i64| *x = if *x == 2 { RANKS as i64 } else { *x };
            ranks(&mut l.grid[1].linear.constant);
            match l.args.last_mut() {
                Some(ArgWire::Scalar { value, .. }) => ranks(&mut value.linear.constant),
                _ => return Err("the last word of the permute is not the number of ranks"),
            }
        }
    }
    c.outputs
        .iter_mut()
        .for_each(|o| renumbered(&mut o.view, &long));
    for r in b.buffers.iter_mut().filter(|r| whole.contains(&r.buffer)) {
        r.bytes.iter_mut().for_each(|n| *n *= 2);
    }
    Ok(())
}

/// The kernels of the small model on four GPUs: every entry of `kernels::text`, at the small
/// widths, for parts and copies of four.
fn catalog() -> KernelCatalogWire {
    let mut all = kernels::text();
    for e in &mut all.entries {
        let split = e
            .covers
            .parts
            .iter()
            .any(|p| matches!(p, PartPatternWire::Split { .. }));
        let join = e.id.contains("rccl_");
        for p in &mut e.covers.parts {
            match p {
                PartPatternWire::Split { count, .. }
                | PartPatternWire::Copy { count }
                | PartPatternWire::ByRows { count }
                | PartPatternWire::Alike { count }
                | PartPatternWire::AllRanks { count } => *count = RANKS as u64,
                PartPatternWire::Whole => {}
            }
        }
        if split || join { PART } else { WHOLE }.words(&mut e.covers);
        for p in e.covers.ops.iter_mut().filter(|_| join) {
            match &mut p.words[..] {
                [_, two @ WordRuleWire::Is(2), _] => *two = WordRuleWire::Is(RANKS as u64),
                [_, shard, _] => {
                    let shard = shard.clone();
                    p.words.extend(vec![shard; RANKS - 2]);
                    if let WordRuleWire::Is(row) = &mut p.len {
                        *row *= 2;
                    }
                }
                _ => {}
            }
        }
        let rows = e.covers.ops.iter().any(|o| o.op == ops::LOOKUP_ROWS);
        e.build = KernelBuild::Whole(match (join, split) {
            (true, _) => build_join,
            (false, true) if rows => build_rows,
            (false, true) => build_part,
            (false, false) => build_whole,
        });
    }
    // The last two quarters of the table of tokens: the second one's entry, each with its own first
    // row.
    let first = |e: &KernelEntryWire| match &e.covers.ops[..] {
        [o] if o.op == ops::LOOKUP_ROWS => o.words.last().cloned(),
        _ => None,
    };
    let second = all
        .entries
        .iter()
        .find(|e| matches!(first(e), Some(WordRuleWire::Is(1..))))
        .cloned();
    for (mut e, quarter) in second.into_iter().flat_map(|e| [(e.clone(), 2), (e, 3)]) {
        if let Some(WordRuleWire::Is(from)) = e.covers.ops[0].words.last_mut() {
            *from *= quarter;
        }
        e.id = format!("{}.{quarter}", e.id);
        all.entries.push(e);
    }
    for l in &mut all.batch_buckets {
        l.devices = RANKS as u64;
    }
    all
}

/// The small model for four GPUs, with its plans and files.
fn built() -> Result<Built, String> {
    let source = read_config(&config()?)?;
    let model = Gemma3Window.read(source).map_err(|e| format!("{e:?}"))?;
    let fixed = constants();
    let world = MI210_GEMMA3.config.world;
    let at = Placement {
        device_kind: fixed.device_kind,
        backend: fixed.backend,
        devices: FOUR.to_vec(),
        rows_per_page: world.page_rows,
        // A store for the layer that sees all words, and one for the sliding-window layer.
        pages: vec![PAGES; 2],
        slots: fixed.max_requests,
        recurrent_states: None,
        copy_digest: fixed.copy_digest,
        host_copy_digest: fixed.host_copy_digest.to_vec(),
        host_read_digest: fixed.host_read_digest.to_vec(),
        host_slice_digest: fixed.host_slice_digest.to_vec(),
    };
    // The target serves two; no target serves four.
    let on = Parallelism::of(&[RANKS], &HALVES);
    let mut plans =
        plans_on_gpus(&model, &on, &catalog(), &at).map_err(|e| format!("plan builder: {e:?}"))?;
    keep(&mut plans, &CLASSES);
    let mut built = with_files(GEMMA, model.reference, plans)?;
    built.made.bands = Some(BANDS_MADE_UP);
    let of_four = IN_FOUR
        .as_ref()
        .map_err(Clone::clone)?
        .values()
        .copied()
        .collect();
    let rccl = (built.rccl.0, of_four);
    Ok(Built { rccl, ..built })
}

/// **What startup opens the small model from on four GPUs**, whole, with the stand-in files' pins,
/// as `open_config` for two. Its checkpoint has 3.3 GB of zeros.
///
/// # Errors
/// What refused it: the plan builder, a stand-in file.
pub fn open_config() -> Result<(OpenConfig, Pins), String> {
    let built = built()?;
    let checkpoint = zeros(&built)?;
    config_of(RANKS, &built, checkpoint)
}

/// The same model for the engine's path, as `small_on` for two.
///
/// # Errors
/// As [`open_config`].
pub fn small() -> Result<Small, String> {
    small_whole(RANKS, built()?)
}
