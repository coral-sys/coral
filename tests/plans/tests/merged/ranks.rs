//! The contracts of the kernels of N ranks on one device, of which nothing runs here: the CPU's for
//! a part or a copy, and the join of N parts by one launch, which reads the N parts and writes a
//! whole value for each rank.
use coral_cpu_kernels::{catalog_for, TARGET};
use coral_plan_schema::data::*;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::ops;
use coral_planner_lm::plan::halves::CONCAT;
use coral_planner_lm::plan::Plans;
use coral_test_plans::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};

/// The digest of the sum of N parts.
pub(crate) const SUM_PARTS: [u8; 32] = [0x51; 32];
/// The digest of N parts side by side.
pub(crate) const CONCAT_PARTS: [u8; 32] = [0x52; 32];

/// The ranks' devices, a pool of `pages` pages of `rows_per_page` rows and 32 request slots.
pub(crate) fn placement(devices: Vec<u64>, rows_per_page: u64, pages: u64) -> Placement {
    Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices,
        rows_per_page,
        pages: vec![pages],
        slots: 32,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    }
}

/// The CPU's kernel over the first `N` operations of `need`, run by the need's rank. A copy goes by
/// the name of the rank's first one.
pub(crate) fn on_rank<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut kernels = catalog_for(&[need.bucket]);
    kernels.entries.retain(|e| e.covers.ops.len() == N);
    let whole = NeedWire {
        ops: need.ops.get(..N).ok_or("too few operations")?.to_vec(),
        part: PartNeedWire::Whole,
        ..need.clone()
    };
    let mut built = kernels
        .select(&whole)
        .map_err(|_| "the CPU has no kernel of these operators")?
        .built;
    if matches!(need.part, PartNeedWire::Copy { .. }) {
        let b = &mut built.binding;
        let targets = b.inputs.iter_mut().chain(&mut b.outputs);
        for n in b.body_nodes.iter_mut().chain(targets.map(|t| &mut t.node)) {
            if whole.ops.iter().any(|o| o.node == *n) {
                n.sub = 1;
            }
        }
    }
    // The page table lies on the device once: every rank reads the first one's, since an update
    // plan writes one table a device.
    let kept = built.buffers.iter_mut().filter(|b| b.persistent);
    kept.for_each(|b| b.rank = Some(0));
    Ok(built)
}

/// The start of a buffer, as a launch's argument.
pub(crate) fn ptr(buffer: BufferIxWire) -> ArgWire {
    ArgWire::Ptr {
        buffer,
        offset: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        },
    }
}

fn number(n: u64) -> ArgWire {
    ArgWire::Scalar {
        value: AffineWire {
            linear: LinearWire {
                constant: n as i64,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        },
        width: 8,
    }
}

/// `v` in buffer `to`.
fn in_buffer(v: &ViewWire, to: BufferIxWire) -> ViewWire {
    let mut v = v.clone();
    v.cells
        .iter_mut()
        .chain(&mut v.write_units)
        .for_each(|c| c.buffer = to);
    v
}

/// Whether `e` is the CPU's kernel that computes the one operator `id` for every row.
pub(crate) fn computes(e: &KernelEntryWire, id: &str) -> bool {
    matches!(&e.covers.ops[..], [o] if o.op == id && o.mode == OpModeWire::Compute && o.steps == StepsWire::All)
}

/// The join of as many parts as there are ranks: the CPU's contract for the first two, and the
/// others beside them.
pub(crate) fn join(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (of, ranks) = (need.ops[0].clone(), need.ranks.len());
    let count = of.inputs.len();
    if count == 0 || !ranks.is_multiple_of(count) {
        return Err("a join of parts that the ranks cannot have as many copies of each");
    }
    // Each part is read once, from the first rank that has it.
    let rank_of = |part: usize| part * (ranks / count);
    let words = &need.op_spec(&of).ok_or("no operator")?.attributes;
    let id = need.op_spec(&of).ok_or("no operator")?.id.as_str();
    let sum = id == ops::ADD;
    // The sum's words: numbers a row, parts. The others': 1, then what each part has of a row.
    let (part, grow) = if sum {
        (words[0], 1)
    } else {
        (of.len / count as u64, count as i64 / 2)
    };
    let two = NeedWire {
        ops: vec![NeedOpWire {
            inputs: of.inputs[..2].to_vec(),
            len: if sum { part } else { 2 * part },
            ..of.clone()
        }],
        ..need.clone()
    };
    let kernels = catalog_for(&[need.bucket]);
    let kernel = kernels
        .entries
        .iter()
        .find(|e| computes(e, if sum { ops::ADD } else { CONCAT }))
        .ok_or("the CPU has no kernel of this join")?;
    let mut built = kernel.build.of(&two)?;
    // The first two parts, the whole value, and the table of rows if there is one.
    for (at, rank) in [(0, 0), (1, rank_of(1)), (2, 0)] {
        built.buffers[at].rank = Some(rank as u64);
    }
    let whole_bytes = built.buffers[2].bytes.map(|b| b * grow as u64);
    built.buffers[2].bytes = whole_bytes;
    let event = &mut built.contract.events[0];
    for v in event
        .writes
        .iter_mut()
        .chain(built.contract.outputs.iter_mut().map(|o| &mut o.view))
    {
        v.bounds[2].constant *= grow;
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset.linear.terms[0].0 *= grow;
        }
    }
    let body = &mut built.contract.body[0];
    body.len.linear.constant = of.len as i64;
    body.args = (0..count as u64).map(OperandWire::Input).collect();
    let mut parts = vec![BufferIxWire(0), BufferIxWire(1)];
    let mut wholes = vec![BufferIxWire(2)];
    let next = |built: &mut Vec<BufferRoleWire>, like: usize, rank: usize| {
        let buffer = BufferIxWire(built.len() as u64);
        built.push(BufferRoleWire {
            buffer,
            rank: Some(rank as u64),
            ..built[like].clone()
        });
        buffer
    };
    for (at, node) in of.inputs.iter().enumerate().skip(2) {
        let b = next(&mut built.buffers, 1, rank_of(at));
        parts.push(b);
        let read = in_buffer(&event.reads[1], b);
        event.reads.push(read);
        let port = PortWire {
            view: in_buffer(&built.contract.inputs[1].view, b),
            ..built.contract.inputs[1].clone()
        };
        built.contract.inputs.push(port);
        built.binding.inputs.push(TargetWire {
            node: node.clone(),
            ..built.binding.inputs[1].clone()
        });
    }
    for rank in 1..ranks {
        let b = next(&mut built.buffers, 2, rank);
        wholes.push(b);
        let write = in_buffer(&event.writes[0], b);
        event.writes.push(write);
        let output = OutputWire {
            view: in_buffer(&built.contract.outputs[0].view, b),
            ..built.contract.outputs[0].clone()
        };
        built.contract.outputs.push(output);
        let to = built.binding.outputs[0].clone();
        built.binding.outputs.push(to);
    }
    let launch = &mut event.launches[0];
    launch.digest = if sum { SUM_PARTS } else { CONCAT_PARTS }.to_vec();
    launch.args = parts.into_iter().chain(wholes).map(ptr).collect();
    launch.args.push(number(part));
    launch.args.push(number(count as u64));
    Ok(built)
}

/// The kernels of `count` ranks for steps of `classes`: the CPU's of one and of two operators, for
/// a copy or a part, the sampler on the first rank alone, and the joins.
pub(crate) fn kernels(count: u64, classes: &[BatchBucketWire]) -> KernelCatalogWire {
    let part = |axis| PartPatternWire::Split { axis, count };
    let each = [
        PartPatternWire::Copy { count },
        part(AxisWire::Output),
        part(AxisWire::Reduction),
    ];
    let mut all = catalog_for(classes);
    let mut joins = vec![];
    for op in [CONCAT, ops::ADD] {
        let like = if op == ops::ADD { op } else { CONCAT };
        let of = all
            .entries
            .iter()
            .find(|e| computes(e, like))
            .expect("a join");
        for steps in [StepsWire::All, StepsWire::Emitting] {
            let mut e = of.clone();
            e.id = format!("t/join{op}/{steps:?}");
            e.covers.ops[0].op = op.into();
            e.covers.ops[0].steps = steps;
            e.covers.ops[0].words = match op {
                ops::ADD => vec![
                    WordRuleWire::Any,
                    WordRuleWire::Is(count),
                    WordRuleWire::Any,
                ],
                _ => vec![WordRuleWire::Any; 1 + count as usize],
            };
            e.covers.parts = vec![PartPatternWire::Whole];
            e.covers.buckets = classes.to_vec();
            e.build = KernelBuild::Whole(join);
            joins.push(e);
        }
    }
    all.entries
        .retain(|e| (1..=2).contains(&e.covers.ops.len()));
    for e in &mut all.entries {
        e.covers.parts = if e.covers.ops[0].op == ops::SAMPLE {
            vec![PartPatternWire::Whole]
        } else {
            each.to_vec()
        };
        e.build = KernelBuild::Whole(if e.covers.ops.len() == 1 {
            on_rank::<1>
        } else {
            on_rank::<2>
        });
    }
    all.entries.extend(joins);
    all.batch_buckets = vec![BatchBucketListWire {
        devices: count,
        buckets: classes.to_vec(),
    }];
    all
}

/// **`p` with one row of the device table for the one device of its ranks.** The builder writes a
/// row for each rank, numbered on, whatever device the placement names, and the reading host's row
/// behind them: a server then waits for devices that nobody opens. The rows of the ranks after the
/// first go, and the reading host is device 2.
pub(crate) fn one_row_a_device(p: &mut Plans) {
    let d = &mut p.deployment;
    let ranks = d.devices.len() as u64 - 2;
    let new = |at: u64| if at == ranks + 1 { 2 } else { at };
    d.devices.drain(2..=ranks as usize);
    for a in d.plans.iter_mut().flat_map(|p| &mut p.frame.allocs) {
        a.device = new(a.device);
        assert!(a.device <= 2, "memory on a device that no rank names");
    }
    for l in d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches)
    {
        l.device = new(l.device);
        l.peer = l.peer.map(new);
        assert!(l.device <= 2 && l.peer.is_none_or(|p| p <= 2));
    }
}
