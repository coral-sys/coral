//! The language-model builder's walk (`coral_planner_lm::plan::build`) against a catalog of plain
//! test entries: one per op, one that stores two kept values, and one fused add and norm that
//! copies the sum the way the served kernel does (an unstored copy for the norm, a stored one for
//! later readers).
use coral_plan_schema::declared::OpModeWire;
use crate::small::{tiny, with_key_heads};
use coral_model_llama31::Model;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::*;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;
use coral_test_plans::listed::lists_of;
use coral_test_plans::read::checked;

fn lin(c: i64) -> LinearWire {
    LinearWire {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineWire {
    AffineWire {
        linear: lin(c),
        words: vec![],
    }
}

fn view(b: u64, len: u64) -> ViewWire {
    let offset = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(2, VarWire::Dim(0))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    ViewWire {
        rank: 1,
        bounds: vec![lin(len as i64)],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(b),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    }
}

fn target(n: &NodeIdWire) -> TargetWire {
    TargetWire {
        node: NodeIdWire {
            base: n.base,
            sub: n.sub,
        },
        group: aff(-2),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

/// A contract for the first `k` ops of `need`: a port per source no covered op makes, an output per
/// covered op, and a shared table `lens` the event reads, with one entry fact on it. With
/// `fuse_copy`, op 0 is a sum computed twice: an unstored copy (sub 1) that op 1 reads and a stored
/// copy (sub 2).
pub(crate) fn contract(need: &NeedWire<'_>, k: usize, fuse_copy: bool) -> BuiltWire {
    let ops = &need.ops[..k];
    let mut inputs: Vec<NodeIdWire> = vec![];
    let mut body = vec![];
    let mut body_nodes: Vec<NodeIdWire> = vec![];
    let mut outputs: Vec<(OperandWire, NodeIdWire)> = vec![];
    let port = |inputs: &mut Vec<NodeIdWire>, s: &NodeIdWire| match inputs
        .iter()
        .position(|x| x.base == s.base)
    {
        Some(p) => p as u64,
        None => {
            inputs.push(NodeIdWire {
                base: s.base,
                sub: s.sub,
            });
            inputs.len() as u64 - 1
        }
    };
    for (i, o) in ops.iter().enumerate() {
        if o.mode != OpModeWire::Compute {
            let p = port(&mut inputs, &o.node);
            let sub = if matches!(need.part, PartNeedWire::Copy { .. }) {
                1
            } else {
                o.node.sub
            };
            outputs.push((
                OperandWire::Input(p),
                NodeIdWire {
                    base: o.node.base,
                    sub,
                },
            ));
            continue;
        }
        // A copy on a rank names its value by a local sub: 1 (the fused sum: 1 for the norm, 2
        // stored).
        let copy = matches!(need.part, PartNeedWire::Copy { .. });
        let own = if copy { 1 } else { o.node.sub };
        let subs: &[u64] = if fuse_copy && i == 0 { &[1, 2] } else { &[own] };
        for sub in subs {
            let args = o
                .inputs
                .iter()
                .map(|s| {
                    match body_nodes
                        .iter()
                        .position(|b| b.base == s.base && (b.sub == 1 || !fuse_copy))
                    {
                        Some(j) => OperandWire::Body(j as u64),
                        None => OperandWire::Input(port(&mut inputs, s)),
                    }
                })
                .collect();
            body.push(BodyNodeWire {
                op: o.op,
                args,
                len: aff(o.len as i64),
            });
            body_nodes.push(NodeIdWire {
                base: o.node.base,
                sub: *sub,
            });
            if !(fuse_copy && i == 0 && *sub == 1) {
                outputs.push((
                    OperandWire::Body(body.len() as u64 - 1),
                    NodeIdWire {
                        base: o.node.base,
                        sub: *sub,
                    },
                ));
            }
        }
    }
    let np = inputs.len() as u64;
    let table = np + outputs.len() as u64;
    // An attention also reads a block table, which it calls persistent; its fact names no live
    // count, so it is carried.
    let blocks = ops
        .iter()
        .any(|o| need.policy.ops[o.op as usize].id == coral_model_llama31::ops::ATTENTION);
    let block_fact = AssertWire::AllHold {
        rank: 1,
        bounds: vec![lin(8)],
        guards: vec![],
        conclusion: AffineWire {
            linear: lin(0),
            words: vec![(
                1,
                WordWire {
                    buffer: BufferIxWire(table + 1),
                    index: lin(0),
                    kind: WordKindWire::I32,
                },
            )],
        },
    };
    // The lens table's fact is over the live rows.
    let rows = LinearWire {
        constant: 0,
        terms: vec![(1, VarWire::Param(ParamIxWire(1)))],
        stride_terms: vec![],
    };
    let fact = AssertWire::AllHold {
        rank: 1,
        bounds: vec![rows],
        guards: vec![],
        conclusion: AffineWire {
            linear: lin(0),
            words: vec![(
                1,
                WordWire {
                    buffer: BufferIxWire(table),
                    index: lin(0),
                    kind: WordKindWire::I32,
                },
            )],
        },
    };
    let launch = LaunchWire {
        kernel: 99,
        rank: need.rank,
        device: need.device,
        digest: vec![k as u8, fuse_copy as u8],
        grid: vec![aff(1)],
        block: vec![aff(64)],
        peer: None,
        args: (0..=table + u64::from(blocks))
            .map(|b| ArgWire::Ptr {
                buffer: BufferIxWire(b),
                offset: aff(0),
            })
            .collect(),
        comm: None,
    };
    let mut buffers: Vec<BufferRoleWire> = (0..np)
        .map(|p| BufferRoleWire {
            buffer: BufferIxWire(p),
            role: format!("in{p}"),
            bytes: Some(64),
            scratch: false,
            rank: None,
            persistent: false,
        })
        .collect();
    buffers.extend((0..outputs.len() as u64).map(|o| BufferRoleWire {
        buffer: BufferIxWire(np + o),
        role: format!("out{o}"),
        bytes: Some(64),
        scratch: false,
        rank: None,
        persistent: false,
    }));
    buffers.push(BufferRoleWire {
        buffer: BufferIxWire(table),
        role: "lens".into(),
        bytes: Some(16),
        scratch: false,
        rank: None,
        persistent: false,
    });
    if blocks {
        buffers.push(BufferRoleWire {
            buffer: BufferIxWire(table + 1),
            role: "blocks".into(),
            bytes: Some(32),
            scratch: false,
            rank: None,
            persistent: true,
        });
    }
    let mut int_pre = vec![fact];
    let mut reads = vec![view(table, 4)];
    if blocks {
        int_pre.push(block_fact);
        reads.push(view(table + 1, 8));
    }
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads,
            writes: vec![],
            int_pre,
            int_post: vec![],
        }],
        items: aff(1),
        inputs: (0..np)
            .map(|p| PortWire {
                view: view(p, 8),
                members: aff(1),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body,
        outputs: outputs
            .iter()
            .enumerate()
            .map(|(o, (src, _))| OutputWire {
                view: view(np + o as u64, 8),
                source: src.clone(),
                live: vec![],
                pin: None,
            })
            .collect(),
    };
    let binding = BindingWire {
        body_nodes,
        item_group: aff(-2),
        item_index: aff(0),
        inputs: inputs.iter().map(target).collect(),
        outputs: outputs.iter().map(|(_, n)| target(n)).collect(),
    };
    BuiltWire {
        origin: None,
        contract,
        run_first: None,
        buffers,
        binding,
    }
}

fn one(n: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    Ok(contract(n, 1, false))
}

fn two(n: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    Ok(contract(n, 2, false))
}

fn add_norm(n: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    Ok(contract(n, 2, true))
}

pub(crate) const KIND: &str = "test:cpu";

fn entry(
    id: &str,
    ops: &[(&str, usize, OpModeWire)],
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> KernelEntryWire {
    entry_at(id, ops, StepsWire::All, build)
}

fn entry_at(
    id: &str,
    ops: &[(&str, usize, OpModeWire)],
    steps: StepsWire,
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> KernelEntryWire {
    part_entry(id, ops, steps, PartPatternWire::Whole, build)
}

fn part_entry(
    id: &str,
    ops: &[(&str, usize, OpModeWire)],
    steps: StepsWire,
    part: PartPatternWire,
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> KernelEntryWire {
    let buckets = vec![
        BatchBucketWire {
            requests: 4,
            tokens: 4,
        },
        BatchBucketWire {
            requests: 8,
            tokens: 32,
        },
    ];
    KernelEntryWire {
        id: id.into(),
        covers: CoversWire {
            target: KIND.into(),
            ops: ops
                .iter()
                .map(|(op, words, mode)| OpPatternWire {
                    mode: *mode,
                    steps,
                    op: op.to_string(),
                    words: vec![WordRuleWire::Any; *words],
                    len: WordRuleWire::Any,
                })
                .collect(),
            buckets,
            items: vec![ItemFormWire::Row],
            parts: vec![part],
            followed_by: None,
        },
        build: KernelBuild::Whole(build),
    }
}

fn catalog(with_store: bool) -> KernelCatalogWire {
    use coral_model_llama31::ops::*;
    let c = OpModeWire::Compute;
    let mut e: Vec<KernelEntryWire> = [
        (LOOKUP, 3),
        (RMS_NORM, 5),
        (MATMUL, 4),
        (ROTATE, 4),
        (ATTENTION, 8),
        (ADD, 3),
        (GATED_SILU, 2),
        (REPEAT_SLICE, 4),
    ]
    .iter()
    .map(|(op, w)| entry(&format!("t/{op}"), &[(op, *w, c)], one))
    .collect();
    e.push(entry(
        "t/add-norm",
        &[(ADD, 3, c), (RMS_NORM, 5, c)],
        add_norm,
    ));
    // The head and the sampler run at emitting rows only, on the final norm gathered to the picks.
    e.push(entry("t/gather", &[(RMS_NORM, 5, OpModeWire::Gather)], one));
    e.push(entry_at(
        "t/head",
        &[(MATMUL, 4, c)],
        StepsWire::Emitting,
        one,
    ));
    e.push(entry_at(
        "t/sample",
        &[(SAMPLE, 1, c)],
        StepsWire::Emitting,
        one,
    ));
    // Where every row emits, the head and the sampler are asked for every step.
    e.push(entry("t/sample-rows", &[(SAMPLE, 1, c)], one));
    if with_store {
        let s = OpModeWire::Store(1);
        e.push(entry("t/store-kv", &[(ROTATE, 4, s), (MATMUL, 4, s)], two));
    }
    KernelCatalogWire::join(vec![KernelCatalogWire {
        entries: e,
        ..Default::default()
    }])
    .expect("distinct ids")
}

/// A join over two ranks: part 1 in buffer 0 on rank 0, part 2 in buffer 1 on rank 1, and the whole
/// value written over each, one launch a rank.
fn join(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let o = &need.ops[0];
    let n = NodeIdWire {
        base: o.node.base,
        sub: 0,
    };
    let launch = |r: u64| LaunchWire {
        kernel: 98,
        rank: r,
        device: need.ranks[r as usize],
        digest: vec![7],
        grid: vec![aff(1)],
        block: vec![aff(64)],
        peer: None,
        args: (0..2)
            .map(|b| ArgWire::Ptr {
                buffer: BufferIxWire(b),
                offset: aff(0),
            })
            .collect(),
        comm: None,
    };
    let role = |b: u64| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: format!("part{b}"),
        bytes: Some(64),
        scratch: false,
        rank: Some(b),
        persistent: false,
    };
    let port = |b: u64| PortWire {
        view: view(b, 8),
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let out = |b: u64| OutputWire {
        view: view(b, 8),
        source: OperandWire::Body(0),
        live: vec![],
        pin: None,
    };
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch(0), launch(1)],
            preds: vec![],
            reads: vec![view(0, 8), view(1, 8)],
            writes: vec![view(0, 8), view(1, 8)],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1),
        inputs: vec![port(0), port(1)],
        body: vec![BodyNodeWire {
            op: o.op,
            args: vec![OperandWire::Input(0), OperandWire::Input(1)],
            len: aff(o.len as i64),
        }],
        outputs: vec![out(0), out(1)],
    };
    let binding = BindingWire {
        body_nodes: vec![NodeIdWire {
            base: n.base,
            sub: 0,
        }],
        item_group: aff(-2),
        item_index: aff(0),
        inputs: o.inputs.iter().map(target).collect(),
        outputs: vec![target(&n), target(&n)],
    };
    Ok(BuiltWire {
        origin: None,
        contract,
        run_first: None,
        buffers: vec![role(0), role(1)],
        binding,
    })
}

/// The two-device catalog: copies of every whole op, halves of the split ones, the joins and the
/// sampler.
fn tp2_catalog() -> KernelCatalogWire {
    use coral_model_llama31::ops::*;
    use coral_planner_lm::plan::halves::CONCAT;
    let (c, s) = (OpModeWire::Compute, OpModeWire::Store(1));
    let copy = PartPatternWire::Copy { count: 2 };
    let out = PartPatternWire::Split {
        axis: AxisWire::Output,
        count: 2,
    };
    let red = PartPatternWire::Split {
        axis: AxisWire::Reduction,
        count: 2,
    };
    let mut e = vec![];
    for (op, w) in [(LOOKUP, 3), (RMS_NORM, 5), (ADD, 3), (REPEAT_SLICE, 4)] {
        e.push(part_entry(
            &format!("t/{op}.copy"),
            &[(op, w, c)],
            StepsWire::All,
            copy,
            one,
        ));
    }
    e.push(part_entry(
        "t/add-norm.copy",
        &[(ADD, 3, c), (RMS_NORM, 5, c)],
        StepsWire::All,
        copy,
        add_norm,
    ));
    e.push(part_entry(
        "t/gather.copy",
        &[(RMS_NORM, 5, OpModeWire::Gather)],
        StepsWire::All,
        copy,
        one,
    ));
    for (op, w) in [(MATMUL, 4), (ROTATE, 4), (ATTENTION, 8), (GATED_SILU, 2)] {
        e.push(part_entry(
            &format!("t/{op}.half"),
            &[(op, w, c)],
            StepsWire::All,
            out,
            one,
        ));
    }
    e.push(part_entry(
        "t/head.half",
        &[(MATMUL, 4, c)],
        StepsWire::Emitting,
        out,
        one,
    ));
    e.push(part_entry(
        "t/store-kv.half",
        &[(ROTATE, 4, s), (MATMUL, 4, s)],
        StepsWire::All,
        out,
        two,
    ));
    e.push(part_entry(
        "t/matmul.rows",
        &[(MATMUL, 4, c)],
        StepsWire::All,
        red,
        one,
    ));
    e.push(part_entry(
        "t/all-reduce",
        &[(ADD, 3, c)],
        StepsWire::All,
        PartPatternWire::Whole,
        join,
    ));
    e.push(part_entry(
        "t/all-gather",
        &[(CONCAT, 3, c)],
        StepsWire::All,
        PartPatternWire::Whole,
        join,
    ));
    e.push(part_entry(
        "t/all-gather.picks",
        &[(CONCAT, 3, c)],
        StepsWire::Emitting,
        PartPatternWire::Whole,
        join,
    ));
    e.push(entry_at(
        "t/sample",
        &[(SAMPLE, 1, c)],
        StepsWire::Emitting,
        one,
    ));
    e.push(entry("t/sample-rows", &[(SAMPLE, 1, c)], one));
    KernelCatalogWire::join(vec![KernelCatalogWire {
        entries: e,
        ..Default::default()
    }])
    .expect("distinct ids")
}

#[test]
fn the_tiny_model_builds_on_two_devices() {
    let m = with_key_heads(2);
    let mut g = m.graph.clone();
    let split = coral_planner_lm::plan::halves::split(&mut g, &coral_model_llama31::tp2::HALVES, 2)
        .expect("split");
    let steps = split.steps(&g).expect("steps");
    let mut g1 = m.graph_data().expect("graph");
    g1.kinds = g.kinds();
    let cert = split.cert(g1.nodes.len());
    let policy = PolicyWire {
        ops: g.registered_specs(),
        codecs: coral_model_llama31::codec_specs(&m.config),
        decode: vec![],
        laws: vec![],
        parts: split.laws,
    };
    g1.parts = split.parts;
    let layer_of = coral_model_llama31::plans::layer_of(&m);
    let mut t = target_of(&m);
    t.ranks = vec![1, 2];
    t.pool = coral_test_plans::llama::pool(&m, 4, 2);
    let p = build(
        PlanLayout {
            own_rows: coral_planner_lm::plan::OwnRows::default(),
            whole_arrays: false,
            order: vec![],
            graph: &g,
            reference_graph: g1,
            policy,
            leaves: vec![],
            steps,
            cert,
            layer_of: &layer_of,
            weight_file_formats: std::collections::BTreeMap::new(),
            laid: vec![],
        },
        &tp2_catalog(),
        &t,
    )
    .expect("plans");
    let d = &p.deployment;
    // Two classes, the load plan, the block table's update plan; the submitting host, two devices,
    // the reading host.
    assert_eq!((d.plans.len(), d.devices.len()), (4, 4));
    for (plan, out) in d.plans.iter().zip(&p.plans).take(2) {
        // Four streams: one for each rank, the filling host's and the reading host's.
        assert_eq!(plan.streams, 4);
        // Two layers of o and down joins and the head's gather, each one unit on stream 0, and the
        // sampler.
        let joins = out
            .kernels
            .iter()
            .filter(|k| k.starts_with("t/all-") || k.starts_with("t/sample"))
            .count();
        assert_eq!(joins, 2 * 2 + 2);
        // Every unit of a rank launches on that rank's device; a join launches on both; a host unit
        // on the host.
        for u in &plan.units {
            let c = &d.contracts[u.contract.0 as usize];
            let devices: Vec<u64> = c
                .events
                .iter()
                .flat_map(|e| &e.launches)
                .map(|l| l.device)
                .collect();
            let ok = devices.contains(&(u.stream.0 + 1))
                || (devices == [0] && u.stream.0 == 2)
                || devices == [3];
            assert!(ok, "unit on stream {} launches on {devices:?}", u.stream.0);
        }
        // Every fill runs on the filling host's stream, and each rank's upload names its fill.
        let on_host =
            |u: &&UnitWire| d.contracts[u.contract.0 as usize].events[0].launches[0].device == 0;
        let fills: Vec<u64> = plan
            .units
            .iter()
            .filter(on_host)
            .map(|u| u.stream.0)
            .collect();
        assert!(
            !fills.is_empty() && fills.iter().all(|s| *s == 2),
            "host units on streams {fills:?}"
        );
        for (i, u) in plan.units.iter().enumerate() {
            let l = &d.contracts[u.contract.0 as usize].events[0].launches[0];
            if l.peer == Some(0)
                && l.device != 0
                && d.contracts[u.contract.0 as usize].body.is_empty()
                && i < 4
            {
                assert!(
                    u.waits.iter().any(|w| on_host(&&plan.units[w.0 as usize])),
                    "upload {i} names its fill"
                );
            }
        }
        // A join waits for rank 1's last unit; rank 1's next unit waits for the join.
        let first_join = plan
            .units
            .iter()
            .position(|u| d.contracts[u.contract.0 as usize].events[0].launches.len() == 2)
            .expect("a join");
        assert!(!plan.units[first_join].waits.is_empty());
        let next_one = plan.units[first_join..]
            .iter()
            .position(|u| u.stream.0 == 1)
            .expect("rank 1 goes on");
        assert_eq!(
            plan.units[first_join + next_one].waits,
            vec![UnitIxWire(first_join as u64)]
        );
        // Each rank keeps its own copy of the pool.
        assert!(out
            .homes
            .iter()
            .any(|(r, h, _)| *r == 1 && *h == Home::Pool(1)));
    }
    // The plan verifier's two conflict rules: every view in its buffer, no unit naming bytes twice,
    // and no two unordered units touching one tile, one writing it: a rank's upload stages only its
    // own words.
    assert_eq!(
        coral_plan_verifier::accesses_in_frame::check_accesses_in_frame(&checked(d), &mut 0)
            .map_err(|e| format!("{e:?}")),
        Ok(())
    );
    assert_eq!(
        coral_plan_verifier::conflicts_ordered::check_conflicts(
            &checked(d),
            &lists_of(&checked(d)),
            &coral_plan_ir::each_part::Sequential,
            &mut 0
        )
        .map_err(|e| format!("{e:?}")),
        Ok(())
    );
    // The copied nodes are Replicate rewrites of two copies, or four where each of two ranks has
    // two of the fused sum. Each use names one of them.
    let replicated = d
        .cert
        .iter()
        .filter(|r| matches!(r, RewriteWire::Replicate { .. }))
        .count();
    assert!(replicated > 0);
    for r in &d.cert {
        if let RewriteWire::Replicate { copies, uses } = r {
            assert!(*copies == 2 || *copies == 4);
            assert!(uses.iter().all(|u| u.copy < *copies));
            assert!(uses.iter().any(|u| u.consumer.sub == 0));
        }
    }
}

fn target_of(m: &Model) -> Target {
    Target {
        device_kind: KIND.into(),
        backend: "cpu".into(),
        ranks: vec![1],
        classes: vec![
            BatchBucketWire {
                requests: 4,
                tokens: 4,
            },
            BatchBucketWire {
                requests: 8,
                tokens: 32,
            },
        ],
        pool: coral_test_plans::llama::pool(m, 4, 1),
        pages: vec![(65, 65)],
        slots: 4,
        width: std::num::NonZeroU64::MIN,
        silent_steps: false,
        copy_digest: vec![9; 32],
        host_copy_digest: vec![8; 32],
        host_read_digest: vec![7; 32],
        host_slice_digest: vec![6; 32],
    }
}

fn plans(m: &Model, with_store: bool) -> Result<Plans, BuildError> {
    plans_for(m, with_store, &target_of(m))
}

fn plans_for(m: &Model, with_store: bool, t: &Target) -> Result<Plans, BuildError> {
    let g1 = m.graph_data().expect("graph");
    let policy = PolicyWire {
        ops: m.graph.registered_specs(),
        codecs: coral_model_llama31::codec_specs(&m.config),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let layer_of = coral_model_llama31::plans::layer_of(m);
    build(
        PlanLayout::one_device(&m.graph, g1, policy, m.leaf_codecs(), &layer_of)?,
        &catalog(with_store),
        t,
    )
}

/// A class of one step a request has a pick table exactly when its records may hold steps without
/// an output. The class with more steps than requests has one either way, and its plan is the same.
#[test]
fn a_class_whose_steps_may_give_no_output_has_a_pick_table() {
    let m = tiny();
    let of = |silent_steps| {
        plans_for(
            &m,
            true,
            &Target {
                silent_steps,
                ..target_of(&m)
            },
        )
        .expect("plans")
    };
    let (all_give, some_give) = (of(false), of(true));
    assert_eq!(
        [&all_give, &some_give].map(|p| [p.plans[0].has_pick_table, p.plans[1].has_pick_table]),
        [[false, true], [true, true]]
    );
    let gathers = |p: &Plans, q: usize| {
        let home = p.plans[q]
            .homes
            .iter()
            .any(|(_, h, _)| *h == Home::Gathered(m.norm_out.0));
        assert_eq!(p.plans[q].kernels.iter().any(|k| k == "t/gather"), home);
        home
    };
    assert_eq!(
        [
            gathers(&all_give, 0),
            gathers(&some_give, 0),
            gathers(&some_give, 1)
        ],
        [false, true, true]
    );
    let ends = |p: &Plans, q: usize| p.plans[q].kernels[p.plans[q].kernels.len() - 3..].to_vec();
    assert_eq!(ends(&some_give, 0), ["t/gather", "t/head", "t/sample"]);
    assert_eq!(some_give.plans[1].kernels, all_give.plans[1].kernels);
}

/// The pick table has room for `width` outputs of each request, and for no more than the class has
/// steps. The rest of the plan is the same.
#[test]
fn the_pick_table_has_room_for_each_output_of_a_request() {
    let m = tiny();
    let of = |width| {
        let width = std::num::NonZeroU64::new(width).expect("a rule adds a step at least");
        plans_for(
            &m,
            true,
            &Target {
                width,
                ..target_of(&m)
            },
        )
        .expect("plans")
    };
    // Four requests at most: a class of 4 steps, and one of 32.
    for (width, room) in [(1, [4, 4]), (3, [4, 12]), (9, [4, 32])] {
        let p = of(width);
        assert_eq!(
            [0, 1].map(|q| p.deployment.plans[q].frame.params[3]),
            room.map(|n| (0, n)),
            "width {width}"
        );
        assert_eq!(
            [0, 1].map(|q| p.plans[q].kernels.clone()),
            [0, 1].map(|q| of(1).plans[q].kernels.clone())
        );
    }
}

#[test]
fn the_tiny_model_walks_into_one_unit_per_pick() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let d = &p.deployment;
    // Two classes, the load plan, the block table's update plan: its kernels load it by one
    // coordinate, so it is one row.
    assert_eq!(d.plans.len(), 4);
    assert_eq!(p.plans[2].role, PlanRole::Load);
    assert_eq!(
        p.plans[3].role,
        PlanRole::Update {
            table: "blocks".into(),
            rows: 1
        }
    );
    // The update plan writes a run of the table on the device, from the run's first word, and
    // carries its fact on.
    let upd = &d.plans[3];
    let up = &d.contracts[upd.units[1].contract.0 as usize];
    assert_eq!(up.events[0].int_pre.len(), 1);
    assert_eq!(
        visit::assert_key(&up.events[0].int_pre[0]),
        visit::assert_key(&up.events[0].int_post[0])
    );
    // Its entry passes the weights on, then the table's fact, which the upload takes and restates.
    let w = m.weights.len() as u64;
    assert!(matches!(upd.units[1].int_srcs[0].srcs[..], [SrcWire::Entry(i)] if i == w));
    assert!(matches!(
        upd.exit_srcs.last(),
        Some(SrcWire::Post {
            unit: 1,
            event: 0,
            index: 0
        })
    ));
    assert_eq!(upd.exit.len(), m.weights.len() + 1);
    // The write is the slot's run moved to the run's first word (parameter 1): the table's 8 words,
    // at 4 bytes times that parameter and on from there, with no guard. The run is the whole table,
    // so it starts at word 0 alone.
    let write = &up.events[0].writes[0];
    let names = |l: &LinearWire, k: i64, p: u64| {
        l.terms
            .iter()
            .any(|(c, v)| *c == k && matches!(v, VarWire::Param(x) if x.0 == p))
    };
    assert!(
        write.guards.is_empty()
            && write.bounds[0].constant == 8
            && write.bounds[0].terms.is_empty()
    );
    // The last parameter is the target's slots.
    assert_eq!(upd.frame.params[1..], [(0, 0), (0, 0), (0, 0), (4, 4)]);
    assert!(names(&write.cells[0].offset.linear, 4, 1));
    // lookup, the table row, cos, sin; layer 0: norm, q, k, v, two rotations, the store, attention,
    // o, add+norm, gate, up, silu, down, add+norm (layer 1's input norm); layer 1 the same without
    // its first norm; then the head and the sampler. Class 0 has one step a request, so every row
    // emits and nothing is gathered; class 1 gathers the picks.
    assert_eq!(p.plans[0].kernels.len(), 4 + 15 + 14 + 2);
    let n0 = p.plans[0].kernels.len();
    assert_eq!(
        p.plans[0].kernels[n0 - 2..],
        ["t/coral/matmul".to_string(), "t/sample-rows".into()]
    );
    assert_eq!(p.plans[1].kernels.len(), 4 + 15 + 14 + 3);
    let n = p.plans[1].kernels.len();
    assert_eq!(
        p.plans[1].kernels[n - 3..],
        ["t/gather".to_string(), "t/head".into(), "t/sample".into()]
    );
    // The head reads the final norm from the gathered buffer the gather wrote.
    let plan = &d.plans[1];
    // Class 1 has two blocks (one per item count: rows, then picks), each a host unit and an
    // upload, so the walk's unit k is the plan's k + 4.
    let c = |u: usize| &d.contracts[plan.units[u + 4].contract.0 as usize];
    assert_eq!(
        c(n - 2).inputs[0].view.cells[0].buffer,
        c(n - 3).outputs[0].view.cells[0].buffer
    );
    assert!(p.plans[1]
        .homes
        .iter()
        .any(|(_, h, _)| *h == Home::Gathered(m.norm_out.0)));
    assert!(!p.plans[0]
        .homes
        .iter()
        .any(|(_, h, _)| matches!(h, Home::Gathered(_))));
    assert_eq!(
        p.plans[0]
            .kernels
            .iter()
            .filter(|k| *k == "t/add-norm")
            .count(),
        4
    );
    assert_eq!(
        p.plans[0]
            .kernels
            .iter()
            .filter(|k| *k == "t/store-kv")
            .count(),
        2
    );
    // Three blocks (one in class 0, two in class 1), each a host unit and an upload, and a readback
    // a class; then the load plan and the block table's update plan: a host unit and an upload for
    // each weight and for the table.
    let load = d.plans[2].units.len() + d.plans[3].units.len() - 2;
    assert_eq!(load, 2 * m.weights.len() + 2);
    // (And a readback and the reading host's unit a class.)
    assert_eq!(
        d.contracts.len(),
        p.plans[0].kernels.len() + p.plans[1].kernels.len() + 2 * 3 + 2 * 2 + load + 2
    );
    // The picks' upload copies position and settings over the 'picks' parameter.
    let picks_up = &d.contracts[d.plans[1].units[3].contract.0 as usize];
    assert_eq!(
        (picks_up.inputs.len(), picks_up.items.linear.terms.len()),
        (2, 1)
    );
    // The frame's homes name the pool of each layer, the shared table and every weight.
    let homes = &p.plans[0].homes;
    assert!(homes.iter().any(|(_, h, _)| *h == Home::Pool(1)));
    assert!(homes
        .iter()
        .any(|(_, h, _)| *h == Home::Shared("lens".into())));
    assert!(m
        .weights
        .iter()
        .all(|w| homes.iter().any(|(_, h, _)| *h == Home::Value(w.0, 0))));
    // Every weight has one fact at entry and exit, at the load key (-1, 0), and the units' own fact
    // follows them.
    let plan0 = &d.plans[0];
    let weights = m.weights.len();
    // Exit: the weights, the block table's fact, the new K and V rows of both layers (each store's
    // outputs), then the read-back token.
    assert_eq!(plan0.exit.len(), weights + 1 + 2 * 2 + 1);
    assert_eq!(plan0.exit_srcs.len(), plan0.exit.len());
    match plan0.exit.last() {
        Some(AssertWire::Stores { target, .. }) => assert_eq!(target.node.base, m.sample),
        _ => panic!("the last exit fact is the read-back token"),
    }
    // Entry: the weights, then the three client leaves (token, position, settings) over their inbox
    // blocks. (After the weights and the block table's fact.)
    assert_eq!(plan0.entry.len(), weights + 1 + 3);
    assert!(p.plans[0]
        .homes
        .iter()
        .any(|(_, h, _)| *h == Home::Block(false, frame::Side::Inbox)));
    // Where only some rows emit, the sampler reads position and settings at the picks, so this plan
    // starts with one fact more.
    assert_eq!(d.plans[1].entry.len(), weights + 1 + 4);
    // Unit 1 uploads the table and states its fact; every other unit takes the fact from there.
    let up = &d.contracts[plan0.units[1].contract.0 as usize];
    // Unit 0 is the host unit: the host's copy (no peer) from the inbox block into the staging slot
    // the upload reads.
    let fill = &d.contracts[plan0.units[0].contract.0 as usize];
    let launch = &fill.events[0].launches[0];
    assert_eq!(
        (launch.device, launch.peer, launch.digest.clone()),
        (0, None, vec![8; 32])
    );
    assert_eq!(
        fill.outputs[0].view.cells[0].buffer,
        up.inputs[0].view.cells[0].buffer
    );
    // The table's fact, then the two halves of the block's word equality (device = slot); the fill
    // states slot = inbox.
    assert_eq!(
        (
            up.events[0].int_post.len(),
            up.events[0].launches[0].digest.clone()
        ),
        (3, vec![9; 32])
    );
    assert_eq!(fill.events[0].int_post.len(), 2);
    assert!(up.body.is_empty() && up.events[0].launches[0].peer == Some(0));
    assert_eq!((up.inputs.len(), up.outputs.len()), (3, 3));
    assert!(up.events[0]
        .writes
        .iter()
        .all(|v| v.write_units.len() == v.cells.len()));
    let inbox_device = |b: BufferIxWire| {
        plan0.frame.allocs[plan0.frame.buffers[b.0 as usize].alloc as usize].device
    };
    assert_eq!(
        (
            inbox_device(up.inputs[0].view.cells[0].buffer),
            inbox_device(up.outputs[0].view.cells[0].buffer)
        ),
        (0, 1)
    );
    // The upload is one copy of one block: it writes one device buffer (the table, then the three
    // leaves, each at its offset) and reads one host buffer laid out alike.
    let span = |v: &ViewWire| {
        let b = &plan0.frame.buffers[v.cells[0].buffer.0 as usize];
        (b.alloc, b.first, b.count)
    };
    let (w, r) = (span(&up.events[0].writes[0]), span(&up.events[0].reads[0]));
    // One tile a member: the lens table, then token, position and settings.
    assert_eq!(
        (up.events[0].writes.len(), w.1, w.2, r.1, r.2),
        (1, 0, 4, 0, 4)
    );
    assert_eq!(
        (
            plan0.frame.allocs[w.0 as usize].device,
            plan0.frame.allocs[r.0 as usize].device
        ),
        (1, 0)
    );
    // Each leaf's output is on the device block at its offset (the table comes first), where the
    // kernels read it.
    assert!(up
        .outputs
        .iter()
        .all(|o| o.view.cells[0].buffer == up.events[0].writes[0].cells[0].buffer));
    assert!(up.outputs[0].view.cells[0].offset.linear.constant >= 256);
    // The last two units give the sampled tokens to the host: a readback and the reading host's
    // unit. The readback copies onto the reading host's row (device-table row 2: the submitting
    // host, the device, the reader), and the reading host's unit, on its own stream after it, reads
    // exactly the exit fact's view there.
    let n = plan0.units.len();
    let (last, reader) = (&plan0.units[n - 2], &plan0.units[n - 1]);
    let back = &d.contracts[last.contract.0 as usize];
    let sampler = &d.contracts[plan0.units[n - 3].contract.0 as usize];
    assert_eq!(
        back.events[0].reads[0].cells[0].buffer,
        sampler.outputs[0].view.cells[0].buffer
    );
    assert_eq!(inbox_device(back.events[0].writes[0].cells[0].buffer), 2);
    assert_eq!(
        (
            back.events[0].launches[0].peer,
            last.binding.inputs[0].node.base
        ),
        (Some(2), m.sample)
    );
    let read = &d.contracts[reader.contract.0 as usize];
    let l = &read.events[0].launches[0];
    assert_eq!(
        (l.device, l.peer, reader.stream.0, reader.waits.clone()),
        (2, None, 2, vec![UnitIxWire(n as u64 - 2)])
    );
    assert!(read.events[0].writes.is_empty() && read.outputs.is_empty() && read.inputs.is_empty());
    assert_eq!(
        read.events[0].reads[0].cells[0].buffer,
        back.events[0].writes[0].cells[0].buffer
    );
    assert_eq!((d.devices.len(), plan0.streams), (3, 3));
    assert!(p.plans[0]
        .homes
        .iter()
        .any(|(_, h, _)| *h == Home::Outbox(m.sample.0)));
    match &plan0.exit[0] {
        AssertWire::Stores { target, view } => {
            assert_eq!(
                (target.group.linear.constant, target.index.linear.constant),
                (-1, 0)
            );
            assert_eq!(view.bounds[0].constant, 1);
        }
        _ => panic!("a weight's fact is a Stores"),
    }
    for u in plan0.units.iter().skip(2) {
        for e in &u.int_srcs {
            let ok = |s: &SrcWire| match s {
                SrcWire::Post { unit, event, index } => (*unit, *event, *index) == (1, 0, 0),
                SrcWire::Entry(i) => *i == weights as u64,
                SrcWire::Args => false,
            };
            assert!(e.srcs.iter().all(ok));
        }
    }
    // Every distinct digest is one kernel number.
    let kernels: Vec<u64> = d
        .contracts
        .iter()
        .flat_map(|c| c.events[0].launches.iter().map(|l| l.kernel))
        .collect();
    // Three entry digests, the backend's copy, the host's copy and the reading host's code.
    assert_eq!(kernels.iter().max(), Some(&5));
}

/// The tiny plans with entry `id`'s build replaced by `build`.
fn plans_with(
    m: &Model,
    id: &str,
    with: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> Result<Plans, BuildError> {
    let g1 = m.graph_data().expect("graph");
    let policy = PolicyWire {
        ops: m.graph.registered_specs(),
        codecs: coral_model_llama31::codec_specs(&m.config),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let layer_of = coral_model_llama31::plans::layer_of(m);
    let mut c = catalog(true);
    for e in c.entries.iter_mut().filter(|e| e.id == id) {
        e.build = KernelBuild::Whole(with);
    }
    build(
        PlanLayout::one_device(&m.graph, g1, policy, m.leaf_codecs(), &layer_of)?,
        &c,
        &target_of(m),
    )
}

/// The attention whose block-table fact also names the live rows (as a slot fact does).
fn attention_live_table_fact(n: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = contract(n, 1, false);
    let blocks = b
        .buffers
        .iter()
        .find(|r| r.role == "blocks")
        .map(|r| r.buffer)
        .ok_or("a block table")?;
    let rows = LinearWire {
        constant: 0,
        terms: vec![(1, VarWire::Param(ParamIxWire(1)))],
        stride_terms: vec![],
    };
    b.contract.events[0].int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![rows],
        guards: vec![],
        conclusion: AffineWire {
            linear: lin(0),
            words: vec![(
                1,
                WordWire {
                    buffer: blocks,
                    index: lin(0),
                    kind: WordKindWire::I32,
                },
            )],
        },
    });
    Ok(b)
}

/// The store, also naming the block table but not calling it persistent.
fn store_naming_the_table_plain(n: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = contract(n, 2, false);
    let at = b.buffers.len() as u64;
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(at),
        role: "blocks".into(),
        bytes: Some(32),
        scratch: false,
        rank: None,
        persistent: false,
    });
    Ok(b)
}

/// A fact that names a live count over a persistent table does not make the table staged: the table
/// keeps its own buffer, outside every upload block, and the upload states that fact.
#[test]
fn a_live_fact_over_a_persistent_table_leaves_it_persistent() {
    let m = tiny();
    let p = plans_with(
        &m,
        &format!("t/{}", coral_model_llama31::ops::ATTENTION),
        attention_live_table_fact,
    )
    .expect("plans");
    let d = &p.deployment;
    let (plan, out) = (&d.plans[0], &p.plans[0]);
    let (_, _, blocks) = out
        .homes
        .iter()
        .find(|(_, h, _)| *h == Home::Shared("blocks".into()))
        .expect("blocks");
    let staged: Vec<BufferIxWire> = plan
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events[0].writes)
        .filter(|v| v.write_units.len() == v.cells.len() && v.rank == 1)
        .map(|v| v.cells[0].buffer)
        .collect();
    assert!(!staged.contains(blocks));
    let live_over_blocks = |a: &AssertWire| {
        matches!(a, AssertWire::AllHold { bounds, conclusion, .. }
            if !bounds[0].terms.is_empty() && conclusion.words.iter().any(|(_, w)| w.buffer == *blocks))
    };
    assert!(!plan.entry.iter().any(live_over_blocks));
    let stated = plan
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events[0].int_post);
    assert_eq!(stated.filter(|a| live_over_blocks(a)).count(), 1);
}

/// Two kernels that name one table must agree whether it persists; else the build is refused with
/// the table's role.
#[test]
fn kernels_that_disagree_on_a_persistent_table_are_refused() {
    let m = tiny();
    let r = plans_with(&m, "t/store-kv", store_naming_the_table_plain);
    assert!(matches!(r, Err(BuildError::Persistence { role }) if role == "blocks"));
}

#[test]
fn a_table_its_kernels_call_persistent_persists_and_its_fact_is_carried() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let d = &p.deployment;
    for (plan, out) in d.plans.iter().zip(&p.plans).take(2) {
        // The block table has its own buffer, outside every upload block.
        let (_, _, blocks) = out
            .homes
            .iter()
            .find(|(_, h, _)| *h == Home::Shared("blocks".into()))
            .expect("blocks");
        let staged: Vec<BufferIxWire> = plan
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events[0].writes)
            .filter(|v| v.write_units.len() == v.cells.len() && v.rank == 1)
            .map(|v| v.cells[0].buffer)
            .collect();
        assert!(!staged.contains(blocks));
        // Its fact stands once at entry and once at exit, the exit's source being the entry's.
        let key = |a: &AssertWire| visit::assert_key(a);
        let reads_blocks = |a: &&AssertWire| matches!(a, AssertWire::AllHold { conclusion, .. } if conclusion.words.iter().any(|(_, w)| w.buffer == *blocks));
        let at_entry: Vec<usize> = plan
            .entry
            .iter()
            .enumerate()
            .filter(|(_, a)| reads_blocks(a))
            .map(|(i, _)| i)
            .collect();
        let at_exit: Vec<usize> = plan
            .exit
            .iter()
            .enumerate()
            .filter(|(_, a)| reads_blocks(a))
            .map(|(i, _)| i)
            .collect();
        assert_eq!((at_entry.len(), at_exit.len()), (1, 1));
        assert_eq!(key(&plan.entry[at_entry[0]]), key(&plan.exit[at_exit[0]]));
        assert!(
            matches!(plan.exit_srcs[at_exit[0]], SrcWire::Entry(i) if i as usize == at_entry[0])
        );
        // Every attention unit takes it from the entry; no upload states it.
        let from_entry = plan
            .units
            .iter()
            .flat_map(|u| &u.int_srcs)
            .flat_map(|e| &e.srcs);
        assert!(
            from_entry
                .filter(|s| matches!(s, SrcWire::Entry(i) if *i as usize == at_entry[0]))
                .count()
                >= 2
        );
        for u in &plan.units {
            let post = &d.contracts[u.contract.0 as usize].events[0].int_post;
            assert!(!post.iter().any(|a| reads_blocks(&a)));
        }
    }
}

/// A record finds each weight and table where the record before it left it, whatever plans the two
/// run: the end of every plan, the load plan first, states each weight and carried table fact a
/// serving plan's start asks for (buffer numbers aside: each plan numbers its own).
#[test]
fn every_record_hands_the_weights_and_tables_to_the_next() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let d = &p.deployment;
    let carried = |s: &[AssertWire], frame: &coral_plan_schema::data::FrameWire| -> Vec<String> {
        let mut keys: Vec<String> = s
            .iter()
            .filter(|a| match a {
                AssertWire::Stores { target, .. } => target.group.linear.constant == -1,
                AssertWire::AllHold { .. } => true,
                AssertWire::Distinct { .. } | AssertWire::Apart { .. } => false,
            })
            .map(|a| {
                // The fact's text with each buffer named by its allocation's device and size, not
                // its number.
                let mut k = visit::assert_key(a);
                for (i, b) in frame.buffers.iter().enumerate().rev() {
                    let dev = frame.allocs[b.alloc as usize].device;
                    k = k
                        .replace(&format!("c{i}:"), &format!("c[{dev}]:"))
                        .replace(&format!("u{i}:"), &format!("u[{dev}]:"));
                    for kind in ["u8", "u32", "i32", "u64", "i64"] {
                        k = k.replace(&format!("w{i}{kind}["), &format!("w[{dev}]{kind}["));
                    }
                }
                k
            })
            .collect();
        keys.sort();
        keys
    };
    let serving = &d.plans[..2];
    assert_eq!(d.plans[2].entry.len(), m.weights.len());
    for before in &d.plans {
        for after in serving {
            let want = carried(&after.entry, &after.frame);
            let have = carried(&before.exit, &before.frame);
            assert!(
                want.iter().all(|k| have.contains(k)),
                "a serving plan's start asks for a fact the record before does not leave"
            );
        }
    }
}

/// Every copy (a launch with the host as its peer, or on the host) passes source, destination and
/// an 8-byte length, in that order, and the source and destination are what its event reads and
/// writes.
#[test]
fn every_copy_passes_source_destination_and_bytes() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let d = &p.deployment;
    let mut copies = 0;
    for c in &d.contracts {
        let e = &c.events[0];
        let l = &e.launches[0];
        if l.peer.is_none() && l.device != 0 {
            continue;
        }
        copies += 1;
        match &l.args[..] {
            [ArgWire::Ptr { buffer: from, .. }, ArgWire::Ptr { buffer: to, .. }, ArgWire::Scalar { width: 8, .. }] =>
            {
                assert_eq!(
                    (*from, *to),
                    (e.reads[0].cells[0].buffer, e.writes[0].cells[0].buffer)
                );
            }
            _ => panic!("a copy's arguments are source, destination, bytes"),
        }
    }
    // Three blocks (host unit and upload each), two readbacks, and the same two of every weight and
    // of the table in the load plan, and of the table in the update plan.
    assert_eq!(copies, 3 * 2 + 2 + 2 * m.weights.len() + 2 + 2);
}

/// The plans for one device pass both of the plan verifier's conflict rules: every view stays in
/// its buffer and no unit names bytes twice, and no two unordered units touch one tile, one of them
/// writing it. `the_tiny_model_builds_on_two_devices` asks the same of two devices.
#[test]
fn the_plans_pass_both_conflict_rules() {
    let m = tiny();
    let one = plans(&m, true).expect("plans");
    assert_eq!(
        coral_plan_verifier::accesses_in_frame::check_accesses_in_frame(
            &checked(&one.deployment),
            &mut 0
        )
        .map_err(|e| format!("{e:?}")),
        Ok(())
    );
    assert_eq!(
        coral_plan_verifier::conflicts_ordered::check_conflicts(
            &checked(&one.deployment),
            &lists_of(&checked(&one.deployment)),
            &coral_plan_ir::each_part::Sequential,
            &mut 0
        )
        .map_err(|e| format!("{e:?}")),
        Ok(())
    );
}

#[test]
fn a_fused_add_and_norm_becomes_a_two_copy_rewrite() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let d = &p.deployment;
    for l in &m.layers {
        for sum in [l.sum_attn, l.sum_ffn] {
            match &d.cert[sum.0 as usize] {
                RewriteWire::Replicate { copies, uses } => {
                    assert_eq!(*copies, 2);
                    // The norm right after reads the unstored copy 0.
                    let norm = if sum == l.sum_attn {
                        Some(l.norm_ffn)
                    } else {
                        None
                    };
                    if let Some(norm) = norm {
                        assert!(uses
                            .iter()
                            .any(|u| u.consumer.base == norm && u.input == 0 && u.copy == 0));
                    }
                }
                _ => panic!("node {} is not copied", sum.0),
            }
        }
    }
    // The next sum reads the stored copy 1.
    let l0 = &m.layers[0];
    let RewriteWire::Replicate { uses, .. } = &d.cert[l0.sum_attn.0 as usize] else {
        panic!("copied")
    };
    assert!(uses
        .iter()
        .any(|u| u.consumer.base == l0.sum_ffn && u.copy == 1));
    let others = d
        .cert
        .iter()
        .filter(|r| matches!(r, RewriteWire::Identity))
        .count();
    assert_eq!(others, m.graph.nodes.len() - 4);
}

#[test]
fn kept_values_live_in_the_one_pool_the_store_writes_and_attention_reads() {
    let m = tiny();
    let p = plans(&m, true).expect("plans");
    let plan = &p.deployment.plans[0];
    let store = p.plans[0]
        .kernels
        .iter()
        .position(|k| k == "t/store-kv")
        .expect("store");
    let attn = store + 1;
    let out_buf = |u: usize, o: usize| {
        p.deployment.contracts[plan.units[u + 2].contract.0 as usize].outputs[o]
            .view
            .cells[0]
            .buffer
    };
    let in_buf = |u: usize, i: usize| {
        p.deployment.contracts[plan.units[u + 2].contract.0 as usize].inputs[i]
            .view
            .cells[0]
            .buffer
    };
    // The attention unit's ports are q, k, v in that order; the store's outputs are k, v.
    assert_eq!(in_buf(attn, 1), out_buf(store, 0));
    assert_eq!(in_buf(attn, 2), out_buf(store, 1));
    // K and V live in their layer's one pool buffer, the whole of the layer's allocation.
    assert_eq!(out_buf(store, 0), out_buf(store, 1));
    let b = &plan.frame.buffers[out_buf(store, 0).0 as usize];
    assert_eq!((b.alloc, b.first, b.count), (0, 0, 1));
    let second = p.plans[0]
        .kernels
        .iter()
        .rposition(|k| k == "t/store-kv")
        .expect("layer 1 store");
    let b1 = &plan.frame.buffers[out_buf(second, 0).0 as usize];
    assert_eq!((b1.alloc, b1.first, b1.count), (1, 0, 1));
    // Launch arguments point at the frame's buffers too.
    let c = &p.deployment.contracts[plan.units[store + 2].contract.0 as usize];
    let ArgWire::Ptr { buffer, .. } = &c.events[0].launches[0].args[0] else {
        panic!("pointer")
    };
    assert_eq!(*buffer, in_buf(store, 0));
    // The store reads k from where rotation wrote it.
    assert_eq!(in_buf(store, 0), out_buf(store - 1, 0));
}

#[test]
fn a_need_no_entry_covers_is_refused_with_its_node() {
    let m = tiny();
    match plans(&m, false).err() {
        Some(BuildError::Select {
            class: 0,
            error: SelectError::Uncovered(u),
            ..
        }) => {
            assert_eq!(u.node, (m.layers[0].rotated[1].0, 0));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_survey_lists_every_gap_and_goes_on() {
    let m = tiny();
    let policy = PolicyWire {
        ops: m.graph.registered_specs(),
        codecs: coral_model_llama31::codec_specs(&m.config),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let layer_of = coral_model_llama31::plans::layer_of(&m);
    let g1 = m.graph_data().expect("graph");
    let s = survey(
        &PlanLayout::one_device(&m.graph, g1, policy, m.leaf_codecs(), &layer_of)
            .expect("a layout"),
        &catalog(false),
        &target_of(&m),
        0,
    );
    // Without the store entry, each layer's two stores are refused and the walk goes on past them.
    let gaps: Vec<usize> = s
        .iter()
        .filter(|(_, r)| r.is_err())
        .map(|(at, _)| *at)
        .collect();
    assert_eq!(gaps.len(), 4);
    assert!(s.iter().filter(|(_, r)| r.is_ok()).count() > 20);
}
