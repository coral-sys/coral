//! The run-time half of a kernel contract (`coral_plan_schema::contract_form`, `contract_entry`)
//! against the MI210 catalog. Seven contracts are written out here as the code of a contract gives
//! them, with numbers of their own: the first norm, the rotary, the embedding, the store of keys
//! and values, the sampler, and the library's products for gate and up and for down on one GPU. The
//! others are the catalog's, with their numbers taken back. `contract_rows.rs` says for each entry
//! what stands beside its contract.
//!
//! The plans of Llama 3.1 8B are then built from a catalog whose every answer follows from these,
//! on one and on two GPUs. At every need the plans have, the answer must be the catalog's: the
//! contract field by field, each event's reads, writes and facts sorted, what each port and output
//! is in the graph, the buffers' roles, and what the entry covers. And the plans must ask for the
//! same contracts, by digest.
use coral_plan_schema::declared::OpModeWire;
use crate::contract_rows::{library_build, names, part, said};
use crate::plans;
use coral_test_plans::llama::catalog;
use coral_kernel_mi210::contracts::ALL;
use coral_kernel_mi210::catalog::entry_of;
use coral_kernel_mi210::declared::table_digest_of;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_verifier::formats::{check_contract_formats, WIDTHS};
use coral_plan_ir::ids::PlanIx;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::library::Library;
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::binary::{codec_place, constant, Binary, BinaryFormat, BinaryTensorElem};
use coral_plan_schema::contract_entry::{built, covers, id, EntryName, EntryPlace, EntryVariant};
use coral_plan_schema::plan_numbers::{filled, live, own_param, param};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use coral_tcb::digest::sha256;
use coral_test_plans::config;
use coral_test_plans::llama::{plans_of, EIGHT_B};
use coral_test_plans::read::{self, ReadPlans};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex};
use VarWire::{Dim, Param};

/// A contract with its own numbers, and the build of each launch.
type Made = Result<(ContractWire, Vec<&'static str>), &'static str>;

// The places of the formats in `binary::formats`.
const BF16: u64 = 0;
const F32: u64 = 1;
const I32: u64 = 5;
const U32: u64 = 6;
const I64: u64 = 7;

fn sum(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn with(linear: LinearWire, words: &[(i64, WordWire)]) -> AffineWire {
    AffineWire {
        linear,
        words: words.to_vec(),
    }
}

fn number(n: usize) -> AffineWire {
    with(sum(n as i64, &[]), &[])
}

/// Word `constant + terms` of buffer `b`.
fn word(b: u64, kind: WordKindWire, constant: i64, terms: &[(i64, VarWire)]) -> WordWire {
    WordWire {
        buffer: BufferIxWire(b),
        index: sum(constant, terms),
        kind,
    }
}

fn pointer(b: u64, bytes: usize) -> ArgWire {
    ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: number(bytes),
    }
}

fn scalar(n: usize, width: u64) -> ArgWire {
    ArgWire::Scalar {
        value: number(n),
        width,
    }
}

/// A view over `bounds` of one cell of `width` bytes at `at` of buffer `b`.
fn view(
    b: u64,
    bounds: &[LinearWire],
    at: LinearWire,
    width: u64,
    codec: u64,
    written: bool,
) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(b),
        offset: with(at, &[]),
        width,
    };
    ViewWire {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: vec![],
        cells: vec![cell.clone()],
        write_units: if written { vec![cell] } else { vec![] },
        codec,
        lane: sum(0, &[]),
    }
}

/// `n` rows of `wide` bf16 values of buffer `b`, `stride` values apart, from byte `from` on.
fn rows_of(
    b: u64,
    n: &LinearWire,
    wide: usize,
    stride: usize,
    from: usize,
    written: bool,
) -> ViewWire {
    let at = sum(from as i64, &[(2 * stride as i64, Dim(0)), (2, Dim(2))]);
    view(
        b,
        &[n.clone(), sum(1, &[]), sum(wide as i64, &[])],
        at,
        2,
        BF16,
        written,
    )
}

/// The `wide` bf16 values of buffer `b` from byte `from` on, the same for each of `n` rows.
fn whole_of(b: u64, n: &LinearWire, wide: usize, from: usize) -> ViewWire {
    let at = sum(from as i64, &[(2, Dim(2))]);
    view(
        b,
        &[n.clone(), sum(1, &[]), sum(wide as i64, &[])],
        at,
        2,
        BF16,
        false,
    )
}

/// The one word of flags in buffer `b`.
fn flag(b: u64, written: bool) -> ViewWire {
    view(b, &[sum(1, &[])], sum(0, &[]), 4, U32, written)
}

/// `conclusion >= 0` at every point of `bounds` where the guards hold.
fn all(bounds: &[LinearWire], guards: &[AffineWire], conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: guards.to_vec(),
        conclusion,
    }
}

/// `0 <= n <= most`.
fn within(n: ParamIxWire, most: usize) -> [AssertWire; 2] {
    [
        all(&[], &[], with(sum(0, &[(1, Param(n))]), &[])),
        all(&[], &[], with(sum(most as i64, &[(-1, Param(n))]), &[])),
    ]
}

/// The fact that the build `name` takes the step's `rows`. It is over no variable, for both numbers
/// are known where the contract is built.
fn taken(name: &str, rows: usize) -> Result<AssertWire, &'static str> {
    let builds = ALL
        .iter()
        .flat_map(|file| file.iter())
        .flat_map(|(_, rows)| rows.iter());
    let build = builds.flat_map(|row| row.iter()).find(|b| b.entry == name);
    let most = constant(build.ok_or("no such build")?, "ROWS_MOST");
    Ok(all(
        &[],
        &[],
        with(sum(most as i64 - rows as i64, &[]), &[]),
    ))
}

fn launch(grid: [usize; 3], block: [usize; 3], args: Vec<ArgWire>) -> LaunchWire {
    let (grid, block) = (grid.map(number).to_vec(), block.map(number).to_vec());
    LaunchWire {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid,
        block,
        peer: None,
        args,
        comm: None,
    }
}

/// One launch over `n` rows. Each node is its operation, its operands and its width.
fn one_event(
    n: ParamIxWire,
    launch: LaunchWire,
    [reads, writes]: [Vec<ViewWire>; 2],
    int_pre: Vec<AssertWire>,
    ports: Vec<ViewWire>,
    nodes: &[(u64, &[u64], usize)],
    outputs: Vec<(ViewWire, OperandWire, Vec<AffineWire>)>,
) -> ContractWire {
    let port = |view| PortWire {
        view,
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let node = |(op, args, len): &(u64, &[u64], usize)| BodyNodeWire {
        op: *op,
        args: args.iter().map(|&a| OperandWire::Input(a)).collect(),
        len: number(*len),
    };
    ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads,
            writes,
            int_pre,
            int_post: vec![],
        }],
        items: with(sum(0, &[(1, Param(n))]), &[]),
        inputs: ports.into_iter().map(port).collect(),
        body: nodes.iter().map(node).collect(),
        outputs: outputs
            .into_iter()
            .map(|(view, source, live)| OutputWire {
                view,
                source,
                live,
                pin: None,
            })
            .collect(),
    }
}

/// The first norm. Buffers: x 0, w 1, y 2.
fn norm(need: &NeedWire<'_>) -> Made {
    const WIDTH: usize = 4096;
    let (n, rows) = live(need, "ROWS")?;
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(rows as i64, &[]));
    let null = ArgWire::Null;
    let args = vec![
        pointer(0, 0),
        pointer(1, 0),
        pointer(2, 0),
        scalar(rows, 4),
        scalar(WIDTH, 4),
        null.clone(),
        null,
    ];
    let x = |n: &LinearWire| rows_of(0, n, WIDTH, WIDTH, 0, false);
    let w = |n: &LinearWire| whole_of(1, n, WIDTH, 0);
    let y = |n: &LinearWire| rows_of(2, n, WIDTH, WIDTH, 0, true);
    let c = one_event(
        n,
        launch([rows, 1, 1], [512, 1, 1], args),
        [vec![x(&every), w(&every)], vec![y(&every)]],
        [&within(n, rows)[..], &[taken("ind_86034d73", rows)?]].concat(),
        vec![x(&some), w(&some)],
        &[(0, &[0, 1], WIDTH)],
        vec![(y(&some), OperandWire::Body(0), vec![])],
    );
    Ok((c, vec!["ind_86034d73"]))
}

/// The rotary of `q` query and `k` KV values a row. Buffers: qkv 0, cos 1, sin 2, k_out 3, q_out 4.
fn rotary(need: &NeedWire<'_>, [q, k, block, program]: [usize; 4], build: &'static str) -> Made {
    let (n, rows) = live(need, "ROWS")?;
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(rows as i64, &[]));
    let mut args: Vec<ArgWire> = (0..5).map(|b| pointer(b, 0)).collect();
    args.extend([
        scalar(rows, 8),
        scalar(rows * k, 4),
        scalar(rows * q, 4),
        ArgWire::Null,
        ArgWire::Null,
    ]);
    let ports = |n: &LinearWire| {
        let part = |wide, from| rows_of(0, n, wide, q + 2 * k, from, false);
        vec![
            part(q, 0),
            part(k, 2 * q),
            rows_of(1, n, 128, 128, 0, false),
            rows_of(2, n, 128, 128, 0, false),
        ]
    };
    let outputs = |n: &LinearWire| [rows_of(4, n, q, q, 0, true), rows_of(3, n, k, k, 0, true)];
    let [q_out, k_out] = outputs(&some);
    let c = one_event(
        n,
        launch(
            [
                (rows * k).div_ceil(program) + (rows * q).div_ceil(program),
                1,
                1,
            ],
            [block, 1, 1],
            args,
        ),
        [ports(&every), outputs(&every).into_iter().rev().collect()],
        within(n, rows).to_vec(),
        ports(&some),
        &[(0, &[0, 2, 3], q), (1, &[1, 2, 3], k)],
        vec![
            (q_out, OperandWire::Body(0), vec![]),
            (k_out, OperandWire::Body(1), vec![]),
        ],
    );
    Ok((c, vec![build]))
}

/// The embedding. Buffers: tok 0, table 1, out 2, err 3.
fn embed(need: &NeedWire<'_>) -> Made {
    const VOCAB: usize = 128_256;
    const WIDTH: usize = 4096;
    let (n, rows) = live(need, "ROWS")?;
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(rows as i64, &[]));
    let mut args: Vec<ArgWire> = (0..4).map(|b| pointer(b, 0)).collect();
    args.extend([scalar(rows, 8), scalar(WIDTH, 8), scalar(VOCAB, 8)]);
    let one = || sum(1, &[]);
    let tok = |n: &LinearWire| {
        view(
            0,
            &[n.clone(), one(), one()],
            sum(0, &[(4, Dim(0))]),
            4,
            I32,
            false,
        )
    };
    let out = |n: &LinearWire| rows_of(2, n, WIDTH, WIDTH, 0, true);
    let token = |by| (by, word(0, WordKindWire::I32, 0, &[(1, Dim(0))]));
    let mut pre = within(n, rows).to_vec();
    let live_rows = std::slice::from_ref(&some);
    pre.push(all(live_rows, &[], with(sum(0, &[]), &[token(1)])));
    pre.push(all(
        live_rows,
        &[],
        with(sum(VOCAB as i64 - 1, &[]), &[token(-1)]),
    ));
    pre.push(taken("embed_gather_bf16", rows)?);
    let c = one_event(
        n,
        launch([rows, 1, 1], [256, 1, 1], args),
        [
            vec![
                rows_of(1, &sum(VOCAB as i64, &[]), WIDTH, WIDTH, 0, false),
                tok(&every),
                flag(3, false),
            ],
            vec![out(&every), flag(3, true)],
        ],
        pre,
        vec![tok(&some), whole_of(1, &some, VOCAB * WIDTH, 0)],
        &[(0, &[0, 1], WIDTH)],
        vec![(out(&some), OperandWire::Body(0), vec![])],
    );
    Ok((c, vec!["embed_gather_bf16"]))
}

/// The store of `kv` keys and values a row, the values from rows of `fused`. Buffers: k 0, v 1, kv
/// 2, slots 3, table 4, lens 5, starts 6.
fn kv_store(need: &NeedWire<'_>, kv: usize, fused: usize, build: &'static str) -> Made {
    const PAGE: i64 = 16;
    const TABLE_ROW: i64 = 8192;
    use WordKindWire::I32 as Int;
    let ((n, rows), (s, reqs)) = (live(need, "ROWS")?, live(need, "REQS")?);
    let pages = param(need, "pages")?;
    let page_bytes = need.state_layout.ok_or("no state")?.unit_stride_bytes;
    let v_at = PAGE as usize * kv * 2;
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(rows as i64, &[]));
    let long = |n| scalar(n, 8);
    let mut args = vec![
        pointer(0, 0),
        pointer(1, 0),
        pointer(2, 0),
        pointer(2, v_at),
        pointer(3, 0),
    ];
    args.extend([
        long(kv),
        long(fused),
        long(page_bytes as usize / 2),
        long(128),
        long(0),
        long(0),
        long(kv),
    ]);
    args.extend([ArgWire::Null, ArgWire::Null]);
    let slot = |by| (by, word(3, WordKindWire::I64, 0, &[(1, Dim(0))]));
    let stored = || with(sum(0, &[]), &[slot(1)]);
    let ports = |n: &LinearWire| {
        vec![
            rows_of(0, n, kv, kv, 0, false),
            rows_of(1, n, kv, fused, 0, false),
        ]
    };
    // The box (row t, _, element, page p, row i of the page).
    let pool = |from: usize| {
        let bounds = [
            some.clone(),
            sum(1, &[]),
            sum(kv as i64, &[]),
            sum(0, &[(1, Param(pages))]),
            sum(PAGE, &[]),
        ];
        let at = sum(
            from as i64,
            &[
                (page_bytes as i64, Dim(3)),
                (2 * kv as i64, Dim(4)),
                (2, Dim(2)),
            ],
        );
        let up = with(sum(0, &[(PAGE, Dim(3)), (1, Dim(4))]), &[slot(-1)]);
        let down = with(sum(0, &[(-PAGE, Dim(3)), (-1, Dim(4))]), &[slot(1)]);
        ViewWire {
            guards: vec![stored(), up, down],
            ..view(2, &bounds, at, 2, BF16, true)
        }
    };
    let rows_only = [some.clone()];
    let mut pre = vec![
        all(
            &rows_only,
            &[stored()],
            with(sum(-1, &[(PAGE, Param(pages))]), &[slot(-1)]),
        ),
        AssertWire::Distinct {
            rank: 1,
            bounds: rows_only.to_vec(),
            guards: vec![stored()],
            value: stored(),
        },
        all(
            &[sum(rows as i64, &[(-1, Param(n))])],
            &[],
            with(
                sum(-1, &[]),
                &[(
                    -1,
                    word(3, WordKindWire::I64, 0, &[(1, Dim(0)), (1, Param(n))]),
                )],
            ),
        ),
    ];
    // No row this step writes is one that a request held before it: (request, page, row of the
    // page) on the right.
    let start = |by, r, after| (by, word(6, Int, after, &[(1, Dim(r))]));
    let len = |by, r| (by, word(5, Int, 0, &[(1, Dim(r))]));
    pre.push(AssertWire::Apart {
        left: FamilyWire {
            rank: 1,
            bounds: rows_only.to_vec(),
            guards: vec![stored()],
            value: stored(),
        },
        right: FamilyWire {
            rank: 3,
            bounds: vec![
                sum(0, &[(1, Param(s))]),
                sum(TABLE_ROW, &[]),
                sum(PAGE, &[]),
            ],
            guards: vec![with(
                sum(-1, &[(-PAGE, Dim(1)), (-1, Dim(2))]),
                &[len(1, 0), start(-1, 0, 1), start(1, 0, 0)],
            )],
            value: with(
                sum(0, &[(1, Dim(2))]),
                &[(PAGE, word(4, Int, 0, &[(TABLE_ROW, Dim(0)), (1, Dim(1))]))],
            ),
        },
    });
    // The slot of a row is its position's: (row, request, page, row of the page).
    let bounds = [
        some.clone(),
        sum(0, &[(1, Param(s))]),
        sum(TABLE_ROW, &[]),
        sum(PAGE, &[]),
    ];
    let guards = [
        with(sum(0, &[(1, Dim(0))]), &[start(-1, 1, 0)]),
        with(sum(-1, &[(-1, Dim(0))]), &[start(1, 1, 1)]),
        with(
            sum(0, &[(PAGE, Dim(2)), (1, Dim(3)), (-1, Dim(0))]),
            &[len(-1, 1), start(1, 1, 1)],
        ),
        with(
            sum(0, &[(1, Dim(0)), (-PAGE, Dim(2)), (-1, Dim(3))]),
            &[len(1, 1), start(-1, 1, 1)],
        ),
    ];
    let page = |by| (by, word(4, Int, 0, &[(TABLE_ROW, Dim(1)), (1, Dim(2))]));
    pre.push(all(
        &bounds,
        &guards,
        with(sum(0, &[(-1, Dim(3))]), &[slot(1), page(-PAGE)]),
    ));
    pre.push(all(
        &bounds,
        &guards,
        with(sum(0, &[(1, Dim(3))]), &[page(PAGE), slot(-1)]),
    ));
    pre.push(all(
        &[sum(reqs as i64, &[])],
        &[],
        with(sum(0, &[]), &[len(1, 0)]),
    ));
    pre.push(all(
        &[sum(reqs as i64, &[])],
        &[],
        with(sum(131_072, &[]), &[len(-1, 0)]),
    ));
    pre.push(all(
        &[sum(0, &[(1, Param(s))])],
        &[],
        with(sum(0, &[(1, Param(n))]), &[start(-1, 0, 1)]),
    ));
    pre.extend(within(n, rows));
    pre.extend(within(s, reqs));
    pre.push(all(&[], &[], with(sum(-1, &[(1, Param(pages))]), &[])));
    pre.push(all(
        &[],
        &[],
        with(sum((1 << 27) - 1, &[(-1, Param(pages))]), &[]),
    ));
    pre.push(taken(build, rows)?);
    let mut reads = ports(&every);
    reads.push(view(
        3,
        &[every, sum(1, &[]), sum(1, &[])],
        sum(0, &[(8, Dim(0))]),
        8,
        I64,
        false,
    ));
    let c = one_event(
        n,
        launch([rows, 1, 1], [512, 1, 1], args),
        [reads, vec![pool(0), pool(v_at)]],
        pre,
        ports(&some),
        &[],
        vec![
            (pool(0), OperandWire::Input(0), vec![stored()]),
            (pool(v_at), OperandWire::Input(1), vec![stored()]),
        ],
    );
    Ok((c, vec![build]))
}

/// The library's product of rows of `k` with weights that give `parts` values each, on `build`.
/// Buffers: x 0, w 1, d 2, workspace 3.
fn product(need: &NeedWire<'_>, build: &'static Binary, k: usize, parts: &[usize]) -> Made {
    let (n, rows) = live(need, "ROWS")?;
    let bytes = constant(build, "WORKSPACE_MAX");
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(rows as i64, &[]));
    let space = if bytes == 0 {
        ArgWire::Null
    } else {
        pointer(3, 0)
    };
    let args = vec![
        pointer(1, 0),
        pointer(0, 0),
        pointer(2, 0),
        scalar(rows, 4),
        space,
        scalar(bytes, 8),
    ];
    let all: usize = parts.iter().sum();
    // Each part with the values before it.
    let each = || {
        parts
            .iter()
            .enumerate()
            .map(|(i, &part)| (i as u64, part, parts[..i].iter().sum::<usize>()))
    };
    let ports = |n: &LinearWire| {
        let weights = each().map(|(_, part, before)| whole_of(1, n, part * k, 2 * before * k));
        std::iter::once(rows_of(0, n, k, k, 0, false))
            .chain(weights)
            .collect::<Vec<_>>()
    };
    let gives = |n: &LinearWire| {
        each()
            .map(|(_, part, before)| rows_of(2, n, part, all, 2 * before, true))
            .collect::<Vec<_>>()
    };
    let (mut reads, mut writes) = (ports(&every), gives(&every));
    if bytes != 0 {
        let scratch = |written| {
            view(
                3,
                &[sum(bytes as i64 / 4, &[])],
                sum(0, &[(4, Dim(0))]),
                4,
                F32,
                written,
            )
        };
        reads.push(scratch(false));
        writes.push(scratch(true));
    }
    let operands: Vec<[u64; 2]> = each().map(|(i, _, _)| [0, i + 1]).collect();
    let nodes: Vec<(u64, &[u64], usize)> = each()
        .zip(&operands)
        .map(|((i, part, _), args)| (i, &args[..], part))
        .collect();
    let c = one_event(
        n,
        launch([1; 3], [1; 3], args),
        [reads, writes],
        within(n, rows).to_vec(),
        ports(&some),
        &nodes,
        (0..)
            .zip(gives(&some))
            .map(|(i, view)| (view, OperandWire::Body(i), vec![]))
            .collect(),
    );
    Ok((c, vec![build.entry]))
}

/// The sampler with its pick table and without: its live count is the one that `picked` says.
/// `table` is whether the kernel has the pick table. Buffers: logits 0, words 1, pos 2, out 3,
/// pick_rows 4.
fn sampler(need: &NeedWire<'_>, table: bool, picked: bool) -> Made {
    const VOCAB: usize = 128_256;
    // The settings of a row, and of them top-p and min-p, which are at most the bits of 1.0.
    const SETTINGS: i64 = 7;
    const ONE: i64 = 0x3F80_0000;
    let (n, size) = live(need, if picked { "PICKS" } else { "ROWS" })?;
    let (some, every) = (sum(0, &[(1, Param(n))]), sum(size as i64, &[]));
    let long = |b, n: &LinearWire, written| {
        view(
            b,
            &[n.clone(), sum(1, &[]), sum(1, &[])],
            sum(0, &[(8, Dim(0))]),
            8,
            I64,
            written,
        )
    };
    let ports = |n: &LinearWire| {
        let settings = sum(0, &[(4 * SETTINGS, Dim(0)), (4, Dim(2))]);
        let settings = view(
            1,
            &[n.clone(), sum(1, &[]), sum(SETTINGS, &[])],
            settings,
            4,
            U32,
            false,
        );
        vec![
            rows_of(0, n, VOCAB, VOCAB, 0, false),
            settings,
            long(2, n, false),
        ]
    };
    let setting = |k| word(1, WordKindWire::U32, k, &[(SETTINGS, Dim(0))]);
    let fact = |least: LinearWire, words: &[(i64, WordWire)]| {
        all(std::slice::from_ref(&some), &[], with(least, words))
    };
    let mut pre = within(n, size).to_vec();
    pre.push(taken("sample_bf16", size)?);
    pre.extend([
        fact(sum(-1, &[]), &[(1, setting(2))]),
        fact(sum(ONE, &[]), &[(-1, setting(2))]),
    ]);
    pre.push(fact(sum(ONE, &[]), &[(-1, setting(3))]));
    if table {
        let row = || word(4, WordKindWire::I32, 0, &[(1, Dim(0))]);
        pre.push(fact(sum(0, &[]), &[(1, row())]));
        pre.push(fact(
            sum(-1, &[(1, Param(param(need, "rows")?))]),
            &[(-1, row())],
        ));
        let value = with(sum(0, &[]), &[(1, row())]);
        pre.push(AssertWire::Distinct {
            rank: 1,
            bounds: vec![some.clone()],
            guards: vec![],
            value,
        });
    }
    let args = vec![
        pointer(0, 0),
        pointer(1, 0),
        pointer(2, 0),
        pointer(3, 0),
        scalar(size, 8),
        scalar(VOCAB, 8),
    ];
    let mut c = one_event(
        n,
        launch([size, 1, 1], [1024, 1, 1], args),
        [ports(&every), vec![long(3, &every, true)]],
        pre,
        ports(&some),
        &[(0, &[0, 1, 2], 1)],
        vec![(long(3, &some, true), OperandWire::Body(0), vec![])],
    );
    // A refusal is -1 or -2, any other word one of the vocabulary.
    let out = || word(3, WordKindWire::I64, 0, &[(1, Dim(0))]);
    let written = |least, by| {
        all(
            std::slice::from_ref(&every),
            &[],
            with(sum(least, &[]), &[(by, out())]),
        )
    };
    c.events[0].int_post = vec![written(2, 1), written(VOCAB as i64 - 1, -1)];
    Ok((c, vec!["sample_bf16"]))
}

/// Every field of `c` by its name, down to one argument, view, fact, node, port and output.
fn fields(c: &ContractWire) -> Vec<(String, String)> {
    fn each<T: std::fmt::Debug>(out: &mut Vec<(String, String)>, name: &str, all: &[T]) {
        out.push((format!("number of {name}s"), all.len().to_string()));
        out.extend(
            all.iter()
                .enumerate()
                .map(|(i, x)| (format!("{name} {i}"), format!("{x:?}"))),
        );
    }
    let mut out = vec![("events".to_string(), c.events.len().to_string())];
    for EventWire {
        launches,
        preds,
        reads,
        writes,
        int_pre,
        int_post,
    } in &c.events
    {
        for LaunchWire {
            kernel,
            rank,
            device,
            digest,
            grid,
            block,
            peer,
            args,
            comm,
        } in launches
        {
            each(
                &mut out,
                "plan number of the launch",
                &[*kernel, *rank, *device],
            );
            out.push(("digest".into(), format!("{digest:?}")));
            out.push(("grid".into(), format!("{grid:?}")));
            out.push(("block".into(), format!("{block:?}")));
            out.push(("peer and communicator".into(), format!("{peer:?} {comm:?}")));
            each(&mut out, "argument", args);
        }
        each(&mut out, "earlier event", preds);
        each(&mut out, "read", reads);
        each(&mut out, "write", writes);
        each(&mut out, "entry fact", int_pre);
        each(&mut out, "exit fact", int_post);
    }
    out.push(("items".into(), format!("{:?}", c.items)));
    each(&mut out, "port", &c.inputs);
    each(&mut out, "node", &c.body);
    each(&mut out, "output", &c.outputs);
    out
}

/// The fields in which two contracts differ, by name; the last name covers a list that one has
/// longer.
fn differ(mine: &ContractWire, main: &ContractWire) -> Vec<String> {
    if mine == main {
        return vec![];
    }
    let (a, b) = (fields(mine), fields(main));
    let mut out: Vec<String> = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.0.clone())
        .collect();
    if a.len() != b.len() {
        out.push("number of fields".into());
    }
    assert!(!out.is_empty(), "the list of fields leaves one out");
    out
}

static CATALOG: LazyLock<KernelCatalogWire> = LazyLock::new(catalog);

/// How often each entry was held against the catalog's own, and how often with a contract of this
/// file.
static HELD: Mutex<BTreeMap<String, (usize, usize)>> = Mutex::new(BTreeMap::new());

/// The contract that this file has for entry `id`. It has none for the other kernel that the
/// catalog serves below the library's row numbers, and none for the products on two GPUs, whose
/// weights the library reads a row for each input (`products_by_input.rs` of the kernels' crate
/// holds those places by hand).
fn by_hand(id: &str, n: &NeedWire<'_>) -> Option<Made> {
    let library = |k, parts: &[usize]| {
        library_build(id, n.bucket.tokens).map(|build| product(n, build, k, parts))
    };
    match id {
        "ind_86034d73" | "ind_86034d73.copy" => Some(norm(n)),
        "ind_e15bcaed" => Some(rotary(n, [4096, 1024, 512, 2048], "ind_e15bcaed")),
        "ind_e0025047" => Some(rotary(n, [2048, 512, 256, 1024], "ind_e0025047")),
        "embed_gather_bf16" | "embed_gather_bf16.copy" => Some(embed(n)),
        "kv_write_bf16_kvh8_d128_p16" => {
            Some(kv_store(n, 1024, 6144, "kv_write_bf16_kvh8_d128_p16"))
        }
        "kv_write_bf16_kvh4_d128_p16" => {
            Some(kv_store(n, 512, 3072, "kv_write_bf16_kvh4_d128_p16"))
        }
        "sample_bf16" => Some(sampler(n, true, true)),
        "sample_bf16.rows" => Some(sampler(n, false, false)),
        "lt_l31_tp1_gate_up" => library(4096, &[14_336, 14_336]),
        "lt_l31_tp1_down" => library(14_336, &[4096]),
        _ => None,
    }
}

/// A contract of the catalog with the numbers it would have of its own: `nodes` is the operation of
/// each node of its body.
fn own_numbers(mut c: ContractWire, nodes: &[u64], policy: &PolicyWire) -> Made {
    const FORMATS: [(&str, u64); 5] = [
        ("coral/bf16", BF16),
        ("coral/f32", F32),
        ("coral/i32", I32),
        ("coral/u32", U32),
        ("coral/i64", I64),
    ];
    let joint = c.events.iter().any(|e| e.launches.len() > 1);
    let place = |v: &mut ViewWire| {
        let spec = policy.codecs.get(v.codec as usize).ok_or("no such codec")?;
        v.codec = FORMATS
            .iter()
            .find(|(id, _)| *id == spec.id)
            .ok_or("no format has this codec")?
            .1;
        Ok::<_, &'static str>(())
    };
    let mut builds = vec![];
    for e in &mut c.events {
        for l in &mut e.launches {
            builds.push(entry_of(&l.digest).ok_or("no build has this digest")?);
            (l.device, l.digest) = (0, vec![]);
            l.rank = if joint { l.rank } else { 0 };
        }
        e.reads
            .iter_mut()
            .chain(&mut e.writes)
            .try_for_each(place)?;
    }
    c.inputs
        .iter_mut()
        .map(|p| &mut p.view)
        .chain(c.outputs.iter_mut().map(|o| &mut o.view))
        .try_for_each(place)?;
    if nodes.len() != c.body.len() {
        return Err("the body has another number of nodes");
    }
    c.body.iter_mut().zip(nodes).for_each(|(b, op)| b.op = *op);
    Ok((c, builds))
}

/// `need` with the numbers of its parameters by which a contract is asked, so that the contract of
/// it has them too.
fn asked_by_own<'a>(need: &NeedWire<'a>) -> Result<NeedWire<'a>, &'static str> {
    let own = |(role, _): &(String, ParamIxWire)| Ok((role.clone(), own_param(need, role)?));
    Ok(NeedWire {
        params: need.params.iter().map(own).collect::<Result<_, &str>>()?,
        ..need.clone()
    })
}

/// The answer of any entry for `need`, as it follows from its contract and from what
/// `contract_rows.rs` says for it. It must be the catalog's own. An entry of which that file says
/// nothing keeps the catalog's.
fn answer(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let entry = CATALOG
        .select(need)
        .map_err(|_| "the catalog has no kernel for the need")?
        .entry;
    let main = entry.build.of(need)?;
    let id = entry
        .id
        .strip_prefix("coral.mi210/")
        .ok_or("another owner")?;
    // A row is asked in numbers of its own, and so is the catalog's contract that stands for it
    // here.
    let own = asked_by_own(need)?;
    let Some((row, nodes)) = said(id, &own) else {
        return Ok(main);
    };
    let made = by_hand(id, &own);
    let mine = usize::from(made.is_some());
    let (contract, builds) = made.unwrap_or_else(|| {
        entry
            .build
            .of(&own)
            .and_then(|asked| own_numbers(asked.contract, &nodes, need.policy))
    })?;
    let place = EntryPlace {
        buckets: &[],
        part: part(id),
    };
    let covered = covers(&contract, &row, &entry.covers.target, &place)?;
    // As the catalog does it: sorted in its own numbers, then the plan's go in.
    let got = built(normal(contract)?, &builds, table_digest_of, &row, need)?;
    let at = || format!("{id} at {:?}, rank {}", need.bucket, need.rank);
    // An event's reads, writes and facts are sets: the contracts of the macro list them in the
    // order of `normal`.
    let sorted = |c: &ContractWire| normal(c.clone());
    assert_eq!(
        differ(&sorted(&got.contract)?, &sorted(&main.contract)?),
        Vec::<String>::new(),
        "{}",
        at()
    );
    assert_eq!(got.binding, main.binding, "{}", at());
    assert_eq!(got.buffers, main.buffers, "{}", at());
    assert_eq!(
        CoversWire {
            buckets: entry.covers.buckets.clone(),
            ..covered
        },
        entry.covers,
        "{}",
        at()
    );
    let mut held = HELD.lock().map_err(|_| "another case failed")?;
    let count = held.entry(id.into()).or_default();
    *count = (count.0 + 1, count.1 + mine);
    Ok(got)
}

/// A need of the second of two ranks for the first operations of `ops`, each with its number of
/// inputs, at 32 requests and 256 rows.
fn need<'a>(policy: &'a PolicyWire, ops: &[(OpModeWire, usize)]) -> NeedWire<'a> {
    let node = |base| NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    };
    let op = |(i, (mode, inputs)): (u64, &(OpModeWire, usize))| NeedOpWire {
        node: node(100 + i),
        mode: *mode,
        steps: StepsWire::All,
        inputs: (0..*inputs as u64).map(|j| node(10 * i + j)).collect(),
        op: 7 + i,
        len: 1,
    };
    let state = StateShapeWire {
        unit_stride_bytes: 1 << 16,
        cells_per_unit: 16,
        layer: 0,
        max_requests: 32,
        store: 0,
        units: None,
        steps_read: None,
    };
    NeedWire {
        policy,
        leaves: &[],
        target: "hip:gfx90a:64".into(),
        ops: (0..).zip(ops).map(op).collect(),
        bucket: BatchBucketWire {
            requests: 32,
            tokens: 256,
        },
        max_picked_tokens: 32,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(state),
        params: (0..)
            .zip(["pages", "rows", "requests", "prev", "slots"])
            .map(|(i, r)| (r.into(), ParamIxWire(i)))
            .collect(),
        rank: 1,
        device: 2,
        ranks: vec![1, 2],
    }
}

/// Four planted faults, each in the numbers of a contract alone: two operations exchanged, a codec
/// by another name, two parameters exchanged, two buffers exchanged. The comparison names the
/// fields that each one changes, and no other.
#[test]
fn an_exchanged_number_is_named() -> Result<(), &'static str> {
    let row = |id: &str| RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    };
    let codecs = [
        "coral/bf16",
        "coral/f32",
        "coral/i32",
        "coral/i64",
        "coral/u32",
    ]
    .map(row)
    .to_vec();
    let policy = PolicyWire {
        ops: vec![],
        codecs,
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let all = &*CATALOG;
    let against = |id: &str, made: Made, need: &NeedWire<'_>| {
        let entry = all
            .by_id(&format!("coral.mi210/{id}"))
            .ok_or("no such entry")?;
        let (contract, builds) = made?;
        // The catalog sorts a contract in its own numbers, before the plan's go in.
        Ok::<_, &str>(differ(
            &filled(normal(contract)?, &builds, table_digest_of, &[], need)?,
            &entry.build.of(need)?.contract,
        ))
    };
    let changed = |made: Made, change: &dyn Fn(&mut ContractWire)| {
        made.map(|(mut c, builds)| {
            change(&mut c);
            (c, builds)
        })
    };
    use OpModeWire::{Compute, Store};

    // q and k are turned by the same cosines and sines.
    let mut n = need(&policy, &[(Compute, 3), (Compute, 3)]);
    let angles = n.ops[0].inputs[1..].to_vec();
    n.ops[1].inputs.splice(1.., angles);
    let turned = || rotary(&n, [4096, 1024, 512, 2048], "ind_e15bcaed");
    assert_eq!(against("ind_e15bcaed", turned(), &n)?, Vec::<String>::new());
    let swap = changed(turned(), &|c| {
        c.body[0].op = 1;
        c.body[1].op = 0;
    });
    assert_eq!(against("ind_e15bcaed", swap, &n)?, ["node 0", "node 1"]);

    let n = need(&policy, &[(Compute, 2)]);
    assert_eq!(against("ind_86034d73", norm(&n), &n)?, Vec::<String>::new());
    let other = changed(norm(&n), &|c| c.inputs[1].view.codec = F32);
    assert_eq!(against("ind_86034d73", other, &n)?, ["port 1"]);
    let buffers = changed(norm(&n), &|c| {
        for v in &mut c.events[0].reads {
            v.cells[0].buffer.0 ^= 1;
        }
    });
    assert_eq!(against("ind_86034d73", buffers, &n)?, ["read 0", "read 1"]);

    // Rows and requests exchanged where the contract asks for them: every number and every bound
    // that names one.
    let n = need(&policy, &[(Store(1), 3), (Store(1), 2)]);
    let stored = |n: &NeedWire<'_>| kv_store(n, 1024, 6144, "kv_write_bf16_kvh8_d128_p16");
    assert_eq!(
        against("kv_write_bf16_kvh8_d128_p16", stored(&n), &n)?,
        Vec::<String>::new()
    );
    let mut roles = n.clone();
    roles.params[1].1 = ParamIxWire(2);
    roles.params[2].1 = ParamIxWire(1);
    let named = against("kv_write_bf16_kvh8_d128_p16", stored(&roles), &n)?;
    // Eleven facts name one of the two. In which place each stands goes by the sort.
    let (facts, rest): (Vec<_>, Vec<_>) = named
        .into_iter()
        .partition(|field| field.starts_with("entry fact"));
    assert_eq!(facts.len(), 11, "{facts:?}");
    assert_eq!(
        rest,
        ["write 0", "write 1", "items", "port 0", "port 1", "output 0", "output 1"]
    );
    Ok(())
}

/// The digest of every contract that a plan of `p` runs.
fn digests(p: &ReadPlans) -> BTreeSet<[u8; 32]> {
    let d = &p.deployment;
    let of = |(q, plan): (u64, &coral_plan_ir::data::PlanData)| {
        let one = |u: &coral_plan_ir::data::UnitData| {
            key_bytes(d, PlanIx(q), &d.contracts[u.contract.0 as usize])
        };
        plan.units
            .iter()
            .filter_map(one)
            .map(|bytes| sha256(&bytes))
            .collect::<Vec<_>>()
    };
    (0..).zip(&d.plans).flat_map(of).collect()
}

#[test]
fn every_entry_that_follows_from_its_contract_is_the_catalogs() -> Result<(), String> {
    let mut all = catalog();
    all.entries
        .iter_mut()
        .for_each(|e| e.build = KernelBuild::Whole(answer));
    let of = |gpus| {
        let (mine, main) = (digests(&plans_of(&all, gpus)?), digests(plans(gpus)?));
        println!(
            "{gpus} GPUs: {} contracts, {} not on main",
            mine.len(),
            mine.difference(&main).count()
        );
        assert!(main.len() > 100, "{gpus} GPUs");
        assert_eq!(mine, main, "{gpus} GPUs");
        Ok::<_, String>(())
    };
    std::thread::scope(|s| {
        let two = s.spawn(|| of(2));
        of(1)?;
        two.join().map_err(|_| "two GPUs failed")?
    })?;
    let held = HELD.lock().map_err(|_| "a case failed")?;
    println!("{held:?}");
    // Every entry that has a name here, but the one of the next test, which a plan need not ask
    // for.
    let named = my_ids()?
        .into_iter()
        .map(|(id, _)| id.replacen("coral.mi210/", "", 1));
    let missing: Vec<String> = named
        .filter(|id| {
            !held.contains_key(id) && !["ind_2e3ec014", "ind_2e3ec014.copy"].contains(&id.as_str())
        })
        .collect();
    assert_eq!(
        missing,
        Vec::<String>::new(),
        "entries that no plan asked for"
    );
    assert_eq!(
        held.values().filter(|(_, by_hand)| *by_hand > 0).count(),
        12,
        "contracts of this file"
    );
    Ok(())
}

/// The kernel that takes a row's word from the device's last picks is in none of the plans above.
/// Its port of the step before has a key of its own: group -4 and the entry that the row's word
/// `src` names. On two GPUs its value is each rank's own copy.
#[test]
fn a_port_with_a_key_of_its_own_is_the_catalogs() -> Result<(), &'static str> {
    let row = |id: &str| RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    };
    let codecs = ["coral/bf16", "coral/i32", "coral/i64"].map(row).to_vec();
    let policy = PolicyWire {
        ops: vec![],
        codecs,
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let whole = need(&policy, &[(OpModeWire::Compute, 2)]);
    let copy = NeedWire {
        part: PartNeedWire::Copy { rank: 1, count: 2 },
        ..whole.clone()
    };
    for (id, need) in [("ind_2e3ec014", whole), ("ind_2e3ec014.copy", copy)] {
        let entry = CATALOG
            .by_id(&format!("coral.mi210/{id}"))
            .ok_or("no such entry")?;
        let main = entry.build.of(&need)?;
        let own = asked_by_own(&need)?;
        let (row, nodes) = said(id, &own).ok_or("contract_rows.rs says nothing of it")?;
        let (contract, builds) = own_numbers(entry.build.of(&own)?.contract, &nodes, &policy)?;
        let place = EntryPlace {
            buckets: &[],
            part: part(id),
        };
        let covered = covers(&contract, &row, &entry.covers.target, &place)?;
        assert_eq!(
            CoversWire {
                buckets: entry.covers.buckets.clone(),
                ..covered
            },
            entry.covers
        );
        // `row` names no declaration, so its answer has no origin.
        assert_eq!(
            built(contract.clone(), &builds, table_digest_of, &row, &need)?,
            BuiltWire {
                origin: None,
                ..main.clone()
            }
        );
        // Without its key the port is taken for a row of this step, or for a value of no row, and
        // is not the catalog's.
        let plain = EntryVariant {
            keys: vec![],
            ..row
        };
        assert_ne!(
            built(contract, &builds, table_digest_of, &plain, &need)?.binding,
            main.binding
        );
    }
    Ok(())
}

/// The id and the part of every entry in `contract_rows.rs`, by the rule for names.
fn my_ids() -> Result<Vec<(String, PartPatternWire)>, &'static str> {
    let launch = |rank| LaunchWire {
        rank,
        ..launch([1; 3], [1; 3], vec![])
    };
    let event = EventWire {
        launches: vec![launch(0), launch(1)],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let joint = ContractWire {
        events: vec![event],
        items: number(0),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let one = ContractWire {
        events: vec![],
        ..joint.clone()
    };
    let of = |(name, picked, part)| {
        let ranks = matches!(name, EntryName::Builds(all) if all[0].starts_with("rccl_"));
        Ok((
            id(
                "coral.mi210",
                if ranks { &joint } else { &one },
                name,
                picked,
                part,
            )?,
            part,
        ))
    };
    names().into_iter().map(of).collect()
}

/// The rule for names gives each of the 46 entries the id that the catalog has for it, byte for
/// byte, and its part.
#[test]
fn every_id_is_the_catalogs() -> Result<(), &'static str> {
    let mine = my_ids()?;
    assert_eq!(
        mine.iter().map(|(id, _)| id).collect::<BTreeSet<_>>().len(),
        46
    );
    for (id, part) in mine {
        assert_eq!(
            CATALOG.by_id(&id).map(|e| e.covers.parts.clone()),
            Some(vec![part]),
            "{id}"
        );
    }
    Ok(())
}

/// A planted contract whose launch is a library call and the word after it, `.then(..)`: here the
/// all-reduce of two GPUs with a second build for each rank. It stops the plans, by the entry's id
/// and its own cause.
#[test]
fn a_call_with_a_word_after_it_stops_the_plans() -> Result<(), String> {
    const SUM: &str = "coral.mi210/rccl_tree_all_reduce_sum_h4096_bf16";
    fn then(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        let main = (CATALOG.by_id(SUM).ok_or("no such entry")?.build).of(need)?;
        let (contract, builds) = own_numbers(main.contract.clone(), &[0], need.policy)?;
        Ok(BuiltWire {
            contract: filled(
                contract,
                &[&builds[..], &builds[..]].concat(),
                table_digest_of,
                &[],
                need,
            )?,
            ..main
        })
    }
    let mut all = catalog();
    all.entries
        .iter_mut()
        .find(|e| e.id == SUM)
        .ok_or("no such entry")?
        .build = KernelBuild::Whole(then);
    let said = plans_of(&all, 2).err().ok_or("built")?;
    let cause = "a launch of a library call and the word after it, `.then(..)`, has no launch digest of its own yet";
    assert!(
        said.contains(&format!("NotBuilt({SUM:?}, {cause:?})")),
        "{said}"
    );
    Ok(())
}

/// The choice of the picks or the rows turned round, at the row with a pick table and at the row
/// without one: each alone changes contracts that the one-GPU plans ask for, by digest.
#[test]
fn a_live_count_chosen_the_other_way_changes_a_digest() -> Result<(), String> {
    fn turned(need: &NeedWire<'_>, id: &str, table: bool) -> Result<BuiltWire, &'static str> {
        let main = (CATALOG.by_id(id).ok_or("no such entry")?.build).of(need)?;
        let (contract, builds) = sampler(need, table, !table)?;
        let mut built = BuiltWire {
            contract: filled(contract, &builds, table_digest_of, &[], need)?,
            ..main
        };
        if table {
            // It counts every row now, and the builder asks that its buffers hold as many.
            let long = built.buffers.iter_mut().filter_map(|b| b.bytes.as_mut());
            long.for_each(|n| *n = *n / need.max_picked_tokens * need.bucket.tokens);
        }
        Ok(built)
    }
    type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;
    const WITH: (&str, Build) = ("coral.mi210/sample_bf16", |n| {
        turned(n, "coral.mi210/sample_bf16", true)
    });
    const WITHOUT: (&str, Build) = ("coral.mi210/sample_bf16.rows", |n| {
        turned(n, "coral.mi210/sample_bf16.rows", false)
    });
    let main = digests(plans(1)?);
    let of = |(id, build): (&str, Build)| {
        let mut all = catalog();
        all.entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or("no such entry")?
            .build = KernelBuild::Whole(build);
        let new = digests(&plans_of(&all, 1)?).difference(&main).count();
        println!("{id} turned round: {new} contracts that main does not have");
        Ok::<_, String>(new)
    };
    std::thread::scope(|s| {
        let with = s.spawn(|| of(WITH));
        let without = of(WITHOUT)?;
        let with = with.join().map_err(|_| "a case failed")??;
        assert!(
            with > 0 && without > 0,
            "{with} with a pick table, {without} without"
        );
        Ok(())
    })
}

/// A format of another crate: bf16's bytes, and a codec that no linked crate has.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q16: BinaryFormat = BinaryFormat::new(
    "q16",
    16,
    Some(BinaryTensorElem::Bf16),
    Some("acme/q16"),
    None,
);

/// The first norm in a format of another crate, which its contract may name. A plan without that
/// codec is not made. One that lists it is refused at verified startup by the codec's id, since no
/// linked crate has it. One whose values have another size than its codec's is refused there too.
#[test]
fn a_format_that_no_linked_crate_knows_is_refused_by_its_name() -> Result<(), String> {
    const NORM: &str = "coral.mi210/ind_86034d73";
    fn views(c: &mut ContractWire) -> impl Iterator<Item = &mut ViewWire> {
        let events = c
            .events
            .iter_mut()
            .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
        let ports = c.inputs.iter_mut().map(|p| &mut p.view);
        events
            .chain(ports)
            .chain(c.outputs.iter_mut().map(|o| &mut o.view))
    }
    fn other(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        let main = (CATALOG.by_id(NORM).ok_or("no such entry")?.build).of(need)?;
        let (mut contract, builds) = norm(need)?;
        views(&mut contract).for_each(|v| v.codec = codec_place(q16));
        Ok(BuiltWire {
            contract: filled(contract, &builds, table_digest_of, &[q16], need)?,
            ..main
        })
    }
    let mut all = catalog();
    all.entries
        .iter_mut()
        .find(|e| e.id == NORM)
        .ok_or("no such entry")?
        .build = KernelBuild::Whole(other);
    let said = plans_of(&all, 1).err().ok_or("built")?;
    assert!(
        said.contains(&format!(
            "NotBuilt({NORM:?}, \"the plan has no acme/q16 codec\")"
        )),
        "{said}"
    );

    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let main = &plans(1)?.deployment;
    let norm = |d: &DeploymentData| {
        let is = |l: &LaunchData| entry_of(&l.digest).is_some_and(|b| NORM.ends_with(b));
        d.contracts
            .iter()
            .position(|c| c.events.iter().any(|e| e.launches.iter().any(is)))
            .ok_or("no such contract")
    };
    let mut listed = main.clone();
    let (at, own) = (norm(main)?, main.policy.codecs.len());
    listed.policy.codecs.push(RegisteredSpec {
        id: "acme/q16".into(),
        attributes: vec![],
    });
    listed.contracts[at].inputs[0].view.codec = own as u64;
    let unknown = LibraryRefusal::UnknownId(SpecKind::Codec, own, "acme/q16".into());
    assert_eq!(
        verify_plan::<LmLibrary>(&model, &listed).err(),
        Some(Refusal::Library(unknown))
    );

    // Values of one byte under bf16's codec. The plan is refused, by a rule that comes first: the
    // port is not what the step before stores. The check of the formats, which runs after it, names
    // the bytes of a cell.
    let mut narrow = main.clone();
    narrow.contracts[at].inputs[0].view.cells[0].width = 1;
    assert!(matches!(
        verify_plan::<LmLibrary>(&model, &narrow).err(),
        Some(Refusal::Failed { .. })
    ));
    let known = <LmLibrary as Library>::formats(&narrow).ok_or("no formats")?;
    let sizes = |d: &DeploymentData| {
        check_contract_formats(&d.contracts[at], &known, Site::none(), &mut 0).err()
    };
    assert_eq!(sizes(main), None);
    match sizes(&narrow) {
        Some(Refusal::Failed {
            rule: Rule::Bindings,
            cause,
            ..
        }) => assert_eq!(cause, WIDTHS),
        other => return Err(format!("{other:?}")),
    }
    Ok(())
}
