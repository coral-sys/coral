//! CPU kernels that no small plan uses yet, each as the catalog hands it out: its contract through
//! the plan verifier's check, then its launch on the simulated device, against plain loops of what
//! the operator means. Each test also makes one mistake in the launch and sees the comparison
//! refuse it.
use coral_plan_schema::declared::OpModeWire;
use crate::support::{floats, Machine};
use coral_cpu_kernels::{catalog, TARGET};
use coral_test_plans::contracts::contract_of;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::contract_check::check_contract;
use coral_plan_devices::launch_args::check_args;
use coral_plan_ir::ids::{BufferIx, ContractIx, PlanIx, StreamIx, UnitIx};
use coral_plan_ir::refusal::Site;
use coral_plan_schema::data::{NodeIdWire, PolicyWire, RegisteredSpecWire};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;

/// Rows of the class, and how many of them the record has.
const ROWS: usize = 4;
const LIVE: usize = 3;
/// The pages of the kept rows, and the rows of each.
const PAGES: usize = 3;
const PAGE_ROWS: usize = 4;

/// One op of a need: its id, its words, how many inputs it has and how long a row of its value is.
type Op = (&'static str, Vec<u64>, usize, u64);

/// A kernel's one launch as a plan of its own.
struct Alone {
    data: DeploymentData,
    /// The buffers' roles, in order.
    roles: Vec<String>,
}

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn konst(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant),
        words: vec![],
    }
}

/// The catalog's pick `id` for `ops`, over pages of `page_bytes` bytes. The check of its contract
/// accepts it.
fn alone(id: &str, mode: OpModeWire, ops: &[Op], page_bytes: u64) -> Alone {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let policy = PolicyWire {
        ops: ops.iter().map(|(op, words, ..)| row(op, words)).collect(),
        codecs: ["coral/f32", "coral/i64", "coral/i32", "coral/u32"]
            .iter()
            .map(|c| row(c, &[]))
            .collect(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let node = |n| NodeIdWire {
        base: NodeIxWire(n),
        sub: 0,
    };
    let need_op = |(i, (_, _, inputs, len)): (u64, &Op)| NeedOpWire {
        node: node(i),
        mode,
        steps: StepsWire::All,
        inputs: (0..*inputs as u64)
            .map(|k| node(100 + 10 * i + k))
            .collect(),
        op: i,
        len: *len,
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.into(),
        ops: (0..).zip(ops).map(need_op).collect(),
        bucket: BatchBucketWire {
            requests: ROWS as u64,
            tokens: ROWS as u64,
        },
        max_picked_tokens: ROWS as u64,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: page_bytes,
            cells_per_unit: PAGE_ROWS as u64,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: ["rows", "pages", "requests"]
            .map(String::from)
            .into_iter()
            .zip((0..).map(ParamIxWire))
            .collect(),
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    let catalog = catalog();
    let got = catalog.select(&need).expect("a kernel covers the ops");
    assert_eq!(got.entry.id, id);
    let sizes: Vec<u64> = got
        .built
        .buffers
        .iter()
        .map(|b| b.bytes.unwrap_or(PAGES as u64 * page_bytes))
        .collect();
    let binding = BindingData {
        body_nodes: vec![],
        item_group: konst(-2),
        item_index: konst(0),
        inputs: vec![],
        outputs: vec![],
    };
    let plan = PlanData {
        units: vec![UnitData {
            contract: ContractIx(0),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: [ROWS, PAGES, ROWS].map(|most| (0, most as i64)).to_vec(),
            allocs: sizes
                .iter()
                .map(|b| AllocData {
                    device: 0,
                    tiles: vec![lin(*b as i64)],
                })
                .collect(),
            buffers: (0..sizes.len() as u64)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    };
    let g1 = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    let data = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![contract_of(got.built.contract)],
        plans: vec![plan],
    };
    let mut steps: u64 = 0;
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        contract: Some(ContractIx(0)),
        ..Site::none()
    };
    assert_eq!(
        check_contract(&data, PlanIx(0), UnitIx(0), &mut steps)
            .err()
            .map(|e| format!("{id}: {e:?}")),
        None
    );
    assert_eq!(
        check_args(
            &data.devices,
            &data.plans[0].frame,
            &data.contracts[0],
            site,
            &mut steps,
        )
        .err()
        .map(|e| format!("{id}: {e:?}")),
        None
    );
    Alone {
        data,
        roles: got.built.buffers.into_iter().map(|b| b.role).collect(),
    }
}

impl Alone {
    fn buffer(&self, role: &str) -> usize {
        self.roles
            .iter()
            .position(|r| r == role)
            .expect("a role of the contract")
    }

    /// The buffer `out` after the launch, over buffers that hold `held` at their start.
    fn run(&self, held: &[(&str, Vec<u8>)], out: &str) -> Vec<u8> {
        let mut m = Machine::new(&self.data, vec![LIVE as i64, PAGES as i64, 1], |_, a| {
            format!("buffer {a}")
        });
        for (role, bytes) in held {
            m.write(0, BufferIx(self.buffer(role) as u64), bytes);
        }
        m.run(0);
        m.pieces().swap_remove(self.buffer(out)).2
    }

    /// The launch's constant `at`, counted from the first argument that is no pointer.
    fn constant(&mut self, at: usize) -> &mut i64 {
        let args = &mut self.data.contracts[0].events[0].launches[0].args;
        let mut constants = args.iter_mut().filter_map(|a| match a {
            ArgData::Scalar { value, .. } => Some(&mut value.linear.constant),
            _ => None,
        });
        constants.nth(at).expect("a constant")
    }
}

/// `n` different numbers.
fn numbers(n: usize, from: f32) -> Vec<f32> {
    (0..n).map(|i| from + i as f32 * 0.25).collect()
}

#[test]
fn a_slice_is_its_run_of_each_row() {
    for (places, columns, first, count) in [(1, 7, 2, 3), (2, 256, 192, 64), (1, 5, 0, 5)] {
        let words = [places, columns, first, count].map(|w| w as u64).to_vec();
        let op = ("coral/slice", words, 1, (places * count) as u64);
        let mut k = alone("coral.cpu/slice-f32", OpModeWire::Compute, &[op], 0);
        let x = numbers(ROWS * places * columns, 1.0);
        let right: Vec<f32> = x
            .chunks(columns)
            .flat_map(|r| r[first..first + count].to_vec())
            .collect();
        let held = [("x", floats(&x))];
        assert_eq!(
            k.run(&held, "out"),
            floats(&right),
            "{columns} columns from {first}"
        );
        // Planted: the run starts one number off.
        *k.constant(1) += if first == 0 { 0 } else { -1 };
        assert_eq!(
            k.run(&held, "out") == floats(&right),
            first == 0,
            "{columns} columns from {first}"
        );
    }
}

/// The joint of 64 and 192 numbers is that of DeepSeek's heads.
#[test]
fn a_concat_is_both_rows_one_after_the_other() {
    for (places, a, b) in [(1, 3, 2), (1, 64, 192), (32, 192, 64), (2, 4, 4)] {
        let words = [places, a, b].map(|w| w as u64).to_vec();
        let op = ("coral/concat", words, 2, (places * (a + b)) as u64);
        let mut k = alone("coral.cpu/concat-f32", OpModeWire::Compute, &[op], 0);
        let (x, y) = (
            numbers(ROWS * places * a, 1.0),
            numbers(ROWS * places * b, -90_000.0),
        );
        let right: Vec<f32> = x
            .chunks(a)
            .zip(y.chunks(b))
            .flat_map(|(x, y)| [x, y].concat())
            .collect();
        let held = [("a", floats(&x)), ("b", floats(&y))];
        assert_eq!(k.run(&held, "out"), floats(&right), "{a} and {b}");
        // Planted: the first width is taken for both. Equal widths do not show it; a shorter second
        // input would be read past its end.
        if b >= a {
            *k.constant(1) = a as i64;
            assert_eq!(k.run(&held, "out") == floats(&right), a == b, "{a} and {b}");
            *k.constant(1) = b as i64;
        }
        // Planted: the second input's row comes first.
        (*k.constant(0), *k.constant(1)) = (b as i64, a as i64);
        k.data.contracts[0].events[0].launches[0].args.swap(0, 1);
        assert_ne!(k.run(&held, "out"), floats(&right), "{a} and {b}");
    }
}

/// The numbers are equal but for the rounding of f32, at the size of the largest number of a head.
fn near(got: &[u8], right: &[f64]) -> bool {
    let got = got
        .chunks_exact(4)
        .map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes"))));
    let most = right.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    got.len() == right.len() && got.zip(right).all(|(g, r)| (g - r).abs() <= most * 1e-6)
}

/// A head of DeepSeek's query: its last 64 numbers, turned two by two.
#[test]
fn neighbours_turn_together() {
    // First the worked example of the operator (3, 5, 7, 11, turned by a quarter turn and by none),
    // then heads of 64.
    for (heads, dim) in [(1, 4), (16, 64), (1, 64)] {
        let op = (
            "coral/rotate-pairs",
            vec![1, heads as u64, dim as u64, 1],
            3,
            (heads * dim) as u64,
        );
        let k = alone("coral.cpu/rotate-pairs-f32", OpModeWire::Compute, &[op], 0);
        let half = dim / 2;
        let (x, cos, sin) = if dim == 4 {
            (
                [3.0f32, 5.0, 7.0, 11.0].repeat(ROWS),
                [0.0f32, 1.0].repeat(ROWS),
                [1.0f32, 0.0].repeat(ROWS),
            )
        } else {
            let angles: Vec<f32> = (0..ROWS * half).map(|i| 0.3 + i as f32 * 0.7).collect();
            let turned = |f: fn(f32) -> f32| angles.iter().map(|a| f(*a)).collect::<Vec<f32>>();
            (
                numbers(ROWS * heads * dim, -40.0),
                turned(f32::cos),
                turned(f32::sin),
            )
        };
        // Number `i` of a head with number `pair(i).0`, by angle `pair(i).1`; `pair(i).2` says
        // which of the two it is.
        let turn = |pair: &dyn Fn(usize) -> (usize, usize, bool)| -> Vec<f64> {
            let number = |n: usize| {
                let (row, head, i) = (n / (heads * dim), n / dim * dim, n % dim);
                let (other, angle, first) = pair(i);
                let at = |v: &[f32], i: usize| f64::from(v[i]);
                let (c, s) = (at(&cos, row * half + angle), at(&sin, row * half + angle));
                at(&x, n) * c
                    + if first {
                        -at(&x, head + other) * s
                    } else {
                        at(&x, head + other) * s
                    }
            };
            (0..x.len()).map(number).collect()
        };
        let right = turn(&|i| (i ^ 1, i / 2, i % 2 == 0));
        let got = k.run(
            &[
                ("x", floats(&x)),
                ("cos", floats(&cos)),
                ("sin", floats(&sin)),
            ],
            "out",
        );
        assert!(near(&got, &right), "{heads} heads of {dim}");
        if dim == 4 {
            assert_eq!(got[..16], floats(&[-5.0, 3.0, 7.0, 11.0]));
        }
        // Planted: Llama's kernel in its place, number `i` with number `i + dim / 2`.
        let op = (
            "coral/rotate",
            vec![1, heads as u64, dim as u64, 1],
            3,
            (heads * dim) as u64,
        );
        let llama = alone("coral.cpu/rotate-f32", OpModeWire::Compute, &[op], 0);
        let twice = |v: &[f32]| {
            floats(
                &v.chunks(half)
                    .flat_map(|r| [r, r].concat())
                    .collect::<Vec<f32>>(),
            )
        };
        let roles = &llama.roles;
        let held = [
            (&*roles[0], floats(&x)),
            (&*roles[1], twice(&cos)),
            (&*roles[2], twice(&sin)),
        ];
        let other = llama.run(&held, "out");
        assert!(
            near(&other, &turn(&|i| ((i + half) % dim, i % half, i < half))),
            "{heads} heads of {dim}"
        );
        assert!(!near(&other, &right), "{heads} heads of {dim}");
    }
}

/// Rows of 512 latent numbers and of 64 turned key numbers in one page, the first ones before the
/// second.
#[test]
fn rows_of_two_widths_are_kept_in_one_page() {
    let (latent, key) = (512, 64);
    let page = PAGE_ROWS * (latent + key);
    let ops: [Op; 2] = [
        (
            "coral/rms-norm",
            vec![1, latent as u64, 0, 0, 1],
            2,
            latent as u64,
        ),
        (
            "coral/rotate-pairs",
            vec![1, 1, key as u64, 1],
            3,
            key as u64,
        ),
    ];
    let mut k = alone(
        "coral.cpu/keep-latent-f32",
        OpModeWire::Store(1),
        &ops,
        4 * page as u64,
    );
    let (a, b) = (numbers(ROWS * latent, 1.0), numbers(ROWS * key, -5000.0));
    // The last row is a padded one.
    let slots = [6i64, 0, 11, -1];
    let before = numbers(PAGES * page, 100_000.0);
    let mut right = before.clone();
    for (t, slot) in slots.iter().enumerate().take(LIVE) {
        let (at, r) = (
            *slot as usize / PAGE_ROWS * page,
            *slot as usize % PAGE_ROWS,
        );
        right[at + r * latent..][..latent].copy_from_slice(&a[t * latent..][..latent]);
        right[at + PAGE_ROWS * latent + r * key..][..key].copy_from_slice(&b[t * key..][..key]);
    }
    let slots = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
    let held = [
        ("k", floats(&a)),
        ("v", floats(&b)),
        ("kv", floats(&before)),
        ("slots", slots),
    ];
    assert!(k.run(&held, "kv") == floats(&right));
    // Planted: the second width is taken for the first.
    *k.constant(0) = key as i64;
    assert!(k.run(&held, "kv") != floats(&right));
}
