//! **Two numbers for one memory**, a planted fault. A plan names memory by buffers, and two buffers
//! may be the same bytes. Here the model's query goes through one more kernel, a slice that keeps
//! the whole row. The kernel has nothing in the step's block. It has scratch memory of its own: its
//! first launch reads the words that it finds there and vouches that each is between 0 and 16, and
//! its second reads by them. [`opens`] lays that scratch memory on the plugin's table on the
//! device, under the kernel's own number: as a buffer that begins where the block's copy begins, or
//! as one of the table's tile alone.
use crate::{BY_ANOTHER_NUMBER, affine, catalog, linear, word};
use coral::author::kernel::{DeclaredKernel, DeclaredOp, KernelDeclarations, RoleData, contract_of};
use coral::author::session::OpenConfig;
use coral::graph::{Kind, Reach};
use coral::plan::catalog::{
    AffineWire, ArgWire, AssertWire, BindingWire, BodyNodeWire, BufferIxWire, BufferRoleWire,
    BuiltWire, CellWire, ContractWire, DeclarationOriginWire, EventWire, KernelBuild,
    KernelCatalogWire, KernelEntryWire, LaunchWire, LinearWire, NeedWire, OpModeWire,
    OpPatternWire, OperandWire, OriginPlaceWire, OutputWire, ParamIxWire, PortWire, StepsWire,
    TargetWire, VarWire, ViewWire, WordRuleWire,
};
use external_plugin_table::MOST;
use external_session_run::kernels::{Declared, FORMATS, Kernel, ROWS};
use external_session_run::model::VOCAB;
use external_session_run::pages::PageKernel;
use external_session_run::{Opens, opens_for, with_pages};

/// The kernel's name.
pub const NAME: &str = "external.plugin-table/slice";
const SLICE: &str = "coral/slice";
/// The slice's words: one row of 16 numbers, from the first on, all of them.
const WORDS: [u64; 4] = [1, VOCAB, 0, VOCAB];
/// The bytes of the rows of a record.
const ROW_BYTES: u64 = 4 * VOCAB * ROWS;

const IN: BufferIxWire = BufferIxWire(0);
const OUT: BufferIxWire = BufferIxWire(1);
const FOUND: BufferIxWire = BufferIxWire(2);

/// What a contract names by number: the operator, the formats of floats and of table words, the
/// parameter that counts the rows, and where it runs.
struct Numbers {
    op: u64,
    f32: u64,
    u32: u64,
    rows: ParamIxWire,
    at: (u64, u64),
}

/// Number `e` of row `t` of buffer `b`, for `rows` rows.
fn rows_of(b: BufferIxWire, rows: LinearWire, n: &Numbers) -> ViewWire {
    let offset = linear(
        0,
        vec![(4 * VOCAB as i64, VarWire::Dim(0)), (4, VarWire::Dim(2))],
    );
    let cell = || CellWire {
        buffer: b,
        offset: affine(offset.clone(), vec![]),
        width: 4,
    };
    ViewWire {
        rank: 3,
        bounds: vec![rows, linear(1, vec![]), linear(VOCAB as i64, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: n.f32,
        lane: linear(0, vec![]),
    }
}

/// The kernel's contract.
fn contract(n: &Numbers) -> ContractWire {
    let all = || linear(ROWS as i64, vec![]);
    let live = || linear(0, vec![(1, VarWire::Param(n.rows))]);
    let number = |x: i64| affine(linear(x, vec![]), vec![]);
    let found = |guards| ViewWire {
        rank: 1,
        bounds: vec![all()],
        guards,
        cells: vec![CellWire {
            buffer: FOUND,
            offset: affine(linear(0, vec![(4, VarWire::Dim(0))]), vec![]),
            width: 4,
        }],
        write_units: vec![],
        codec: n.u32,
        lane: linear(0, vec![]),
    };
    let facts = || -> Vec<AssertWire> {
        [(0, 1), (MOST, -1)]
            .map(|(constant, sign)| AssertWire::AllHold {
                rank: 1,
                bounds: vec![all()],
                guards: vec![],
                conclusion: affine(linear(constant, vec![]), vec![(sign, word(FOUND, 0, 0))]),
            })
            .into()
    };
    let launch = |buffers: &[BufferIxWire]| LaunchWire {
        kernel: 0,
        rank: n.at.0,
        device: n.at.1,
        // The code of the look-up, which the device has. No test runs it here: the start refuses.
        digest: Kernel::Lookup.digest().to_vec(),
        grid: vec![number(ROWS as i64), number(1), number(1)],
        block: vec![number(1), number(1), number(1)],
        peer: None,
        comm: None,
        args: buffers
            .iter()
            .map(|b| ArgWire::Ptr {
                buffer: *b,
                offset: number(0),
            })
            .collect(),
    };
    let by_a_word = vec![affine(linear(0, vec![]), vec![(1, word(FOUND, 0, 0))])];
    ContractWire {
        events: vec![
            EventWire {
                launches: vec![launch(&[FOUND])],
                preds: vec![],
                reads: vec![found(vec![])],
                writes: vec![],
                int_pre: vec![],
                int_post: facts(),
            },
            EventWire {
                launches: vec![launch(&[IN, OUT, FOUND])],
                preds: vec![0],
                reads: vec![rows_of(IN, all(), n), found(by_a_word)],
                writes: vec![rows_of(OUT, all(), n)],
                int_pre: facts(),
                int_post: vec![],
            },
        ],
        items: affine(live(), vec![]),
        inputs: vec![PortWire {
            view: ViewWire {
                write_units: vec![],
                ..rows_of(IN, live(), n)
            },
            members: number(1),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![BodyNodeWire {
            op: n.op,
            args: vec![OperandWire::Input(0)],
            len: number(VOCAB as i64),
        }],
        outputs: vec![OutputWire {
            view: rows_of(OUT, live(), n),
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        }],
    }
}

/// The contract for what a plan needs.
fn built(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let asked = need.ops.first().ok_or("the need has no operator")?;
    let codec = |id| need.codec(id, &[]).ok_or("a number format");
    let n = Numbers {
        op: asked.op,
        f32: codec("coral/f32")?,
        u32: codec("coral/u32")?,
        rows: need
            .param("rows")
            .ok_or("the plan does not count its rows")?,
        at: (need.rank, need.device),
    };
    let codecs: Vec<u64> = FORMATS
        .iter()
        .map(|(id, _)| codec(id))
        .collect::<Result<_, _>>()?;
    let plain = |l: LinearWire| affine(l, vec![]);
    let (group, index) = (
        || plain(linear(-2, vec![])),
        || plain(linear(0, vec![(1, VarWire::Dim(0))])),
    );
    let target = |node: &_| TargetWire {
        node: Clone::clone(node),
        group: group(),
        index: index(),
        element: plain(linear(0, vec![(1, VarWire::Dim(2))])),
        pin: None,
    };
    let role = |(b, (role, bytes, scratch)): (u64, (&str, u64, bool))| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: role.to_string(),
        bytes: Some(bytes),
        scratch,
        rank: None,
        persistent: false,
    };
    let roles = [
        ("in", ROW_BYTES, false),
        ("out", ROW_BYTES, false),
        ("found", 4 * ROWS, true),
    ];
    Ok(BuiltWire {
        contract: contract(&n),
        run_first: None,
        binding: BindingWire {
            body_nodes: vec![asked.node.clone()],
            item_group: group(),
            item_index: index(),
            inputs: asked.inputs.iter().map(target).collect(),
            outputs: vec![target(&asked.node)],
        },
        buffers: (0..).zip(roles).map(role).collect(),
        origin: Some(DeclarationOriginWire {
            name: NAME.to_string(),
            variant: 0,
            sizes: vec![VOCAB as i64, ROWS as i64],
            places: (0..3)
                .map(|b| OriginPlaceWire {
                    buffer: BufferIxWire(b),
                    offset: linear(0, vec![]),
                })
                .collect(),
            params: vec![n.rows],
            ops: vec![asked.op],
            codecs: (0..).zip(codecs).collect(),
            rank_devices: vec![n.at],
            states_values: true,
            for_value: vec![],
        }),
    })
}

/// Puts the kernel beside those of `all`.
pub fn add_to(all: &mut KernelCatalogWire) {
    let mut covers = all.entries[0].covers.clone();
    covers.ops[0] = OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: SLICE.to_string(),
        words: vec![WordRuleWire::Any; WORDS.len()],
        len: WordRuleWire::Any,
    };
    all.entries.push(KernelEntryWire {
        id: NAME.to_string(),
        covers,
        build: KernelBuild::Whole(built),
    });
}

/// What the kernel is declared to do.
pub fn declared(row: u64, args: &[i64]) -> Option<DeclaredKernel> {
    // The look-up's declaration has the same formats and the same parameter.
    let mut d = Declared::declared(Kernel::Lookup.name(), row, args)?;
    d.contract = contract_of(contract(&Numbers {
        op: 0,
        f32: 0,
        u32: 3,
        rows: ParamIxWire(0),
        at: (0, 0),
    }));
    d.ops = vec![DeclaredOp {
        id: SLICE.to_string(),
        words: WORDS.map(Some).into(),
    }];
    let role = |bytes, scratch| RoleData {
        bytes: Some(bytes),
        rank: 0,
        align: 1,
        scratch,
    };
    d.roles = vec![
        role(ROW_BYTES, false),
        role(ROW_BYTES, false),
        role(4 * ROWS, true),
    ];
    Some(d)
}

/// What a session is opened from, with the slice before the attention and its scratch memory where
/// the plan builder lays it.
pub fn opens_apart() -> Opens {
    let model = with_pages::model_with(|g, query| {
        let op = g.op_index(SLICE, &WORDS, Kind::Continuous)?;
        g.node(op, &[(query, Reach::Now)], VOCAB)
    });
    opens_for(model, &catalog(BY_ANOTHER_NUMBER), with_pages::checkpoint())
}

/// The same, and the slice's scratch memory is laid on the plugin's table on the device. `whole`:
/// as a buffer of all the block's copy; else of the one tile on which the table begins.
pub fn opens(whole: bool) -> Opens {
    let mut opens = opens_apart();
    let laid = lay_on_the_table(&mut opens.open, whole);
    assert!(laid > 0, "no plan has both kernels");
    opens
}

/// The buffer and the first byte that an argument points to.
fn pointer(a: &ArgWire) -> (usize, i64) {
    match a {
        ArgWire::Ptr { buffer, offset } => (buffer.0 as usize, offset.linear.constant),
        _ => panic!("an argument that is no pointer"),
    }
}

/// Lays the slice's scratch memory on the table in each plan that has both. How many plans that
/// are.
fn lay_on_the_table(o: &mut OpenConfig, whole: bool) -> usize {
    let mut laid = 0;
    for q in 0..o.plan.plans.len() {
        let of = |name: &str| {
            let units = o.plan.plans[q].units.iter();
            let named = |c: &usize| {
                let origin = o.declaration_origins[*c].as_ref();
                origin.is_some_and(|x| x.name == name)
            };
            units.map(|u| u.contract.0 as usize).find(named)
        };
        let (Some(slice), Some(attention)) = (of(NAME), of(PageKernel::Attend.name())) else {
            continue;
        };
        let args = |c: usize, e: usize| &o.plan.contracts[c].events[e].launches[0].args;
        let (table, at) = pointer(args(attention, 0).last().expect("the table"));
        let (scratch, was) = pointer(&args(slice, 0)[0]);
        let frame = &mut o.plan.plans[q].frame;
        let mut place = frame.buffers[table].clone();
        let (mut tile, mut begins) = (place.first as usize, 0);
        let sizes = &frame.allocs[place.alloc as usize].tiles;
        while !whole && begins + sizes[tile].constant <= at {
            begins += sizes[tile].constant;
            tile += 1;
        }
        if !whole {
            (place.first, place.count) = (tile as u64, 1);
        }
        frame.buffers[scratch] = place;
        move_scratch(
            &mut o.plan.contracts[slice],
            scratch as u64,
            at - begins - was,
        );
        let origin = o.declaration_origins[slice].as_mut().expect("its origin");
        for p in origin.places.iter_mut() {
            if p.buffer.0 == scratch as u64 {
                p.offset.constant += at - begins - was;
            }
        }
        laid += 1;
    }
    laid
}

/// Moves each place of buffer `b` in the contract by `more` bytes.
fn move_scratch(k: &mut ContractWire, b: u64, more: i64) {
    let term = |a: &mut AffineWire| {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| w.buffer.0 == b) {
            w.index.constant += more / 4;
        }
    };
    for e in &mut k.events {
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { buffer, offset } = a {
                offset.linear.constant += if buffer.0 == b { more } else { 0 };
            }
        }
        for v in &mut e.reads {
            v.guards.iter_mut().for_each(term);
            for c in v.cells.iter_mut().filter(|c| c.buffer.0 == b) {
                c.offset.linear.constant += more;
            }
        }
        for f in e.int_pre.iter_mut().chain(&mut e.int_post) {
            if let AssertWire::AllHold { conclusion, .. } = f {
                term(conclusion);
            }
        }
    }
}
