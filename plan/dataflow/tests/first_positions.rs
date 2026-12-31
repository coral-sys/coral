//! **From which row on a proposing plan reads what earlier records left** (`first_positions_of`),
//! and from which table it looks up its tokens (`token_tables_of`): on a deployment of two plans
//! that is as small as it can be. Plan 0 is a serving plan that looks a token up. Plan 1 only
//! proposes: a copy fills its table block, one kernel stores its rows by their slots, one reads the
//! rows of the request's pages.
//!
//! Planted here: a read without the guard, one bounded by the lengths in place of the first rows,
//! one pass of three without it, a launch that is not given the table, a kernel that writes the
//! table, a read of rows by another shape than they were stored in, one that goes on behind the
//! rows, and a token from another table.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::first_fills::{first_pass_fills_x, Unstored};
use coral_plan_dataflow::first_positions::{
    first_positions_of, host_reads_of, FirstTable, NoFirstPosition,
};
use coral_plan_dataflow::proposals::proposes_x;
use coral_plan_dataflow::token_tables::{
    first_pass_held_x, kept_before_tokens_x, token_tables_of, TokensUnclear,
};
use coral_spec::model::value::WordKindData;

/// The buffers of either plan, each an allocation of its own, by the same number.
const POOL: u64 = 0;
const PAGES: u64 = 1;
const BLOCK: u64 = 2;
const HOST_BLOCK: u64 = 3;
const SCRATCH: u64 = 4;
const EMBEDDING: u64 = 5;
/// A second buffer of cached positions, as a network of two layers has.
const POOL_2: u64 = 6;
/// The record's block on a second GPU.
const BLOCK_2: u64 = 7;
const BUFFERS: u64 = 8;

/// The device row of the GPU; row 0 is the host.
const GPU: u64 = 1;
/// Rows of a page, its bytes, and those of a row's keys, which have the first half of a page; the
/// values have the second.
const PLACES: i64 = 4;
const PAGE: i64 = 128;
const ROW: i64 = 16;
/// Entries of a row of the page table, its rows, and the token rows of a pass.
const WIDTH: i64 = 8;
const REQUESTS: i64 = 3;
const ROWS: i64 = 6;

/// Where the tables of a pass stand in the block, in words, from its first word on: the lengths,
/// the slots, the first rows and the tokens; and how many words a pass has.
const LENS: i64 = 0;
const SLOTS: i64 = 3;
const FIRST: i64 = 9;
const TOKENS: i64 = 12;
const POSITIONS: i64 = 18;
const EACH: i64 = 24;

fn lin(c: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn aff(c: i64, terms: &[(i64, u64)], words: Vec<(i64, WordData)>) -> AffineData {
    AffineData {
        linear: lin(c, terms),
        words,
    }
}

fn word(b: u64, c: i64, terms: &[(i64, u64)]) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(c, terms),
        kind: WordKindData::I32,
    }
}

fn view(bounds: &[i64], guards: Vec<AffineData>, cell: CellData) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|n| lin(*n, &[])).collect(),
        guards,
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// `n` numbers of `width` bytes from byte `at` of buffer `b` on.
fn plain(b: u64, at: i64, n: i64, width: i64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(b),
        offset: aff(at, &[(width, 0)], vec![]),
        width: width as u64,
    };
    view(&[n], vec![], cell)
}

/// The rows that a pass stores, from byte `lo` of a page on: row `t` goes to the page and the row
/// that its slot names. Coordinates: the row `t`, the number in it, the page, the row in the page.
fn stored(slots: i64, lo: i64) -> ViewData {
    piece(slots, lo, ROW, (ROW / 2, 2))
}

/// The same of any piece of a row: `n.0` numbers of `n.1` bytes from byte `lo` of row 0 on, the
/// rows `row` bytes apart.
fn piece(slots: i64, lo: i64, row: i64, n: (i64, i64)) -> ViewData {
    let slot = || word(BLOCK, slots, &[(1, 0)]);
    let guards = vec![
        aff(0, &[], vec![(1, slot())]),
        aff(0, &[(PLACES, 2), (1, 3)], vec![(-1, slot())]),
        aff(0, &[(-PLACES, 2), (-1, 3)], vec![(1, slot())]),
    ];
    let cell = CellData {
        buffer: BufferIx(POOL),
        offset: aff(lo, &[(n.1, 1), (PAGE, 2), (row, 3)], vec![]),
        width: n.1 as u64,
    };
    view(&[ROWS, n.0, 16, PLACES], guards, cell)
}

/// The rows that a pass reads. Coordinates: the place `j`, the number in the row, the request, the
/// page and the row in it; `lens` and `first` are where those tables start, `first` none where
/// nothing bounds the read from below.
fn read(lens: i64, first: Option<i64>, lo: i64) -> ViewData {
    read_row(lens, first, lo, ROW)
}

/// The same of rows of `row` bytes.
fn read_row(lens: i64, first: Option<i64>, lo: i64, row: i64) -> ViewData {
    let mut guards = vec![
        aff(0, &[(1, 0), (-PLACES, 3), (-1, 4)], vec![]),
        aff(0, &[(-1, 0), (PLACES, 3), (1, 4)], vec![]),
        aff(-1, &[(-1, 0)], vec![(1, word(BLOCK, lens, &[(1, 2)]))]),
    ];
    guards.extend(first.map(|f| aff(0, &[(1, 0)], vec![(-1, word(BLOCK, f, &[(1, 2)]))])));
    let page = (PAGE, word(PAGES, 0, &[(WIDTH, 2), (1, 3)]));
    let cell = CellData {
        buffer: BufferIx(POOL),
        offset: aff(lo, &[(2, 1), (row, 4)], vec![page]),
        width: 2,
    };
    view(
        &[PLACES * WIDTH, row / 2, REQUESTS, WIDTH, PLACES],
        guards,
        cell,
    )
}

/// A pointer to word `at` of buffer `b`.
fn to(b: u64, at: i64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(b),
        offset: aff(4 * at, &[], vec![]),
    }
}

fn launch(peer: Option<u64>, args: Vec<ArgData>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device: GPU,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args,
        comm: None,
    }
}

fn event(l: LaunchData, reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    EventData {
        launches: vec![l],
        preds: vec![],
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

fn contract(e: EventData) -> ContractData {
    ContractData {
        events: vec![e],
        items: aff(1, &[], vec![]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// The record's upload: the words of `passes` passes.
fn upload(passes: i64) -> ContractData {
    let n = passes * EACH;
    contract(event(
        launch(Some(0), vec![]),
        vec![plain(HOST_BLOCK, 0, n, 4)],
        vec![plain(BLOCK, 0, n, 4)],
    ))
}

/// The lookup of the tokens at word `tokens` of the block, with nothing else of the block read but
/// `more`.
fn looks_up(tokens: i64, more: Option<i64>) -> ContractData {
    let mut reads = vec![
        plain(BLOCK, 4 * tokens, ROWS, 4),
        plain(EMBEDDING, 0, 64, 2),
    ];
    reads.extend(more.map(|at| plain(BLOCK, 4 * at, ROWS, 4)));
    contract(event(
        launch(None, vec![]),
        reads,
        vec![plain(SCRATCH, 0, ROWS, 2)],
    ))
}

/// The kernel that stores the keys and the values.
fn stores(of: i64) -> ContractData {
    let writes = vec![stored(of + SLOTS, 0), stored(of + SLOTS, PAGE / 2)];
    let mut e = event(
        launch(None, vec![to(POOL, 0)]),
        vec![plain(SCRATCH, 0, ROWS, 2)],
        writes,
    );
    e.int_pre = vec![older_rows(of + LENS)];
    contract(e)
}

/// What a cache write states of the rows that were there: they end by the lengths at word `lens`.
/// The rest of the fact is left out.
fn older_rows(lens: i64) -> AssertData {
    let family = |guards| FamilyData {
        rank: 1,
        bounds: vec![lin(1, &[])],
        guards,
        value: aff(0, &[], vec![]),
    };
    let end = aff(-1, &[], vec![(1, word(BLOCK, lens, &[(1, 0)]))]);
    AssertData::Apart {
        left: family(vec![]),
        right: family(vec![end]),
    }
}

/// The attention: it reads both by one table of first rows, which its launch is given beside the
/// page table and the lengths.
fn attends(of: i64, first: Option<i64>) -> ContractData {
    let reads = vec![read(of + LENS, first, 0), read(of + LENS, first, PAGE / 2)];
    let mut args = vec![to(POOL, 0), to(PAGES, 0), to(BLOCK, of + LENS)];
    args.push(first.map_or(ArgData::Null, |f| to(BLOCK, f)));
    contract(event(
        launch(None, args),
        reads,
        vec![plain(SCRATCH, 64, ROWS, 2)],
    ))
}

fn unit(k: u64) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: aff(0, &[], vec![]),
        item_index: aff(0, &[], vec![]),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(k),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

fn plan(units: Vec<UnitData>) -> PlanData {
    let alloc = |b| AllocData {
        device: if b == HOST_BLOCK { 0 } else { GPU },
        tiles: vec![lin(4096, &[])],
    };
    PlanData {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: (0..BUFFERS).map(alloc).collect(),
            buffers: (0..BUFFERS)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }
}

/// The serving plan's unit: node 2 of the graph is computed of the token's leaf 0 and the weight 1.
fn embeds() -> (ContractData, UnitData) {
    let port = |b| PortData {
        view: plain(b, 0, 4, 2),
        members: aff(1, &[], vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let node = |n| NodeIdData {
        base: NodeIx(n),
        sub: 0,
    };
    let none = || aff(0, &[], vec![]);
    let of = |n| TargetData {
        node: node(n),
        group: none(),
        index: none(),
        element: none(),
        pin: None,
    };
    let mut k = contract(event(
        launch(None, vec![]),
        vec![plain(EMBEDDING, 0, 64, 2)],
        vec![plain(SCRATCH, 0, 4, 2)],
    ));
    k.inputs = vec![port(BLOCK), port(EMBEDDING)];
    k.body = vec![BodyNodeData {
        op: 2,
        args: vec![OperandData::Input(0), OperandData::Input(1)],
        len: aff(1, &[], vec![]),
    }];
    let mut u = unit(0);
    u.binding.inputs = vec![of(0), of(1)];
    u.binding.body_nodes = vec![node(2)];
    (k, u)
}

/// The two plans; the proposing one runs `own` in this order.
fn deployment(own: Vec<ContractData>) -> DeploymentData {
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let (k, u) = embeds();
    let units = (1..).zip(&own).map(|(n, _)| unit(n)).collect();
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host),
            device(DeviceKindData::Device {
                backend: "cpu".into(),
            }),
        ],
        reference_graph: GraphData {
            nodes: (0..3).map(|op| NodeData { op, inputs: vec![] }).collect(),
            kinds: vec![
                OpKindData::ClientInput,
                OpKindData::Weight,
                OpKindData::Continuous,
            ],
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
        contracts: std::iter::once(k).chain(own).collect(),
        plans: vec![plan(vec![u]), plan(units)],
    }
}

/// The units of `passes` passes, each with its own tables.
fn passes(passes: i64) -> Vec<ContractData> {
    let of = |x: i64| {
        [
            looks_up(x * EACH + TOKENS, None),
            stores(x * EACH),
            attends(x * EACH, Some(x * EACH + FIRST)),
        ]
    };
    std::iter::once(upload(passes))
        .chain((0..passes).flat_map(of))
        .collect()
}

fn asked(own: Vec<ContractData>) -> Result<Vec<FirstTable>, NoFirstPosition> {
    let d = deployment(own);
    assert!(proposes_x(&d, 1, &mut 0) && !proposes_x(&d, 0, &mut 0));
    first_positions_of(&d, 1, &mut 0).map(|k| {
        assert_eq!(k.aside, 0);
        k.first
    })
}

/// The table of pass `x`.
fn table(x: i64) -> FirstTable {
    let lens = TableAt {
        buf: BLOCK,
        at: x * EACH + LENS,
    };
    FirstTable {
        at: TableAt {
            buf: BLOCK,
            at: x * EACH + FIRST,
        },
        rows: REQUESTS,
        pages: BufferIx(PAGES),
        width: WIDTH,
        ends: lens,
        stored: lens,
    }
}

/// Refused at the attention of pass `x`, at its first read.
fn at_attention(x: usize) -> Result<Vec<FirstTable>, NoFirstPosition> {
    Err(NoFirstPosition {
        unit: 3 + 3 * x,
        event: 0,
        read: 0,
    })
}

#[test]
fn each_pass_reads_from_the_first_row_that_its_own_table_has() {
    assert_eq!(asked(passes(1)), Ok(vec![table(0)]));
    assert_eq!(asked(passes(3)), Ok(vec![table(0), table(1), table(2)]));
}

/// **A pass that stores nothing reads what the pass in front of it stored**, by lengths of its own:
/// the plan names those of the pass in front, and each record's block is held against them.
/// **Planted**: such a pass in front of the first one that stores, whose rows are not there yet.
#[test]
fn a_pass_that_stores_nothing_names_the_pass_in_front_of_it() {
    let mut own = passes(2);
    own[5] = looks_up(EACH + TOKENS, None);
    let reads_only = FirstTable {
        stored: table(0).ends,
        ..table(1)
    };
    assert_eq!(asked(own), Ok(vec![table(0), reads_only]));
    let own = vec![
        upload(2),
        looks_up(EACH + TOKENS, None),
        attends(EACH, Some(EACH + FIRST)),
        stores(0),
        attends(0, Some(FIRST)),
    ];
    assert_eq!(
        asked(own),
        Err(NoFirstPosition {
            unit: 2,
            event: 0,
            read: 0
        })
    );
}

/// A plan that keeps no rows has no such read: what a unit leaves for a later one of the same
/// record needs no table.
#[test]
fn a_plan_that_keeps_nothing_needs_no_table() {
    assert_eq!(asked(vec![upload(1), looks_up(TOKENS, None)]), Ok(vec![]));
}

/// **Planted**: a plan whose kernel is told no first row; and one whose kernel is told the lengths
/// in its place, which are the end of a request's rows and no beginning.
#[test]
fn a_read_without_a_first_row_is_refused() {
    let with = |k: ContractData| vec![upload(1), looks_up(TOKENS, None), stores(0), k];
    assert_eq!(asked(with(attends(0, None))), at_attention(0));
    assert_eq!(asked(with(attends(0, Some(LENS)))), at_attention(0));
}

/// **Planted**: the second of three passes has none.
#[test]
fn one_pass_of_three_without_a_first_row_is_refused() {
    let mut own = passes(3);
    own[6] = attends(EACH, None);
    assert_eq!(asked(own), at_attention(1));
}

/// The guard says so, and the kernel is not given the table: it would read all the same.
#[test]
fn a_launch_that_is_not_given_the_table_is_refused() {
    let mut own = passes(1);
    own[3].events[0].launches[0].args[3] = ArgData::Null;
    assert_eq!(asked(own), at_attention(0));
    let mut own = passes(1);
    own[3].events[0].launches[0].args[3] = to(BLOCK, FIRST + 1);
    assert_eq!(asked(own), at_attention(0));
}

/// A kernel that writes into the block could put another number there.
#[test]
fn a_table_that_a_kernel_writes_is_refused() {
    let mut own = passes(1);
    own[1].events[0].writes.push(plain(BLOCK, 4 * FIRST, 1, 4));
    assert_eq!(asked(own), at_attention(0));
}

/// The guard of another request's first row, and one that is a row short: `first[r] <= j + 1`.
#[test]
fn a_guard_that_lets_an_earlier_row_through_is_refused() {
    type Change = fn(&mut AffineData);
    let changes: [(&str, Change); 3] = [
        ("one row less", |g| g.linear.constant += 1),
        ("the next request's", |g| {
            g.words[0].1.index.terms[0].1 = VarData::Dim(3)
        }),
        ("the other way round", |g| g.words[0].0 = 1),
    ];
    for (what, change) in changes {
        let mut own = passes(1);
        change(
            own[3].events[0].reads[0]
                .guards
                .last_mut()
                .expect("the guard"),
        );
        assert_eq!(asked(own), at_attention(0), "{what}");
    }
}

/// **Where the read ends**: without a guard by the lengths it goes on to the end of the page list;
/// with one that lets a row more through it reads what the page's last user left there; and a pass
/// that reads by the lengths of a later one finds rows that this one has not written yet.
#[test]
fn a_read_that_goes_on_behind_the_rows_is_refused() {
    let mut own = passes(1);
    own[3].events[0].reads[0].guards.remove(2);
    assert_eq!(asked(own), at_attention(0));
    let mut own = passes(1);
    own[3].events[0].reads[0].guards[2].linear.constant += 1;
    assert_eq!(asked(own), at_attention(0));
    let mut own = passes(3);
    own[3].events[0]
        .reads
        .iter_mut()
        .for_each(|v| v.guards[2].words[0].1.index.constant = EACH + LENS);
    assert_eq!(asked(own), at_attention(0));
    // A later pass by the lengths of the first one leaves out rows, and reads none of another.
    let mut own = passes(2);
    own[6].events[0]
        .reads
        .iter_mut()
        .for_each(|v| v.guards[2].words[0].1.index.constant = LENS);
    assert!(asked(own).is_ok());
}

/// **The rows' shape is that of who stores them**: a read that takes rows of half the bytes would
/// count them otherwise.
#[test]
fn rows_of_another_shape_than_they_were_stored_in_are_refused() {
    let mut own = passes(1);
    let v = &mut own[3].events[0].reads[0];
    v.cells[0].offset.linear.terms[1].0 = ROW / 2;
    v.bounds[1] = lin(ROW / 4, &[]);
    assert_eq!(asked(own), at_attention(0));
}

/// Rows that an earlier record left are told by who stores there, also where no word says it: a
/// read in front of every write of the plan's own.
#[test]
fn a_read_in_front_of_the_plans_own_write_is_refused() {
    let own = || vec![upload(1), looks_up(TOKENS, None)];
    let reads = contract(event(
        launch(None, vec![]),
        vec![plain(SCRATCH, 0, ROWS, 2)],
        vec![],
    ));
    let mut late = own();
    late.push(reads.clone());
    assert_eq!(asked(late), Ok(vec![]));
    let mut early = own();
    early.insert(1, reads);
    assert_eq!(
        asked(early),
        Err(NoFirstPosition {
            unit: 1,
            event: 0,
            read: 0
        })
    );
}

/// The tokens' table of each pass, that of the first pass first.
#[test]
fn the_tables_of_tokens_are_those_beside_the_models_own_rows() {
    let at = |x: i64| TableAt {
        buf: BLOCK,
        at: x * EACH + TOKENS,
    };
    let found = |own| token_tables_of(&deployment(own), 1, NodeIx(0), &mut 0);
    assert_eq!(found(passes(1)), Ok(vec![at(0)]));
    assert_eq!(found(passes(3)), Ok(vec![at(0), at(1), at(2)]));
    // A plan that looks nothing up has none, and neither has one whose rule gives no token by that
    // leaf.
    assert_eq!(found(vec![upload(1), stores(0)]), Ok(vec![]));
    assert_eq!(
        token_tables_of(&deployment(passes(1)), 1, NodeIx(2), &mut 0),
        Ok(vec![])
    );
}

/// **Planted**: the lookup reads the positions too, so nobody can tell which of the two it looks
/// up.
#[test]
fn a_lookup_that_could_take_its_tokens_from_two_tables_is_refused() {
    let own = vec![upload(1), looks_up(TOKENS, Some(POSITIONS))];
    assert_eq!(
        token_tables_of(&deployment(own), 1, NodeIx(0), &mut 0),
        Err(TokensUnclear { unit: 1, event: 0 })
    );
}

/// **The first table is that of the first pass**, whose rows stay. A further pass may take its
/// tokens on the card; one in the block behind a first pass that took them there leaves nobody to
/// hold what the first one kept.
#[test]
fn a_first_pass_with_tokens_on_the_card_is_refused_before_one_in_the_block() {
    let on_the_card = || {
        let reads = vec![plain(SCRATCH, 0, ROWS, 4), plain(EMBEDDING, 0, 64, 2)];
        contract(event(
            launch(None, vec![]),
            reads,
            vec![plain(SCRATCH, 64, ROWS, 2)],
        ))
    };
    let found = |own| token_tables_of(&deployment(own), 1, NodeIx(0), &mut 0);
    let table = TableAt {
        buf: BLOCK,
        at: TOKENS,
    };
    assert_eq!(
        found(vec![upload(1), looks_up(TOKENS, None), on_the_card()]),
        Ok(vec![table])
    );
    assert_eq!(
        found(vec![upload(1), on_the_card(), looks_up(TOKENS, None)]),
        Err(TokensUnclear { unit: 2, event: 0 })
    );
    // On the card alone, or in a table of rows of its own: no table is told. The writer of the
    // block refuses such a plan where it keeps rows.
    assert_eq!(found(vec![upload(1), on_the_card()]), Ok(vec![]));
    let mut own = looks_up(TOKENS, None);
    own.events[0].reads[1] = plain(PAGES, 0, 64, 2);
    assert_eq!(found(vec![upload(1), own]), Ok(vec![]));
}

/// **A page that is nobody's**: a kernel that loads one fixed row of the first page, whatever its
/// list says, asks that the store sets that page aside, and is told no first row for it.
/// **Planted**: a load that ends a byte behind the page, and one of page 1, are refused; that the
/// store has set none aside is told by the start (coral-runtime-execution, `check_passes_aside`).
#[test]
fn a_load_of_the_first_page_asks_that_it_is_set_aside() {
    let with = |at: i64, width: i64| {
        let mut own = passes(1);
        own[3].events[0].reads.push(plain(POOL, at, 1, width));
        first_positions_of(&deployment(own), 1, &mut 0).map(|k| (k.first, k.aside))
    };
    let taken = Ok((vec![table(0)], 1));
    assert_eq!(with(0, 8), taken);
    assert_eq!(with(PAGE - 8, 8), taken, "the last bytes of page 0");
    let refused = Err(NoFirstPosition {
        unit: 3,
        event: 0,
        read: 2,
    });
    assert_eq!(with(PAGE - 7, 8), refused, "a byte past it");
    assert_eq!(with(PAGE, 8), refused, "page 1");
    // A place that a word says is no fixed one, whatever the word is.
    let mut own = passes(1);
    let mut named = plain(POOL, 0, 1, 8);
    named.cells[0]
        .offset
        .words
        .push((PAGE, word(PAGES, 0, &[])));
    own[3].events[0].reads.push(named);
    assert_eq!(
        asked(own),
        Err(NoFirstPosition {
            unit: 3,
            event: 0,
            read: 2
        })
    );
}

/// **Rows that rest on no token of the record**: a first pass that makes what it keeps of the
/// model's own rows writes it before anything is looked up, and the block of guesses behind it
/// takes its tokens on the card. **Planted**: the block's lookup in front of that write, and in
/// front of its last part alone.
#[test]
fn rows_kept_before_any_token_is_looked_up_need_no_table_of_tokens() {
    let on_the_card = || {
        let reads = vec![plain(SCRATCH, 0, ROWS, 4), plain(EMBEDDING, 0, 64, 2)];
        contract(event(
            launch(None, vec![]),
            reads,
            vec![plain(SCRATCH, 64, ROWS, 2)],
        ))
    };
    let first = TableAt {
        buf: BLOCK,
        at: LENS,
    };
    let before = |own| kept_before_tokens_x(&deployment(own), 1, NodeIx(0), &[first], &mut 0);
    let block = || {
        vec![
            on_the_card(),
            stores(EACH),
            attends(EACH, Some(EACH + FIRST)),
        ]
    };
    assert!(before([vec![upload(2), stores(0)], block()].concat()));
    assert!(!before(vec![
        upload(2),
        on_the_card(),
        stores(0),
        stores(EACH)
    ]));
    assert!(!before(vec![
        upload(2),
        stores(0),
        on_the_card(),
        stores(0),
        stores(EACH)
    ]));
    // The kernel that stores the rows writes a scratch beside them, as V4's does, and others that
    // go by no lengths write there too, in front of it and behind.
    let with_scratch = |pass| {
        let mut k = stores(pass);
        k.events[0].writes.push(plain(SCRATCH, 0, ROWS, 2));
        k
    };
    let fills = || {
        contract(event(
            launch(None, vec![]),
            vec![],
            vec![plain(SCRATCH, 0, ROWS, 2)],
        ))
    };
    let beside = |front| {
        [
            vec![upload(2)],
            front,
            vec![with_scratch(0), fills(), on_the_card(), with_scratch(EACH)],
        ]
    };
    assert!(before(beside(vec![fills()]).concat()));
    assert!(!before(beside(vec![on_the_card()]).concat()));
    // No plan of the deployment is seen to look a token up: a network with a table of rows of its
    // own would do it unseen.
    assert!(!before(vec![upload(2), stores(0), stores(EACH)]));
    // A write into the cached positions that says of no pass whose it is.
    let mut nameless = stores(EACH);
    nameless.events[0].int_pre.clear();
    assert!(!before(vec![upload(2), stores(0), on_the_card(), nameless]));
}

/// A plan of the first pass alone looks nothing up. It is taken beside one that does, as the server
/// has them: a record behind which nobody wants a proposed token.
#[test]
fn a_plan_of_the_first_pass_alone_stands_beside_one_that_looks_tokens_up() {
    let reads = vec![plain(SCRATCH, 0, ROWS, 4), plain(EMBEDDING, 0, 64, 2)];
    let on_the_card = contract(event(
        launch(None, vec![]),
        reads,
        vec![plain(SCRATCH, 64, ROWS, 2)],
    ));
    let mut d = deployment(vec![upload(1), stores(0), on_the_card]);
    d.plans.push(plan(vec![unit(1), unit(2)]));
    let first = TableAt {
        buf: BLOCK,
        at: LENS,
    };
    assert!((1..3)
        .all(|q| proposes_x(&d, q, &mut 0)
            && kept_before_tokens_x(&d, q, NodeIx(0), &[first], &mut 0)));
}

/// **The first pass stores rows wherever some proposing plan keeps any**: its rows count for all of
/// them. **Planted**: a first pass that leaves a second buffer to a later one; one that stores the
/// keys alone; and the same of another plan of the deployment, whose record a later one reads
/// behind.
#[test]
fn a_first_pass_that_leaves_out_kept_rows_is_refused() {
    let first = TableAt {
        buf: BLOCK,
        at: LENS,
    };
    let asked = |d: &DeploymentData, q| first_pass_fills_x(d, q, &[first], &mut 0);
    let of = |own| asked(&deployment(own), 1);
    // It names the write that the first pass has nothing alike for.
    let lacks = |plan, unit, write| {
        Err(Unstored {
            plan,
            write: Some((unit, 0, write)),
        })
    };
    let beside = |pass: i64| {
        let mut k = stores(pass);
        k.events[0].writes.iter_mut().for_each(|v| {
            v.cells[0].buffer = BufferIx(POOL_2);
            v.write_units[0].buffer = BufferIx(POOL_2);
        });
        k
    };
    assert_eq!(of(vec![upload(1), stores(0)]), Ok(()));
    assert_eq!(
        of(vec![
            upload(2),
            stores(0),
            beside(0),
            stores(EACH),
            beside(EACH)
        ]),
        Ok(())
    );
    // A later pass need not write them all: its rows do not count.
    assert_eq!(
        of(vec![upload(2), stores(0), beside(0), stores(EACH)]),
        Ok(())
    );
    assert_eq!(
        of(vec![upload(2), stores(0), stores(EACH), beside(EACH)]),
        lacks(1, 3, 0)
    );
    let mut keys = stores(0);
    keys.events[0].writes.pop();
    assert_eq!(of(vec![upload(2), keys, stores(EACH)]), lacks(1, 2, 1));
    // Two plans: the second stores into one of the two buffers of the first.
    let mut d = deployment(vec![upload(1), stores(0), beside(0)]);
    d.plans.push(plan(vec![unit(1), unit(2)]));
    assert!(proposes_x(&d, 2, &mut 0));
    assert_eq!((asked(&d, 1), asked(&d, 2)), (Ok(()), lacks(1, 2, 0)));
}

/// The words of a record arrive in host memory, and a unit reads them before any unit wrote there.
/// **Two plans number their own allocations each in its way**: what is host memory in one is a
/// scratch of the GPU in the other. **Planted**: a plan that writes into that host memory, as one
/// that keeps rows there would.
#[test]
fn what_arrives_in_host_memory_is_no_row_of_an_earlier_record() {
    let mut d = deployment(vec![upload(1), looks_up(TOKENS, None)]);
    // A second plan has a scratch of the GPU under the number of the first one's host memory, and
    // writes there.
    let mut other = plan(vec![unit(3)]);
    other.frame.allocs[HOST_BLOCK as usize].device = GPU;
    d.contracts.push(contract(event(
        launch(None, vec![]),
        vec![],
        vec![plain(HOST_BLOCK, 0, ROWS, 2)],
    )));
    d.plans.push(other);
    let asked = |d: &DeploymentData| first_positions_of(d, 1, &mut 0).map(|k| k.first.len());
    assert!(proposes_x(&d, 2, &mut 0));
    assert_eq!(asked(&d), Ok(0));
    d.plans[2].frame.allocs[HOST_BLOCK as usize].device = 0;
    // The upload is the first that reads there.
    assert_eq!(
        asked(&d),
        Err(NoFirstPosition {
            unit: 0,
            event: 0,
            read: 0
        })
    );
}

/// Which host memory a plan reads that none of its units wrote before: the block's, which the start
/// then holds against the block's own parts.
#[test]
fn host_memory_that_a_plan_reads_unwritten_is_listed() {
    let asked = |own| host_reads_of(&deployment(own), 1, &mut 0);
    let quiet = || {
        contract(event(
            launch(None, vec![]),
            vec![plain(SCRATCH, 0, ROWS, 2)],
            vec![],
        ))
    };
    assert_eq!(
        asked(vec![upload(1), looks_up(TOKENS, None)]),
        Some(vec![HOST_BLOCK])
    );
    assert_eq!(asked(vec![quiet()]), Some(vec![]));
    // What a unit of its own wrote there before is not listed.
    let brings = contract(event(
        launch(Some(0), vec![]),
        vec![],
        vec![plain(HOST_BLOCK, 0, EACH, 4)],
    ));
    assert_eq!(asked(vec![brings, upload(1), quiet()]), Some(vec![]));
}

/// **A row that a kernel writes in four pieces**: codes and floats side by side in rows of 24
/// bytes, and behind all rows of the page 7 bytes of scales with one that fills them up, in rows
/// of 8. The attention reads the two true rows whole. **Planted**: a piece that ends one byte past
/// its row; and a first pass that leaves one of the four, or a byte of one, to a later one.
#[test]
fn a_row_in_four_pieces_is_read_as_one() {
    let behind = 24 * PLACES;
    let of = |pass: i64, ps: &[(i64, i64, i64)]| {
        let mut k = stores(pass);
        k.events[0].writes = ps
            .iter()
            .map(|(lo, row, n)| piece(pass + SLOTS, *lo, *row, (*n, 1)))
            .collect();
        k
    };
    let four = [(0, 24, 16), (16, 24, 8), (behind, 8, 7), (behind + 7, 8, 1)];
    let reads = |pass: i64| {
        let mut k = attends(pass, Some(pass + FIRST));
        k.events[0].reads = [(0, 24), (behind, 8)]
            .map(|(lo, r)| read_row(pass + LENS, Some(pass + FIRST), lo, r))
            .into();
        k
    };
    assert_eq!(
        asked(vec![
            upload(1),
            looks_up(TOKENS, None),
            of(0, &four),
            reads(0)
        ]),
        Ok(vec![table(0)])
    );
    // In whatever order the pieces come.
    let turned = [four[3], four[1], four[2], four[0]];
    assert_eq!(
        asked(vec![
            upload(1),
            looks_up(TOKENS, None),
            of(0, &turned),
            reads(0)
        ]),
        Ok(vec![table(0)])
    );
    let past = [four[0], (16, 24, 9), four[2], four[3]];
    assert_eq!(
        asked(vec![
            upload(1),
            looks_up(TOKENS, None),
            of(0, &past),
            reads(0)
        ]),
        Err(NoFirstPosition {
            unit: 3,
            event: 0,
            read: 0
        })
    );

    let fills = |first: &[(i64, i64, i64)]| {
        let d = deployment(vec![upload(2), of(0, first), of(EACH, &four)]);
        first_pass_fills_x(
            &d,
            1,
            &[TableAt {
                buf: BLOCK,
                at: LENS,
            }],
            &mut 0,
        )
    };
    assert_eq!((fills(&four), fills(&turned)), (Ok(()), Ok(())));
    (0..4).for_each(|left| {
        let some: Vec<_> = (0..4).filter(|x| *x != left).map(|x| four[x]).collect();
        assert_eq!(
            fills(&some),
            Err(Unstored {
                plan: 1,
                write: Some((2, 0, left))
            })
        );
    });
    // And one that writes a byte less of the floats.
    assert_eq!(
        fills(&[four[0], (16, 24, 7), four[2], four[3]]),
        Err(Unstored {
            plan: 1,
            write: Some((2, 0, 1))
        })
    );
    // One of as many bytes by its steps, but a guard keeps the number in the row below the token
    // row's: it writes less.
    let mut d = deployment(vec![upload(2), of(0, &four), of(EACH, &four)]);
    let first = TableAt {
        buf: BLOCK,
        at: LENS,
    };
    assert!(first_pass_fills_x(&d, 1, &[first], &mut 0).is_ok());
    // It does not even write all that its own steps say.
    let its_own = Unstored {
        plan: 1,
        write: Some((1, 0, 0)),
    };
    let guard = aff(0, &[(1, 0), (-1, 1)], vec![]);
    d.contracts[2].events[0].writes[0].guards.push(guard);
    assert_eq!(first_pass_fills_x(&d, 1, &[first], &mut 0), Err(its_own));
    // Or two of its steps go by one coordinate: only the diagonal of what a later pass writes by
    // two.
    let two = |d: &mut DeploymentData, k: usize, dim: u64| {
        let v = &mut d.contracts[k].events[0].writes[0];
        v.rank = 5;
        v.bounds = [ROWS, 2, 16, PLACES, 2].map(|n| lin(n, &[])).into();
        v.write_units[0].offset = aff(0, &[(1, 1), (8, dim), (PAGE, 2), (24, 3)], vec![]);
    };
    let mut d = deployment(vec![upload(2), of(0, &four), of(EACH, &four)]);
    two(&mut d, 2, 4);
    two(&mut d, 3, 4);
    assert!(first_pass_fills_x(&d, 1, &[first], &mut 0).is_ok());
    two(&mut d, 2, 1);
    assert_eq!(first_pass_fills_x(&d, 1, &[first], &mut 0), Err(its_own));
}

/// **A plan on two GPUs** has the block on each, and each GPU's rows go by its own copy of the
/// lengths. The first pass stores on both. **Planted**: one that leaves the second GPU to a later
/// pass, and one whose second GPU keeps its rows behind a lookup of a token, which is seen only if
/// both tables are asked.
#[test]
fn a_first_pass_on_two_gpus_goes_by_the_lengths_of_each() {
    // The same unit on the second GPU: its own pool, and its own copy of the block.
    let there = |mut k: ContractData| {
        let e = &mut k.events[0];
        for v in &mut e.writes {
            for c in v
                .cells
                .iter_mut()
                .chain(&mut v.write_units)
                .filter(|c| c.buffer.0 == POOL)
            {
                c.buffer = BufferIx(POOL_2);
            }
            v.guards
                .iter_mut()
                .flat_map(|g| &mut g.words)
                .for_each(|w| w.1.buffer = BufferIx(BLOCK_2));
        }
        for f in &mut e.int_pre {
            if let AssertData::Apart { right, .. } = f {
                right
                    .guards
                    .iter_mut()
                    .flat_map(|g| &mut g.words)
                    .for_each(|w| w.1.buffer = BufferIx(BLOCK_2));
            }
        }
        k
    };
    let copies = || {
        let n = 2 * EACH;
        let to = |b| {
            contract(event(
                launch(Some(0), vec![]),
                vec![plain(HOST_BLOCK, 0, n, 4)],
                vec![plain(b, 0, n, 4)],
            ))
        };
        vec![to(BLOCK), to(BLOCK_2)]
    };
    let [one, two] = [BLOCK, BLOCK_2].map(|buf| TableAt { buf, at: LENS });
    let fills = |own: Vec<ContractData>, ts: &[TableAt]| {
        first_pass_fills_x(&deployment([copies(), own].concat()), 1, ts, &mut 0)
    };
    let whole = || {
        vec![
            stores(0),
            there(stores(0)),
            stores(EACH),
            there(stores(EACH)),
        ]
    };
    assert_eq!(fills(whole(), &[one, two]), Ok(()));
    // By the first GPU's table alone nothing on the second would be of the first pass.
    assert_eq!(
        fills(whole(), &[one]),
        Err(Unstored {
            plan: 1,
            write: Some((3, 0, 0))
        })
    );
    let left_out = vec![stores(0), stores(EACH), there(stores(EACH))];
    assert_eq!(
        fills(left_out, &[one, two]),
        Err(Unstored {
            plan: 1,
            write: Some((4, 0, 0))
        })
    );

    let looks = || {
        let reads = vec![plain(SCRATCH, 0, ROWS, 4), plain(EMBEDDING, 0, 64, 2)];
        contract(event(
            launch(None, vec![]),
            reads,
            vec![plain(SCRATCH, 64, ROWS, 2)],
        ))
    };
    let before = |own: Vec<ContractData>, ts: &[TableAt]| {
        kept_before_tokens_x(
            &deployment([copies(), own].concat()),
            1,
            NodeIx(0),
            ts,
            &mut 0,
        )
    };
    assert!(before(
        vec![stores(0), there(stores(0)), looks()],
        &[one, two]
    ));
    let behind = || vec![stores(0), looks(), there(stores(0))];
    assert!(!before(behind(), &[one, two]) && before(behind(), &[one]));
}

/// **What the first pass keeps is made of tokens from the one table that is held against the
/// text.** A further pass may take the token before it on the card, behind the first pass's rows.
/// **Planted**, in front of them: a lookup on the card, as of the token that the model has just
/// picked; one in a second table of the block; and one that reads the held table and a word on the
/// card beside it, of which the kernel could take either.
#[test]
fn the_first_pass_keeps_rows_of_the_held_tokens_alone() {
    let first = [TableAt {
        buf: BLOCK,
        at: LENS,
    }];
    let held = [TableAt {
        buf: BLOCK,
        at: TOKENS,
    }];
    let with =
        |own, wide| first_pass_held_x(&deployment(own), 1, NodeIx(0), &first, &held, wide, &mut 0);
    let asked = |own| with(own, true);
    let on_the_card = || {
        let reads = vec![plain(SCRATCH, 0, ROWS, 4), plain(EMBEDDING, 0, 64, 2)];
        contract(event(
            launch(None, vec![]),
            reads,
            vec![plain(SCRATCH, 64, ROWS, 2)],
        ))
    };
    let further = || vec![on_the_card(), stores(EACH)];
    assert_eq!(
        asked(
            [
                vec![upload(2), looks_up(TOKENS, None), stores(0)],
                further()
            ]
            .concat()
        ),
        Ok(())
    );
    let at = |unit| Err(TokensUnclear { unit, event: 0 });
    assert_eq!(
        asked(vec![
            upload(2),
            looks_up(TOKENS, None),
            on_the_card(),
            stores(0),
            stores(EACH)
        ]),
        at(2)
    );
    assert_eq!(
        asked(vec![
            upload(2),
            looks_up(TOKENS, None),
            looks_up(TOKENS + EACH, None),
            stores(0)
        ]),
        at(2)
    );
    // One launch that looks up and takes the row that the model left beside it, in 16 bits.
    let mut joined = looks_up(TOKENS, None);
    joined.events[0].reads.push(plain(SCRATCH, 0, ROWS, 2));
    assert_eq!(asked(vec![upload(2), joined.clone(), stores(0)]), Ok(()));
    // A model whose every token fits in 16 bits: such a number may be one. Without it the plan is
    // taken there too.
    assert_eq!(with(vec![upload(2), joined, stores(0)], false), at(1));
    assert_eq!(
        with(vec![upload(2), looks_up(TOKENS, None), stores(0)], false),
        Ok(())
    );
    let mut either = looks_up(TOKENS, None);
    either.events[0].reads.push(plain(SCRATCH, 0, ROWS, 4));
    assert_eq!(asked(vec![upload(2), either, stores(0)]), at(1));
    // In front of the last of two buffers alone.
    assert_eq!(
        asked(vec![
            upload(2),
            looks_up(TOKENS, None),
            stores(0),
            on_the_card(),
            stores(0)
        ]),
        at(3)
    );
}

/// **A weight that a token looks up is known by its tiles**: V4 has such a table among other
/// weights in one allocation, and a unit in front of the lookup reads one of those. **Planted**:
/// the unit reads that very table, or a buffer that ends in it by another name; and a plan that
/// cuts the allocation into other tiles, so that nobody can tell the two apart.
#[test]
fn a_weight_beside_the_tokens_rows_is_no_lookup() {
    // Tile 0 has the rows of the tokens, tile 1 another weight, and the buffer `BOTH` has both.
    const BESIDE: u64 = 8;
    const BOTH: u64 = 9;
    let found = |reads: u64, tiles: [i64; 2]| {
        let kernel = contract(event(
            launch(None, vec![]),
            vec![plain(reads, 0, 64, 2)],
            vec![plain(SCRATCH, 64, ROWS, 2)],
        ));
        let mut d = deployment(vec![upload(1), kernel, looks_up(TOKENS, None)]);
        for p in &mut d.plans {
            p.frame.allocs[EMBEDDING as usize].tiles = vec![lin(4096, &[]), lin(4096, &[])];
            p.frame.buffers.push(BufferData {
                alloc: EMBEDDING,
                first: 1,
                count: 1,
            });
            p.frame.buffers.push(BufferData {
                alloc: EMBEDDING,
                first: 0,
                count: 2,
            });
            assert_eq!(p.frame.buffers.len() as u64, BOTH + 1);
        }
        d.plans[1].frame.allocs[EMBEDDING as usize].tiles = tiles.map(|n| lin(n, &[])).into();
        token_tables_of(&d, 1, NodeIx(0), &mut 0)
    };
    let refused = Err(TokensUnclear { unit: 2, event: 0 });
    assert_eq!(
        found(BESIDE, [4096; 2]),
        Ok(vec![TableAt {
            buf: BLOCK,
            at: TOKENS
        }])
    );
    assert_eq!(found(EMBEDDING, [4096; 2]), refused);
    assert_eq!(found(BOTH, [4096; 2]), refused);
    assert_eq!(found(BESIDE, [2048, 6144]), refused);
}
