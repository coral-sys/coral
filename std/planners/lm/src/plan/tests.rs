mod again;
mod cover;
mod keeps;
mod two_copies;

use super::visit::names_live;
use super::*;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::{
    AxisWire, BindingWire, BodyNodeWire, CellWire, EventWire, FamilyWire, HistoryWire, LaunchWire,
    OutputWire, PortWire, WordKindWire, WordWire, VarWire,
};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::kernel::{
    KernelBuild, BufferRoleWire, BuiltWire, CoversWire, KernelEntryWire, OpPatternWire,
    PartPatternWire, StateShapeWire, StepsWire, WordRuleWire,
};
use coral_plan_schema::token_step::ops;

pub(super) mod scaled;

fn lin(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// A fact whose only live count is in a stride term names a live count. It changes from one plan
/// invocation to the next, so it is never carried as an entry fact.
#[test]
fn a_live_count_in_a_stride_term_is_live() {
    let word = WordWire {
        buffer: BufferIxWire(0),
        index: lin(0),
        kind: WordKindWire::I32,
    };
    let fact = |stride_terms: Vec<(u64, u64)>| AssertWire::AllHold {
        rank: 1,
        bounds: vec![lin(8)],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms,
            },
            words: vec![(
                1,
                WordWire {
                    buffer: word.buffer,
                    index: lin(0),
                    kind: word.kind,
                },
            )],
        },
    };
    for prev in [None, Some(5)] {
        assert!(names_live(&fact(vec![(0, 1)]), prev));
        // The pages of the first store (parameter 0) are no live count, and neither are those of a
        // further store, whose parameter comes after the last plan invocation's picks.
        assert!(!names_live(&fact(vec![(0, 0)]), prev) && !names_live(&fact(vec![(0, 6)]), prev));
        // Parameter 5 counts the last plan invocation's picks where a plan has them, and otherwise
        // the pages of the second store.
        assert_eq!(names_live(&fact(vec![(0, 5)]), prev), prev.is_some());
    }
}

/// The words of table `buffer`, one for each row.
fn row_words(buffer: u64) -> AffineWire {
    let word = WordWire {
        buffer: BufferIxWire(buffer),
        index: lin(0),
        kind: WordKindWire::I32,
    };
    AffineWire {
        linear: lin(0),
        words: vec![(1, word)],
    }
}

/// The fact that no word of table `left` under `guards` is a word of table `right`.
fn set_apart(guards: &[AffineWire], left: u64, right: u64) -> AssertWire {
    let family = |guards: &[AffineWire], b| FamilyWire {
        rank: 1,
        bounds: vec![lin(8)],
        guards: guards.to_vec(),
        value: row_words(b),
    };
    AssertWire::Apart {
        left: family(guards, left),
        right: family(&[row_words(right)], right),
    }
}

/// The order of the tables that `units` read, where each unit is given with its store.
fn in_block(units: &[(u64, &[u64])], facts: &[AssertWire]) -> Vec<u64> {
    let read = |&(store, tables): &(u64, &[u64])| kv::ReadTogether {
        store,
        tables: tables.iter().copied().map(BufferIxWire).collect(),
    };
    kv::order_step_tables(&units.iter().map(read).collect::<Vec<_>>(), facts)
        .into_iter()
        .map(|b| b.0)
        .collect()
}

/// **The pool rows of the cache write begin the upload block, the other tables of the pages follow,
/// and those of a state come last.** This also holds where a recurrent layer comes first, whose
/// facts state that the rows it writes its states in are apart from those it reads them from. If
/// the left side of either kind of fact decided, the first table would be `TO`.
#[test]
fn the_tables_of_the_pages_come_first() {
    const FROM: u64 = 1;
    const TO: u64 = 2;
    const SLOTS: u64 = 3;
    const PAGES: u64 = 4;
    // `FROM` and `TO` are tables of store `of`.
    let order =
        |of: u64, facts: &[AssertWire]| in_block(&[(of, &[FROM, TO]), (0, &[PAGES, SLOTS])], facts);
    let (recurrent_states, cache) = (
        set_apart(&[], TO, FROM),
        set_apart(&[row_words(SLOTS)], SLOTS, PAGES),
    );
    assert_eq!(
        order(1, &[recurrent_states.clone(), cache.clone()]),
        [SLOTS, PAGES, FROM, TO]
    );
    assert_eq!(
        order(1, &[cache.clone(), recurrent_states.clone()]),
        [SLOTS, PAGES, FROM, TO]
    );
    // Control: if they were tables of the pages, they would keep their place before `PAGES`.
    assert_eq!(
        order(0, &[recurrent_states.clone(), cache]),
        [SLOTS, FROM, TO, PAGES]
    );
    // Controls: without a guard, with the word of another table as guard, and with a second guard
    // beside its own, the fact names no pool row.
    let others = [
        recurrent_states,
        set_apart(&[row_words(FROM)], TO, FROM),
        set_apart(&[row_words(TO), row_words(FROM)], TO, FROM),
    ];
    for other in others {
        assert_eq!(order(0, &[other]), [FROM, TO, PAGES, SLOTS]);
    }
}

/// **Tables that one unit reads together stand together**, in that unit's order, wherever another
/// unit reads one of them alone.
#[test]
fn a_table_stands_by_the_unit_that_reads_the_most_with_it() {
    const ALONE: u64 = 1;
    const LENS: u64 = 2;
    const STARTS: u64 = 3;
    let attention: (u64, &[u64]) = (0, &[LENS, STARTS]);
    assert_eq!(
        in_block(&[(0, &[ALONE]), attention, attention], &[]),
        [ALONE, LENS, STARTS]
    );
    for early in [LENS, STARTS] {
        assert_eq!(
            in_block(&[(0, &[early]), (0, &[ALONE]), attention], &[]),
            [ALONE, LENS, STARTS]
        );
    }
    // Of two units that read equally many tables, the first in the plan decides the order.
    assert_eq!(
        in_block(&[attention, (0, &[STARTS, LENS])], &[]),
        [LENS, STARTS]
    );
    assert_eq!(
        in_block(&[(0, &[STARTS, LENS]), attention], &[]),
        [STARTS, LENS]
    );
}

/// Contracts that load words of buffer 0, each with the terms of one index.
fn loads(indices: &[&[(i64, VarWire)]]) -> Vec<ContractWire> {
    let one = |terms: &&[(i64, VarWire)]| {
        let index = LinearWire {
            constant: 0,
            terms: terms.to_vec(),
            stride_terms: vec![],
        };
        let word = WordWire {
            buffer: BufferIxWire(0),
            index,
            kind: WordKindWire::I32,
        };
        let offset = AffineWire {
            linear: lin(0),
            words: vec![(1, word)],
        };
        let read = ViewWire {
            rank: 1,
            bounds: vec![lin(8)],
            guards: vec![],
            cells: vec![CellWire {
                buffer: BufferIxWire(1),
                offset,
                width: 2,
            }],
            write_units: vec![],
            codec: 0,
            lane: lin(0),
        };
        let event = EventWire {
            launches: vec![],
            preds: vec![],
            reads: vec![read],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        };
        let items = AffineWire {
            linear: lin(0),
            words: vec![],
        };
        ContractWire {
            events: vec![event],
            items,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }
    };
    indices.iter().map(one).collect()
}

/// The rows and the width of a table of `words` words that kernels load by these indices.
fn shape(words: u64, indices: &[&[(i64, VarWire)]]) -> Result<(u64, u64), BuildError> {
    KeptTable::read(
        ("t", &[(0, 4 * words), (1, 4 * words)]),
        vec![],
        &[BufferIxWire(0)],
        &loads(indices),
    )
    .map(|t| (t.rows, t.width))
}

#[test]
fn a_tables_rows_are_what_its_kernels_find_them_by() {
    let by = |width| [(width, VarWire::Dim(0)), (1, VarWire::Dim(1))];
    let flat = [(1, VarWire::Dim(0))];
    assert_eq!(shape(96, &[&by(8), &flat, &by(8)]), Ok((12, 8)));
    assert_eq!(shape(96, &[&flat]), Ok((1, 96)), "one coordinate: one row");
    // Controls: two widths, a width that does not divide the table, and no words.
    let rows = |widths: &[u64]| BuildError::TableRows {
        role: "t".into(),
        words: 96,
        widths: widths.to_vec(),
    };
    assert_eq!(shape(96, &[&by(8), &by(16)]), Err(rows(&[8, 16])));
    assert_eq!(shape(96, &[&by(7)]), Err(rows(&[7])));
    assert_eq!(
        shape(0, &[&by(8)]),
        Err(BuildError::EmptyTable { role: "t".into() })
    );
}

/// Controls: a table whose size on the second rank is no whole number of words; two ranks with
/// tables of two sizes, the larger first or last; and a number above the largest signed one.
#[test]
fn a_tables_size_is_whole_words_and_the_same_on_every_rank() {
    let read = |sizes: &[(u64, u64)]| {
        KeptTable::read(("t", sizes), vec![], &[], &[]).map(|t| (t.rows, t.width))
    };
    assert_eq!(read(&[(0, 64), (1, 64)]), Ok((1, 16)));
    assert_eq!(
        read(&[(0, 64), (1, 66)]),
        Err(BuildError::TableBytes {
            role: "t".into(),
            rank: 1,
            bytes: 66
        })
    );
    for sizes in [[(0, 64), (1, 32)], [(0, 32), (1, 64)]] {
        assert_eq!(
            read(&sizes),
            Err(BuildError::TableSizes {
                role: "t".into(),
                sizes: sizes.to_vec()
            })
        );
    }
    let past = i64::MAX as u64 + 1;
    assert_eq!(update::signed("t", past - 1), Ok(i64::MAX));
    assert_eq!(
        update::signed("t", past),
        Err(BuildError::TableTooLong {
            role: "t".into(),
            n: past
        })
    );
}

#[test]
fn the_lengths_of_a_run_are_the_powers_of_two_below_the_rows_and_the_rows() {
    let want: [(u64, &[u64]); 6] = [
        (0, &[]),
        (1, &[1]),
        (2, &[1, 2]),
        (12, &[1, 2, 4, 8, 12]),
        (32, &[1, 2, 4, 8, 16, 32]),
        (3, &[1, 2, 3]),
    ];
    for (rows, lengths) in want {
        assert_eq!(run_lengths(rows), lengths, "{rows} rows");
    }
}

/// A buffer of rank `r` with the homes of these values, each with its first byte.
fn placed(r: u64, values: &[(u64, i64)], bytes: u64) -> Table {
    (
        r,
        values
            .iter()
            .map(|(n, at)| (Home::Value(*n, 0), *at))
            .collect(),
        bytes,
    )
}

/// [`placed`] with each value's first byte at 4 times its number, in every buffer that has the
/// value.
fn table(r: u64, values: &[u64], bytes: u64) -> Table {
    placed(
        r,
        &values
            .iter()
            .map(|n| (*n, 4 * *n as i64))
            .collect::<Vec<_>>(),
        bytes,
    )
}

/// The groups of a second class are joined to those of the first with which they share a home on
/// the same rank, and the rest follow.
#[test]
fn the_outliving_groups_of_two_classes_are_one_list() {
    let a = vec![table(0, &[1, 2], 8), table(0, &[3], 8), table(1, &[1], 8)];
    let b = vec![
        table(0, &[4], 4),
        table(0, &[2, 5], 16),
        table(1, &[3], 4),
        table(0, &[5], 32),
    ];
    let want = vec![
        table(0, &[1, 2, 5], 32),
        table(0, &[3], 8),
        table(1, &[1], 8),
        table(0, &[4], 4),
        table(1, &[3], 4),
    ];
    assert_eq!(merge_outliving(a, b), Ok(want));
}

/// One class has three weights in one buffer, the other has each in its own. In either order the
/// result is the one buffer, with the weights at the distances that they have in it. A class that
/// has only two of them, the second at the front, gets them at those distances too.
#[test]
fn a_weight_keeps_its_place_whichever_class_comes_first() {
    let joint = || placed(0, &[(1, 0), (2, 100), (3, 110)], 120);
    let apart = || {
        vec![
            placed(0, &[(1, 0)], 100),
            placed(0, &[(7, 0)], 8),
            placed(0, &[(2, 0)], 10),
            placed(0, &[(3, 0)], 10),
        ]
    };
    let want = vec![joint(), placed(0, &[(7, 0)], 8)];
    assert_eq!(merge_outliving(apart(), vec![joint()]), Ok(want.clone()));
    assert_eq!(merge_outliving(vec![joint()], apart()), Ok(want));
    let two = || placed(0, &[(2, 0), (3, 10)], 20);
    assert_eq!(
        merge_outliving(vec![two()], vec![joint()]),
        Ok(vec![placed(0, &[(2, 100), (3, 110), (1, 0)], 120)])
    );
    // A weight of which a class reads only later numbers begins before the buffer, and stays there.
    let later = || vec![placed(0, &[(5, -8)], 24)];
    assert_eq!(merge_outliving(later(), later()), Ok(later()));
    // A buffer that begins before the first class's own.
    assert_eq!(
        merge_outliving(vec![two()], vec![placed(0, &[(9, 0), (2, 40)], 50)]),
        Ok(vec![placed(0, &[(2, 40), (3, 50), (9, 0)], 60)])
    );
}

/// A product read by input, of which two weights are read in the file's order too: the third gets
/// its place before them. A product that is read by input alone gets none.
#[test]
fn a_product_read_in_both_orders_lies_whole_in_the_files_order() {
    let by_input = |weights: &[u64]| {
        let homes = weights
            .iter()
            .zip(0..)
            .map(|(n, at)| (Home::ByInput(*n, 0), 2 * at));
        (0, homes.collect::<Vec<_>>(), 60)
    };
    let bytes: BTreeMap<_, _> = [(1, 100), (2, 10), (3, 10), (4, 60)]
        .map(|(n, bytes)| ((0, n, 0), bytes))
        .into();
    let two = placed(0, &[(2, 0), (3, 10)], 20);
    let given = vec![by_input(&[1, 2, 3]), two, by_input(&[4])];
    let whole = placed(0, &[(2, 100), (3, 110), (1, 0)], 120);
    let want = vec![by_input(&[1, 2, 3]), whole, by_input(&[4])];
    assert_eq!(whole_products(given, &bytes), Ok(want.clone()));
    assert_eq!(whole_products(want.clone(), &bytes), Ok(want));
}

/// Planted: the two weights after the first are in the other order, or one of them begins a number
/// later.
#[test]
fn a_weight_at_two_places_of_one_buffer_is_refused() {
    let joint = || vec![placed(0, &[(1, 0), (2, 100), (3, 110)], 120)];
    for (other, named) in [([(2, 10), (3, 0)], 3), ([(2, 0), (3, 14)], 3)] {
        let home = format!("{:?}", Home::Value(named, 0));
        let refused = BuildError::TwoPlaces { rank: 0, home };
        assert_eq!(
            merge_outliving(joint(), vec![placed(0, &other, 24)]),
            Err(refused.clone())
        );
        assert_eq!(
            merge_outliving(vec![placed(0, &other, 24)], joint()),
            Err(refused)
        );
    }
}

/// Two devices: a product `q` by halves, angles `c` that each device looks up for itself, a
/// rotation `t` of each device's half by them, a product over the halves, and a reader of its sum.
/// `angles_first` puts the lookup before the product. [`TURNED`] says how the two made-up operators
/// are divided.
fn turned(angles_first: bool) -> (ModelGraph, [NodeIxWire; 3]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let weights = [0, 1].map(|i| {
        let op_ix = g
            .op_index(ops::WEIGHT, &[i, 64], Kind::Weight)
            .expect("row");
        g.node(op_ix, &[], 64).expect("leaf")
    });
    let mut node = |op: &str, words: &[u64], inputs: &[NodeIxWire]| {
        let op_ix = g.op_index(op, words, Kind::Continuous).expect("row");
        g.node(
            op_ix,
            &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
            8,
        )
        .expect("node")
    };
    let square = [1, 8, 8, 0];
    let (q, c) = if angles_first {
        let c = node(ANGLES, &[8], &[x]);
        (node(ops::MATMUL, &square, &[x, weights[0]]), c)
    } else {
        let q = node(ops::MATMUL, &square, &[x, weights[0]]);
        (q, node(ANGLES, &[8], &[x]))
    };
    let t = node(TURN, &[2, 4], &[q, c]);
    let o = node(ops::MATMUL, &square, &[t, weights[1]]);
    node(ANGLES, &[8], &[o]);
    (g, [q, c, t])
}

const ANGLES: &str = "t/angles";
const TURN: &str = "t/turn";
const TURNED: [DeviceOpSplit; 2] = [
    DeviceOpSplit::unsplit(ANGLES),
    DeviceOpSplit::dense(TURN, &[0], &[0]),
];

/// A made-up kernel that covers the first `N` operations of a need, for a step of one row of f32.
/// It has a port for each value that they read from others and one output, the last operation's
/// value. A joint kernel has an output on both devices.
fn made_up<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let num = |c: u64| AffineWire {
        linear: lin(c as i64),
        words: vec![],
    };
    let copy = matches!(need.part, PartNeedWire::Copy { .. });
    let own = |o: &NeedOpWire| NodeIdWire {
        base: o.node.base,
        sub: if copy { 1 } else { o.node.sub },
    };
    let view = |buffer: u64, len: u64, write: bool| {
        let linear = LinearWire {
            constant: 0,
            terms: vec![(4, VarWire::Dim(2))],
            stride_terms: vec![],
        };
        let cell = CellWire {
            buffer: BufferIxWire(buffer),
            offset: AffineWire {
                linear,
                words: vec![],
            },
            width: 4,
        };
        ViewWire {
            rank: 3,
            bounds: vec![lin(1), lin(1), lin(len as i64)],
            guards: vec![],
            write_units: if write { vec![cell.clone()] } else { vec![] },
            cells: vec![cell],
            codec: 0,
            lane: lin(0),
        }
    };
    let key = |node: NodeIdWire| {
        let element = LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(2))],
            stride_terms: vec![],
        };
        TargetWire {
            node,
            group: num(0),
            index: num(0),
            element: AffineWire {
                linear: element,
                words: vec![],
            },
            pin: None,
        }
    };
    let covered = &need.ops[..N];
    let joint = need.part == PartNeedWire::Whole;
    let (mut ports, mut body): (Vec<(NodeIdWire, u64)>, Vec<BodyNodeWire>) = (vec![], vec![]);
    for (at, o) in covered.iter().enumerate() {
        let words = &need.op_spec(o).ok_or("no row")?.attributes;
        let mut args = vec![];
        for (i, input) in o.inputs.iter().enumerate() {
            args.push(match covered[..at].iter().position(|c| c.node == *input) {
                Some(of) => OperandWire::Body(of as u64),
                None => {
                    ports.push((
                        input.clone(),
                        if words.len() == 4 {
                            [words[2], words[1] * words[2]][i]
                        } else {
                            8
                        },
                    ));
                    OperandWire::Input(ports.len() as u64 - 1)
                }
            });
        }
        body.push(BodyNodeWire {
            op: o.op,
            args,
            len: num(o.len),
        });
    }
    let last = covered.last().ok_or("no operation")?;
    let ranks: Vec<u64> = if joint { vec![0, 1] } else { vec![need.rank] };
    let role = |buffer: usize, len: u64, rank: u64| BufferRoleWire {
        buffer: BufferIxWire(buffer as u64),
        role: format!("b{buffer}"),
        bytes: Some(4 * len),
        scratch: false,
        rank: Some(rank),
        persistent: false,
    };
    let mut buffers: Vec<BufferRoleWire> = ports
        .iter()
        .enumerate()
        .map(|(i, (_, len))| role(i, *len, if joint { i as u64 } else { need.rank }))
        .collect();
    buffers.extend(
        ranks
            .iter()
            .enumerate()
            .map(|(i, r)| role(ports.len() + i, last.len, *r)),
    );
    let reads: Vec<ViewWire> = (0..)
        .zip(&ports)
        .map(|(b, (_, len))| view(b, *len, false))
        .collect();
    let writes: Vec<ViewWire> = (0..ranks.len())
        .map(|i| view((ports.len() + i) as u64, last.len, true))
        .collect();
    let launch = |rank: &u64| LaunchWire {
        kernel: 0,
        rank: *rank,
        device: need.ranks[*rank as usize],
        digest: vec![N as u8; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let port = |view: &ViewWire| PortWire {
        view: view.clone(),
        members: num(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let source = || OperandWire::Body(N as u64 - 1);
    let output = |view: &ViewWire| OutputWire {
        view: view.clone(),
        source: source(),
        live: vec![],
        pin: None,
    };
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            inputs: reads.iter().map(port).collect(),
            outputs: writes.iter().map(output).collect(),
            events: vec![EventWire {
                launches: ranks.iter().map(launch).collect(),
                preds: vec![],
                reads,
                writes,
                int_pre: vec![],
                int_post: vec![],
            }],
            items: num(1),
            body,
        },
        binding: BindingWire {
            body_nodes: covered.iter().map(own).collect(),
            item_group: num(0),
            item_index: num(0),
            inputs: ports.into_iter().map(|(n, _)| key(n)).collect(),
            outputs: ranks.iter().map(|_| key(own(last))).collect(),
        },
        buffers,
    })
}

/// The parameter S has a single value only without a page and with one row for each request, since
/// nothing names it there. A class whose requests may have more rows keeps its range, so startup
/// still refuses it for the missing name.
#[test]
fn the_requests_of_a_record_have_one_value_without_a_page_and_with_one_row_each() {
    let bare = toy(vec![1]);
    assert!(bare.pages.is_empty());
    let paged = Target {
        pages: vec![(8, 8)],
        ..toy(vec![1])
    };
    let of = |t: &Target, rows, steps| {
        t.requests(
            BatchBucketWire {
                requests: rows,
                tokens: steps,
            },
            4,
        )
    };
    assert_eq!(
        [of(&paged, 4, 4), of(&paged, 4, 64)],
        [(1, 4), (1, 4)],
        "with pages"
    );
    assert_eq!(
        [of(&bare, 4, 4), of(&bare, 4, 64)],
        [(4, 4), (1, 4)],
        "without a page"
    );
}

/// The parameter that counts the outputs has a single value only where no unit of any plan runs
/// over the outputs. Pages make no difference: a model without a page that has such a unit gives no
/// output for a prompt token before the last one, and its plan invocation must be accepted.
#[test]
fn the_outputs_of_a_record_have_one_value_only_where_no_unit_runs_over_them() {
    let of = |t: &Target, emitting: usize| {
        let g = ModelGraph {
            emitting: vec![NodeIxWire(0); emitting],
            ..ModelGraph::default()
        };
        t.outputs_counted(&g, 4)
    };
    let class = |rows, steps| BatchBucketWire {
        requests: rows,
        tokens: steps,
    };
    let bare = toy(vec![1]);
    let token_by_token = Target {
        silent_steps: true,
        ..toy(vec![1])
    };
    let paged = Target {
        pages: vec![(8, 8)],
        classes: vec![class(4, 4), class(4, 64)],
        ..toy(vec![1])
    };
    assert!(bare.pages.is_empty() && token_by_token.pages.is_empty());
    assert_eq!(
        [of(&paged, 2), of(&token_by_token, 2)],
        [(0, 4), (0, 4)],
        "a unit runs over the outputs"
    );
    assert_eq!(
        [of(&paged, 0), of(&token_by_token, 0)],
        [(4, 4), (4, 4)],
        "every step computes every node"
    );
    assert_eq!(of(&bare, 2), (4, 4), "no class has a pick table");
}

/// The devices `ranks` of a toy kind, for steps of one row.
fn toy(ranks: Vec<u64>) -> Target {
    let one = |n: i64| vec![n as u8; 32];
    Target {
        device_kind: "toy:1".into(),
        backend: "toy".into(),
        ranks,
        classes: vec![BatchBucketWire {
            requests: 1,
            tokens: 1,
        }],
        pool: Pool {
            regions: vec![],
            once: false,
        },
        pages: vec![],
        slots: 1,
        width: std::num::NonZeroU64::MIN,
        silent_steps: false,
        copy_digest: one(10),
        host_copy_digest: one(11),
        host_slice_digest: one(12),
        host_read_digest: one(13),
    }
}

/// The plans of [`turned`] on two devices, from a kernel that covers the operators `fused` at once
/// on each device, and one kernel for each of the others.
fn plans_of(
    angles_first: bool,
    fused: [&str; 3],
    first: PartPatternWire,
) -> (Result<Plans, BuildError>, [NodeIxWire; 3]) {
    let (mut g, named) = turned(angles_first);
    let split = halves::split(&mut g, &TURNED, 2).expect("a split");
    let entry = |id: &str, ops: &[&str], part, build| KernelEntryWire {
        id: id.into(),
        covers: CoversWire {
            target: "toy:1".into(),
            ops: ops
                .iter()
                .map(|op| OpPatternWire {
                    mode: OpModeWire::Compute,
                    steps: StepsWire::All,
                    op: (*op).into(),
                    words: vec![
                        WordRuleWire::Any;
                        [1, 2, 3, 4][[ANGLES, TURN, ops::ADD]
                            .iter()
                            .position(|x| x == op)
                            .unwrap_or(3)]
                    ],
                    len: WordRuleWire::Any,
                })
                .collect(),
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
            items: vec![ItemFormWire::Row],
            parts: vec![part],
            followed_by: None,
        },
        build: KernelBuild::Whole(build),
    };
    let sum = PartPatternWire::Split {
        axis: AxisWire::Reduction,
        count: 2,
    };
    let catalog = KernelCatalogWire {
        entries: vec![
            entry("t/fused", &fused, first, made_up::<3>),
            entry("t/product", &[ops::MATMUL], sum, made_up::<1>),
            entry("t/join", &[ops::ADD], PartPatternWire::Whole, made_up::<1>),
            entry(
                "t/last",
                &[ANGLES],
                PartPatternWire::Copy { count: 2 },
                made_up::<1>,
            ),
        ],
        ..Default::default()
    };
    let t = toy(vec![1, 2]);
    let g1 = GraphWire {
        nodes: vec![],
        kinds: g.kinds(),
        laws: vec![],
        parts: split.parts.clone(),
        stages: vec![],
        lens: vec![],
        hist: HistoryWire {
            pad: None,
            padded: vec![],
        },
    };
    let policy = PolicyWire {
        ops: g.registered_specs(),
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let steps = split.steps(&g).expect("steps");
    let cert = split.cert(g.nodes.len());
    let layout = PlanLayout {
        own_rows: crate::plan::OwnRows::default(),
        whole_arrays: false,
        order: vec![],
        graph: &g,
        reference_graph: g1,
        policy,
        leaves: vec![],
        steps,
        cert,
        layer_of: &|_| None,
        weight_file_formats: std::collections::BTreeMap::new(),
        laid: vec![],
    };
    (build(layout, &catalog, &t), named)
}

const HALF: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Output,
    count: 2,
};

/// A kernel may compute its device's half of two operators and, between them, its own copy of a
/// third. The certificate then says which device's copy each half reads.
#[test]
fn a_kernel_of_halves_may_compute_a_copy_among_them() {
    let (plans, [q, c, t]) = plans_of(false, [ops::MATMUL, ANGLES, TURN], HALF);
    let p = plans.expect("plans");
    assert_eq!(
        p.plans[0]
            .kernels
            .iter()
            .filter(|k| *k == "t/fused")
            .count(),
        2,
        "{:?}",
        p.plans[0].kernels
    );
    let d = &p.deployment;
    let node = |base: NodeIxWire, sub| NodeIdWire { base, sub };
    let fused: Vec<_> = d.plans[0]
        .units
        .iter()
        .map(|u| &u.binding.body_nodes)
        .filter(|b| b.len() == 3)
        .collect();
    // The halves are parts 1 and 2 of their nodes, and the angles are copies 1 and 2 of theirs.
    assert_eq!(
        fused,
        [
            &[node(q, 1), node(c, 1), node(t, 1)],
            &[node(q, 2), node(c, 2), node(t, 2)]
        ]
    );
    let reads = |sub, copy| UseWire {
        consumer: node(t, sub),
        input: 1,
        copy,
    };
    let copies = RewriteWire::Replicate {
        copies: 2,
        uses: vec![reads(0, 0), reads(1, 0), reads(2, 1)],
    };
    assert_eq!(d.cert[c.0 as usize], copies);
    for halved in [q, t] {
        assert!(matches!(
            d.cert[halved.0 as usize],
            RewriteWire::Partition { .. }
        ));
    }
}

/// The copy may come first: the kernel of halves that covers it and what follows is chosen before
/// the kernel for the copy alone, since it covers more. Control: a kernel that declares all three
/// as copies is never chosen, so the lookup gets its own kernel and the product after it has none.
#[test]
fn a_kernel_of_halves_may_begin_with_its_copy() {
    let fused = [ANGLES, ops::MATMUL, TURN];
    let (plans, [q, c, t]) = plans_of(true, fused, HALF);
    let p = plans.expect("plans");
    let d = &p.deployment;
    let node = |base: NodeIxWire, sub| NodeIdWire { base, sub };
    let made: Vec<_> = d.plans[0]
        .units
        .iter()
        .map(|u| &u.binding.body_nodes)
        .filter(|b| b.len() == 3)
        .collect();
    assert_eq!(
        made,
        [
            &[node(c, 1), node(q, 1), node(t, 1)],
            &[node(c, 2), node(q, 2), node(t, 2)]
        ]
    );
    let (plans, [q, ..]) = plans_of(true, fused, PartPatternWire::Copy { count: 2 });
    let Some(BuildError::Select {
        class: 0,
        error: SelectError::Uncovered(what),
        ..
    }) = plans.err()
    else {
        panic!("a plan, or another refusal")
    };
    assert_eq!((what.node, what.op.as_str()), ((q.0, 1), ops::MATMUL));
    assert_eq!(
        what.part,
        PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 2
        }
    );
}

const END: &str = "t/end";
const READ: &str = "t/read";
/// The first byte of the last four numbers in a row of eight.
const LAST: i64 = 16;

/// [`made_up`] for one operation on the one device of a plan.
fn alone(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    made_up::<1>(&NeedWire {
        part: PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 1,
        },
        ..need.clone()
    })
}

/// A kernel that makes the last four numbers of a row in place: its port is the whole row, and its
/// output is the row's end.
fn turns_the_end(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    b.buffers.truncate(1);
    let writes = b.contract.events.iter_mut().flat_map(|e| &mut e.writes);
    for v in writes.chain(b.contract.outputs.iter_mut().map(|o| &mut o.view)) {
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            (c.buffer, c.offset.linear.constant) = (BufferIxWire(0), LAST);
        }
    }
    Ok(b)
}

/// A kernel that is given the whole row and reads its last four numbers.
fn reads_the_end(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    let reads = b.contract.events.iter_mut().flat_map(|e| &mut e.reads);
    for v in reads.chain(b.contract.inputs.iter_mut().map(|p| &mut p.view)) {
        (v.bounds[2], v.cells[0].offset.linear.constant) = (lin(4), LAST);
    }
    Ok(b)
}

/// Restricts the view to the last two of the end's four numbers.
fn last_two(v: &mut ViewWire) {
    (v.bounds[2], v.cells[0].offset.linear.constant) = (lin(2), LAST + 8);
}

/// [`turns_the_end`], but it makes only the last two of the end's four numbers.
fn turns_the_last_two(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = turns_the_end(need)?;
    let writes = b.contract.events.iter_mut().flat_map(|e| &mut e.writes);
    writes
        .chain(b.contract.outputs.iter_mut().map(|o| &mut o.view))
        .for_each(last_two);
    b.binding.outputs[0].element.linear.constant = 2;
    Ok(b)
}

/// [`reads_the_end`], but it reads only the last two of the end's four numbers.
fn reads_the_last_two(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = reads_the_end(need)?;
    let reads = b.contract.events.iter_mut().flat_map(|e| &mut e.reads);
    reads
        .chain(b.contract.inputs.iter_mut().map(|p| &mut p.view))
        .for_each(last_two);
    b.binding.inputs[0].element.linear.constant = 2;
    Ok(b)
}

/// A function that builds a kernel's contract.
type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

/// The kernel `id` for `covers` operators `op` in a row, each with `words` words, as `build` makes
/// it.
fn kernel(id: &str, op: &str, words: usize, covers: usize, build: Build) -> KernelEntryWire {
    let pattern = OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: op.into(),
        words: vec![WordRuleWire::Any; words],
        len: WordRuleWire::Any,
    };
    KernelEntryWire {
        id: id.into(),
        covers: CoversWire {
            target: "toy:1".into(),
            ops: vec![pattern; covers],
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
            items: vec![ItemFormWire::Row],
            parts: vec![PartPatternWire::Whole],
            followed_by: None,
        },
        build: KernelBuild::Whole(build),
    }
}

/// The plans of `g` on one device, from the kernels `entries`.
fn on_one_from(g: &ModelGraph, entries: Vec<KernelEntryWire>) -> Result<Plans, BuildError> {
    on_card(g, entries, &|_| None, &toy(vec![1]))
}

/// The same on the one device of `t`, for a model whose nodes lie in the regions that `layer_of`
/// gives.
fn on_card(
    g: &ModelGraph,
    entries: Vec<KernelEntryWire>,
    layer_of: &(dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    t: &Target,
) -> Result<Plans, BuildError> {
    let catalog = KernelCatalogWire {
        entries,
        ..Default::default()
    };
    let g1 = GraphWire {
        nodes: vec![],
        kinds: g.kinds(),
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist: HistoryWire {
            pad: None,
            padded: vec![],
        },
    };
    let policy = PolicyWire {
        ops: g.registered_specs(),
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let cert = vec![RewriteWire::Identity; g.nodes.len()];
    let layout = PlanLayout {
        own_rows: crate::plan::OwnRows::default(),
        whole_arrays: false,
        order: vec![],
        graph: g,
        reference_graph: g1,
        policy,
        leaves: vec![],
        steps: halves::Split::none().steps(g).expect("the steps"),
        cert,
        layer_of,
        weight_file_formats: std::collections::BTreeMap::new(),
        laid: vec![],
    };
    build(layout, &catalog, t)
}

/// The plans of `g` on one device, from one kernel for each operator in `of`: its id, its number of
/// words, and its builder.
fn on_one(g: &ModelGraph, of: &[(&str, usize, Build)]) -> DeploymentWire {
    try_on_one(g, of).expect("plans").deployment
}

/// [`on_one`], or why there are none.
fn try_on_one(g: &ModelGraph, of: &[(&str, usize, Build)]) -> Result<Plans, BuildError> {
    on_one_from(
        g,
        of.iter()
            .map(|(op, words, build)| kernel(op, op, *words, 1, *build))
            .collect(),
    )
}

/// The contract by which plan 0 of `d` makes node `n`.
fn made_by(d: &DeploymentWire, n: NodeIxWire) -> &ContractWire {
    let unit = d.plans[0]
        .units
        .iter()
        .find(|u| u.binding.body_nodes.iter().any(|b| b.base == n))
        .expect("a unit");
    &d.contracts[unit.contract.0 as usize]
}

/// The buffer and the first byte of a view.
fn at(v: &ViewWire) -> (BufferIxWire, i64) {
    (v.cells[0].buffer, v.cells[0].offset.linear.constant)
}

/// The byte at which `turns` writes a row's end and the one at which `reads` reads it, both in the
/// row's own buffer.
fn row_end(turns: Build, reads: Build) -> (i64, i64) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let weight = g
        .op_index(ops::WEIGHT, &[0, 64], Kind::Weight)
        .expect("row");
    let (x, w) = (
        g.node(leaf, &[], 8).expect("leaf"),
        g.node(weight, &[], 64).expect("leaf"),
    );
    let mut node = |op: &str, words: &[u64], inputs: &[NodeIxWire], len| {
        let op_ix = g.op_index(op, words, Kind::Continuous).expect("row");
        g.node(
            op_ix,
            &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
            len,
        )
        .expect("node")
    };
    let row = node(ops::MATMUL, &[1, 8, 8, 0], &[x, w], 8);
    let end = node(END, &[8, 4], &[row], 4);
    let read = node(READ, &[4], &[end], 8);
    let d = on_one(
        &g,
        &[(ops::MATMUL, 4, alone), (END, 2, turns), (READ, 1, reads)],
    );
    let (made, found) = (
        at(&made_by(&d, end).outputs[0].view),
        at(&made_by(&d, read).inputs[0].view),
    );
    let whole = at(&made_by(&d, row).outputs[0].view).0;
    assert_eq!(
        (made.0, found.0),
        (whole, whole),
        "the end lies in the row's buffer"
    );
    (made.1, found.1)
}

/// A value that begins inside its buffer, read by a kernel that takes the whole buffer: both have
/// it at the same byte. If the reader counted from the value's first byte, it would be too far by
/// the value's offset in the buffer.
#[test]
fn a_reader_of_a_whole_row_finds_the_value_at_its_end() {
    assert_eq!(row_end(turns_the_end, reads_the_end), (LAST, LAST));
}

/// The same where one of the two shows only the value's last two numbers, eight bytes after its
/// first. The other still has the first number at the start of the row's end.
#[test]
fn a_kernel_of_later_numbers_finds_them_after_the_first() {
    assert_eq!(row_end(turns_the_end, reads_the_last_two), (LAST, LAST + 8));
    assert_eq!(row_end(turns_the_last_two, reads_the_end), (LAST + 8, LAST));
}

/// Control: the client's own value, which the host puts into its block. The kernel's buffer is that
/// value's place in the block, and the numbers lie in it where the contract has them. Nothing is
/// subtracted, or the kernel's buffer would begin in the place before.
#[test]
fn a_client_value_lies_as_its_reader_has_it() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 4).expect("leaf");
    let op = g.op_index(READ, &[4], Kind::Continuous).expect("row");
    let read = g.node(op, &[(x, Reach::Now)], 8).expect("node");
    let d = on_one(&g, &[(READ, 1, reads_the_end)]);
    let (_, from) = at(&made_by(&d, read).inputs[0].view);
    assert_eq!(from % frame::TILE_ALIGN as i64, LAST, "{from}");
}

/// [`reads_the_end`], as the contract of a kernel declaration.
fn declared(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let origin = DeclarationOriginWire {
        name: "reads_the_end".into(),
        variant: 3,
        sizes: vec![1, 8],
        places: (0..2)
            .map(|b| OriginPlaceWire {
                buffer: BufferIxWire(b),
                offset: lin(0),
            })
            .collect(),
        params: vec![],
        ops: vec![need.ops[0].op],
        codecs: vec![],
        rank_devices: vec![(0, need.rank)],
        states_values: true,
        join: None,
    };
    Ok(BuiltWire {
        origin: Some(origin),
        ..reads_the_end(need)?
    })
}

/// For each contract, a plan says which declaration it comes from and where each buffer of that
/// declaration went: the declaration's own view, taken there, is the plan's. A contract that comes
/// from no declaration has no origin: that of a kernel that names none, and the plan's own copies.
#[test]
fn a_contract_says_whose_it_is_and_where_its_buffers_went() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 4).expect("leaf");
    let mut node = |op: &str, words: &[u64], of: NodeIxWire, len| {
        let op_ix = g.op_index(op, words, Kind::Continuous).expect("row");
        g.node(op_ix, &[(of, Reach::Now)], len).expect("node")
    };
    let read = node(READ, &[4], x, 8);
    let last = node(END, &[8, 4], read, 4);
    let made = try_on_one(&g, &[(READ, 1, declared), (END, 2, alone)]).expect("plans");
    let d = &made.deployment;
    assert_eq!(
        made.origins.len(),
        d.contracts.len(),
        "one for each contract"
    );
    let of = |n: NodeIxWire| {
        let unit = d.plans[0]
            .units
            .iter()
            .find(|u| u.binding.body_nodes.iter().any(|b| b.base == n))
            .expect("a unit");
        (
            &d.contracts[unit.contract.0 as usize],
            made.origins[unit.contract.0 as usize].as_ref(),
        )
    };
    let (contract, origin) = of(read);
    let origin = origin.expect("the declaration");
    assert_eq!(
        (
            origin.name.as_str(),
            origin.variant,
            &origin.sizes[..],
            origin.states_values
        ),
        ("reads_the_end", 3, &[1, 8][..], true)
    );
    let place = |b: usize| (origin.places[b].buffer, origin.places[b].offset.constant);
    let (from, to) = (place(0), place(1));
    assert_eq!(
        at(&contract.inputs[0].view),
        (from.0, from.1 + LAST),
        "the port reads the end of the first buffer"
    );
    assert_eq!(
        (at(&contract.outputs[0].view), origin.places.len()),
        (to, 2)
    );
    assert_eq!(of(last).1, None, "a kernel that names no declaration");
    assert_eq!(
        made.origins.iter().flatten().count(),
        1,
        "and no copy has one"
    );
}

/// The fact that the words which [`states_and_asks`] uses are not negative.
fn not_negative(b: u64) -> AssertWire {
    let word = WordWire {
        buffer: BufferIxWire(b),
        index: lin(0),
        kind: WordKindWire::I32,
    };
    let conclusion = AffineWire {
        linear: lin(0),
        words: vec![(1, word)],
    };
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// A kernel of two launches: the first writes a list and states what its words are, and the second
/// requires that fact. `WAITS`: whether the second waits for the first.
fn states_and_asks<const WAITS: bool>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    let list = b.buffers.len() as u64;
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(list),
        role: "list".into(),
        scratch: true,
        ..b.buffers[0].clone()
    });
    let own = &mut b.contract.events[0];
    let mut writes = own.writes.clone();
    writes
        .iter_mut()
        .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
        .for_each(|c| c.buffer.0 = list);
    let first = EventWire {
        reads: vec![],
        writes,
        int_post: vec![not_negative(list)],
        ..own.clone()
    };
    (own.preds, own.int_pre) = (
        if WAITS { vec![0] } else { vec![] },
        vec![not_negative(list)],
    );
    b.contract.events.insert(0, first);
    Ok(b)
}

/// Where the last launch of each such kernel, in a plan of two in a row, takes its fact from, as
/// (its unit, the source's unit, the source's event).
fn taken_from(build: Build) -> Vec<(u64, u64, u64)> {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let op = g.op_index(READ, &[4], Kind::Continuous).expect("row");
    let first = g.node(op, &[(x, Reach::Now)], 8).expect("node");
    g.node(op, &[(first, Reach::Now)], 8).expect("node");
    let d = on_one(&g, &[(READ, 1, build)]);
    let units = (0u64..)
        .zip(&d.plans[0].units)
        .filter(|(_, u)| u.int_srcs.len() > 1);
    let source = |(at, u): (u64, &UnitWire)| match u.int_srcs[u.int_srcs.len() - 1].srcs[..] {
        [SrcWire::Post { unit, event, .. }] => (at, unit, event),
        _ => panic!("one fact, from an event"),
    };
    units.map(source).collect()
}

/// **A launch takes a fact from an earlier launch of its own unit**, though the unit before states
/// the same of the same words, since those have been written again.
#[test]
fn a_launch_takes_a_fact_from_its_own_units_earlier_launch() {
    let from = taken_from(states_and_asks::<true>);
    assert_eq!(from.len(), 2);
    assert!(
        from.iter()
            .all(|(at, unit, event)| (at, 0) == (unit, *event)),
        "{from:?}"
    );
}

/// Control: a launch that does not wait for the one that states the fact does not take it from
/// there.
#[test]
fn a_launch_takes_no_fact_from_one_that_it_does_not_wait_for() {
    let from = taken_from(states_and_asks::<false>);
    assert_eq!(from.len(), 2);
    assert!(from.iter().all(|(at, unit, _)| at != unit), "{from:?}");
}

/// [`alone`] with a table `own` beside it. Its launch either writes the table and states what the
/// words are, or reads it and requires that fact.
fn with_a_table<const WRITES: bool>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    let own = b.buffers.len() as u64;
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(own),
        role: "own".into(),
        ..b.buffers[0].clone()
    });
    let e = &mut b.contract.events[0];
    let mut view = e.writes[0].clone();
    view.cells
        .iter_mut()
        .chain(&mut view.write_units)
        .for_each(|c| c.buffer.0 = own);
    if WRITES {
        e.writes.push(view);
        e.int_post.push(not_negative(own));
    } else {
        view.write_units.clear();
        e.reads.push(view);
        e.int_pre.push(not_negative(own));
    }
    Ok(b)
}

/// **A table that a unit makes on the GPU for a later one is not staged by the host**, which would
/// write it too. The reader takes the fact that it requires from the unit that made the table.
/// Control: where both units only read it, the host stages it.
#[test]
fn a_table_that_a_unit_makes_is_not_staged() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let mut node = |op: &str, input| {
        let op_ix = g.op_index(op, &[4], Kind::Continuous).expect("row");
        g.node(op_ix, &[(input, Reach::Now)], 8).expect("node")
    };
    let first = node(READ, x);
    let last = node(ANGLES, first);
    let own = Home::Shared("own".into());
    for (makes, staged) in [
        (with_a_table::<true> as Build, false),
        (with_a_table::<false> as Build, true),
    ] {
        let p =
            try_on_one(&g, &[(READ, 1, makes), (ANGLES, 1, with_a_table::<false>)]).expect("plans");
        assert_eq!(
            p.plans[0].staged.iter().any(|(_, home, ..)| *home == own),
            staged
        );
        let units = &p.deployment.plans[0].units;
        let of = |n| {
            units
                .iter()
                .position(|u| u.binding.body_nodes.iter().any(|b| b.base == n))
                .expect("a unit")
        };
        let SrcWire::Post { unit, .. } = units[of(last)].int_srcs[0].srcs[0] else {
            panic!("a fact from a unit")
        };
        assert_eq!(unit == of(first) as u64, !staged, "unit {unit}");
    }
}

/// A kernel of three launches: the first two each write a list, buffers 2 and 3, and state the same
/// of their own. The third requires that fact about `LIST` and waits for both.
fn states_twice_and_asks<const LIST: u64>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = states_and_asks::<true>(need)?;
    let list = b.buffers.len() as u64;
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(list),
        role: "other list".into(),
        ..b.buffers[2].clone()
    });
    let mut second = b.contract.events[0].clone();
    second
        .writes
        .iter_mut()
        .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
        .for_each(|c| c.buffer.0 = list);
    second.int_post = vec![not_negative(list)];
    b.contract.events.insert(1, second);
    (b.contract.events[2].preds, b.contract.events[2].int_pre) =
        (vec![0, 1], vec![not_negative(LIST)]);
    Ok(b)
}

/// Two launches state the same of two lists, as the clamps of a unit over two GPUs do. The reader
/// takes the fact from the launch that states it of the reader's own list.
#[test]
fn a_launch_takes_the_fact_about_its_own_list() {
    for (build, event) in [
        (states_twice_and_asks::<2> as Build, 0),
        (states_twice_and_asks::<3> as Build, 1),
    ] {
        let from = taken_from(build);
        assert_eq!(from.len(), 2);
        assert!(
            from.iter().all(|(at, unit, e)| (at, &event) == (unit, e)),
            "{from:?}"
        );
    }
}

/// A kernel whose first launch runs once in a step: it writes a list and states that its words are
/// at least `LEAST`, and the unit requires that.
fn rests_on_a_list<const LEAST: i64>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = states_and_asks::<true>(need)?;
    let mut first = b.contract.events.remove(0);
    b.contract.events[0].preds = vec![];
    for fact in first
        .int_post
        .iter_mut()
        .chain(&mut b.contract.events[0].int_pre)
    {
        let AssertWire::AllHold { conclusion, .. } = fact else {
            return Err("a fact of another form");
        };
        conclusion.linear.constant = -LEAST;
    }
    b.buffers.iter_mut().for_each(|r| r.scratch = false);
    let alone = ContractWire {
        events: vec![first],
        inputs: vec![],
        outputs: vec![],
        body: vec![],
        ..b.contract.clone()
    };
    b.run_first = Some(alone);
    Ok(b)
}

/// **What runs once in a step for one kernel stays until its last unit has read it.** Another
/// kernel with a list of the same role has a list of its own, so two kernels that alternate layer
/// by layer run their first launches once each. They do not run them in every layer, as if one
/// wrote over the other's list, nor once for both, even where the other states the same of its
/// list. Control: one kernel whose layers follow each other.
#[test]
fn two_kernels_that_take_turns_keep_their_lists() {
    const OTHER: &str = "t/other";
    let in_turn = [READ, OTHER, READ, OTHER, READ];
    let cases: [(&[&str], Build, usize); 3] = [
        (&in_turn, rests_on_a_list::<1>, 2),
        (&in_turn, rests_on_a_list::<0>, 2),
        (&[READ; 3], rests_on_a_list::<1>, 1),
    ];
    let made = cases.map(|(turns, other, _)| {
        let mut g = ModelGraph::default();
        let leaf = g
            .op_index(ops::INPUT, &[0], Kind::ClientInput)
            .expect("row");
        let mut last = g.node(leaf, &[], 8).expect("leaf");
        for op in turns {
            let op_ix = g.op_index(op, &[4], Kind::Continuous).expect("row");
            last = g.node(op_ix, &[(last, Reach::Now)], 8).expect("node");
        }
        let all: [(&str, usize, Build); 2] = [(READ, 1, rests_on_a_list::<0>), (OTHER, 1, other)];
        let kernels: Vec<_> = all
            .into_iter()
            .filter(|(op, ..)| turns.contains(op))
            .collect();
        let plans = try_on_one(&g, &kernels).expect("plans");
        plans.plans[0]
            .kernels
            .iter()
            .filter(|e| e.ends_with(".once"))
            .count()
    });
    assert_eq!(made, cases.map(|(.., lists)| lists));
}

/// The plans beside the serving ones must have the same number of copies of a node as those, or
/// nodes of their own. The number is part of a copy's name: with another number, two copies of the
/// serving plans would have one name.
#[test]
fn plans_that_keep_unlike_numbers_of_copies_are_refused() -> Result<(), BuildError> {
    let of = |nodes: &[(u64, u64)]| Copies {
        nodes: nodes.iter().copied().collect(),
        uses: vec![],
        one: BTreeSet::new(),
    };
    let mut all = of(&[(3, 2), (5, 1)]);
    all.take(&of(&[(3, 2), (7, 4)]))?;
    assert_eq!(all, of(&[(3, 2), (5, 1), (7, 4)]));
    assert_eq!([all.global(3, 2, 0), all.global(3, 1, 1)], [2, 3]);
    for fewer in [1, 3] {
        let refused = all.take(&of(&[(7, 4), (3, fewer)]));
        assert!(
            matches!(refused, Err(BuildError::Rewrite { node: 3 })),
            "{refused:?}"
        );
    }
    assert_eq!(
        all,
        of(&[(3, 2), (5, 1), (7, 4)]),
        "a refused plan changes nothing"
    );
    Ok(())
}
