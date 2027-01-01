//! A contract that finds a place by a word of a plugin's table is refused by name
//! (`check_no_plugin_index`), wherever the word stands; one that reads the word as data, or loads a
//! word of the same buffer outside the table, is not. And a launch that reads the table gives
//! results of real numbers alone (`check_reader`), each refusal for its own reason.
use coral_plan_dataflow::plugin_words::{
    by_memory, check_no_plugin_index, check_reader, real_formats, TableBytes, PLUGIN_INDEX,
    PLUGIN_READER,
};
use coral_plan_ir::data::*;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;

/// The buffer that holds the plugin's table, behind an engine's table of 16 bytes.
const BLOCK: u64 = 7;
/// Another buffer, such as a store of pages.
const PAGES: u64 = 3;
/// The plugin's table: bytes 16 to 24 of the block, two 32-bit words.
const TABLE: [TableBytes; 1] = [(BLOCK, 16, 24)];

fn frame() -> FrameData {
    FrameData {
        // One parameter, the rows: 1 or 2.
        params: vec![(1, 2)],
        allocs: vec![],
        buffers: vec![],
    }
}

fn zero() -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn number() -> AffineData {
    AffineData {
        linear: zero(),
        words: vec![],
    }
}

/// A term that loads word `at` plus the view's first coordinate of `buffer`.
fn loading(buffer: u64, at: i64) -> AffineData {
    AffineData {
        linear: zero(),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(buffer),
                index: LinearData {
                    constant: at,
                    terms: vec![(1, VarData::Dim(0))],
                    stride_terms: vec![],
                },
                kind: WordKindData::I32,
            },
        )],
    }
}

fn cell(buffer: u64, offset: AffineData) -> CellData {
    CellData {
        buffer: BufferIx(buffer),
        offset,
        width: 4,
    }
}

/// A view of as many points as the rows.
fn view(cells: Vec<CellData>) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(0)))],
            stride_terms: vec![],
        }],
        guards: vec![],
        cells,
        write_units: vec![],
        codec: 0,
        lane: zero(),
    }
}

/// A contract of one event that reads `read`.
fn reading(read: ViewData) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![read],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: number(),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn asked(k: &ContractData) -> Result<(), &'static str> {
    check_no_plugin_index(k, &frame(), &TABLE)
}

#[test]
fn a_page_found_by_a_word_of_the_table_is_refused() {
    let k = reading(view(vec![cell(PAGES, loading(BLOCK, 4))]));
    assert_eq!(asked(&k), Err(PLUGIN_INDEX));
}

#[test]
fn a_count_of_items_by_a_word_of_the_table_is_refused() {
    let mut k = reading(view(vec![cell(PAGES, number())]));
    k.items = loading(BLOCK, 4);
    assert_eq!(asked(&k), Err(PLUGIN_INDEX), "no coordinate bounds it");
}

#[test]
fn a_guard_by_a_word_of_the_table_is_refused() {
    let mut v = view(vec![cell(PAGES, number())]);
    v.guards = vec![loading(BLOCK, 5)];
    assert_eq!(asked(&reading(v)), Err(PLUGIN_INDEX), "its last word");
}

#[test]
fn reading_the_table_as_data_is_left_free() {
    let k = reading(view(vec![cell(BLOCK, number())]));
    assert_eq!(asked(&k), Ok(()));
}

/// The engine's table before the plugin's, words 0 to 3 of the same buffer: words 0 and 1, and 2
/// and 3, at most, for one or two rows.
#[test]
fn a_word_of_the_engines_table_in_the_same_buffer_is_left_to_the_other_checks() {
    for at in [0, 2] {
        let k = reading(view(vec![cell(PAGES, loading(BLOCK, at))]));
        assert_eq!(asked(&k), Ok(()), "words {at} and {}", at + 1);
    }
    let k = reading(view(vec![cell(PAGES, loading(BLOCK, 3))]));
    assert_eq!(asked(&k), Err(PLUGIN_INDEX), "words 3 and 4");
    let k = reading(view(vec![cell(PAGES, loading(PAGES, 4))]));
    assert_eq!(asked(&k), Ok(()), "another buffer");
    assert_eq!(check_no_plugin_index(&k, &frame(), &[]), Ok(()), "no table");
}

/// Every other place of a contract where a word may stand, one at a time.
#[test]
fn a_word_of_the_table_is_refused_wherever_it_stands() {
    let plain = || view(vec![cell(PAGES, number())]);
    let word = || loading(BLOCK, 4);
    let port = || PortData {
        view: plain(),
        members: number(),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = || OutputData {
        view: plain(),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    };
    let pin = || PinData {
        guards: vec![word()],
        count: zero(),
    };
    let node = |len, args| BodyNodeData { op: 0, args, len };
    type Change = Box<dyn Fn(&mut ContractData)>;
    let changes: Vec<(&str, Change)> = vec![
        ("a write unit", {
            let mut v = plain();
            v.write_units = vec![cell(PAGES, word())];
            Box::new(move |k| k.events[0].writes = vec![v.clone()])
        }),
        ("a count of members", {
            let p = PortData {
                members: word(),
                ..port()
            };
            Box::new(move |k| k.inputs = vec![p.clone()])
        }),
        ("a zero guard", {
            let p = PortData {
                zero: vec![word()],
                ..port()
            };
            Box::new(move |k| k.inputs = vec![p.clone()])
        }),
        ("a pin of an input", {
            let p = PortData {
                pin: Some(pin()),
                ..port()
            };
            Box::new(move |k| k.inputs = vec![p.clone()])
        }),
        ("a body node's length", {
            let n = node(word(), vec![]);
            Box::new(move |k| k.body = vec![n.clone()])
        }),
        ("where a carry goes on", {
            let carry = OperandData::Carry {
                init: 0,
                body: 0,
                cont: word(),
            };
            let n = node(number(), vec![carry]);
            Box::new(move |k| k.body = vec![n.clone()])
        }),
        ("a live guard", {
            let o = OutputData {
                live: vec![word()],
                ..output()
            };
            Box::new(move |k| k.outputs = vec![o.clone()])
        }),
        ("a pin of an output", {
            let o = OutputData {
                pin: Some(pin()),
                ..output()
            };
            Box::new(move |k| k.outputs = vec![o.clone()])
        }),
    ];
    for (place, change) in changes {
        let mut k = reading(plain());
        assert_eq!(asked(&k), Ok(()), "without the word");
        change(&mut k);
        assert_eq!(asked(&k), Err(PLUGIN_INDEX), "{place}");
    }
}

/// The buffer of the result, and the one of scratch memory.
const RESULT: u64 = 4;
const SCRATCH: u64 = 5;
/// The numbers of the formats: the first is `coral/f32`.
const F32: u64 = 0;
const I32: u64 = 1;

/// A contract whose one event, on device 1, reads the table and writes `to`, and whose one output
/// has `source` and the format `codec` in the buffer of the result.
fn reader(to: &[u64], source: OperandData, codec: u64) -> ContractData {
    let written = |b: &u64| ViewData {
        write_units: vec![cell(*b, number())],
        ..view(vec![cell(*b, number())])
    };
    let mut k = reading(view(vec![cell(BLOCK, number16())]));
    k.events[0].launches = vec![LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }];
    k.events[0].writes = to.iter().map(written).collect();
    k.outputs = vec![OutputData {
        view: ViewData {
            codec,
            ..written(&RESULT)
        },
        source,
        live: vec![],
        pin: None,
    }];
    k
}

/// The first byte of the table.
fn number16() -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 16,
            ..zero()
        },
        words: vec![],
    }
}

fn judged(k: &ContractData) -> Result<Vec<u64>, &'static str> {
    check_reader(k, &frame(), &TABLE, &[0], &[F32])
}

#[test]
fn a_reader_that_gives_a_result_of_real_numbers_is_let_through() {
    let k = reader(&[RESULT], OperandData::Body(0), F32);
    assert_eq!(
        judged(&k),
        Ok(vec![RESULT]),
        "nobody may find a place by it"
    );
}

/// The word copied into scratch, from where a later launch could find a place by it.
#[test]
fn a_reader_that_writes_scratch_is_refused() {
    for to in [&[SCRATCH][..], &[RESULT, SCRATCH]] {
        let k = reader(to, OperandData::Body(0), F32);
        assert_eq!(judged(&k), Err(PLUGIN_READER), "{to:?}");
    }
}

/// A copy of the table that calls itself an output: its source is an input.
#[test]
fn a_reader_whose_output_is_a_copy_is_refused() {
    let k = reader(&[RESULT], OperandData::Input(0), F32);
    assert_eq!(judged(&k), Err(PLUGIN_READER));
}

#[test]
fn a_reader_that_gives_whole_numbers_is_refused() {
    let k = reader(&[RESULT], OperandData::Body(0), I32);
    assert_eq!(judged(&k), Err(PLUGIN_READER));
}

#[test]
fn a_reader_on_the_host_is_refused() {
    let mut k = reader(&[RESULT], OperandData::Body(0), F32);
    k.events[0].launches[0].device = 0;
    assert_eq!(judged(&k), Err(PLUGIN_READER));
}

/// The same launches are free where they do not read the table.
#[test]
fn a_launch_that_does_not_read_the_table_is_asked_nothing() {
    let mut k = reader(&[SCRATCH], OperandData::Input(0), I32);
    k.events[0].reads = vec![view(vec![cell(BLOCK, number())])];
    assert_eq!(judged(&k), Ok(vec![]), "the engine's table before it");
    k.events[0].reads = vec![view(vec![cell(BLOCK, loading(PAGES, 0))])];
    assert_eq!(
        judged(&k),
        Err(PLUGIN_READER),
        "no bound says where it reads"
    );
}

/// A format that nobody listed is no format of real numbers, also where its name is near.
#[test]
fn the_formats_of_real_numbers_are_a_list() {
    let format = |id: &str, attributes: Vec<u64>| RegisteredSpec {
        id: id.to_string(),
        attributes,
    };
    let all = [
        format("coral/i32", vec![]),
        format("coral/f32", vec![]),
        format("external/f32", vec![]),
        format("coral/bf16", vec![]),
        format("coral/f32", vec![1]),
    ];
    assert_eq!(real_formats(&all), vec![1, 3]);
}

/// A view that nothing bounds, here by a parameter that the plan does not have: a word in the
/// table's buffer may be the table's, and one in another buffer is not.
#[test]
fn a_view_without_a_bound_is_refused_for_words_of_the_tables_buffer_alone() {
    let no_bound = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(9)))],
        stride_terms: vec![],
    };
    let over = |buffer: u64, at: i64| ViewData {
        bounds: vec![no_bound.clone()],
        ..view(vec![cell(PAGES, loading(buffer, at))])
    };
    assert_eq!(asked(&reading(over(BLOCK, 0))), Err(PLUGIN_INDEX));
    assert_eq!(asked(&reading(over(PAGES, 0))), Ok(()));
}

/// A frame of two allocations, the first of four tiles, with `buffers`: the allocation, the first
/// tile and how many.
fn laid(buffers: &[(u64, u64, u64)]) -> FrameData {
    FrameData {
        buffers: buffers
            .iter()
            .map(|&(alloc, first, count)| BufferData {
                alloc,
                first,
                count,
            })
            .collect(),
        ..frame()
    }
}

/// **Two buffers may name one memory**: the table's places are taken under every number. One that
/// begins with the same tile has the same bytes, and one that begins with another is taken whole.
#[test]
fn a_place_of_the_table_is_taken_under_every_number_of_its_memory() {
    let f = laid(&[
        (0, 0, 2), // the table's
        (0, 0, 1), // begins with the same tile
        (0, 1, 2), // begins with its second tile
        (0, 2, 2), // behind it
        (1, 0, 2), // another allocation
        (0, 1, 0), // no tile, but inside it: counted, on the safe side
    ]);
    let at = vec![(0, 16, 24)];
    let ts = by_memory(&f, at);
    for (b, want) in [
        (0, Some((0, 16, 24))),
        (1, Some((1, 16, 24))),
        (2, Some((2, 0, i64::MAX))),
        (3, None),
        (4, None),
        (5, Some((5, 0, i64::MAX))),
    ] {
        let found: Vec<_> = ts.iter().filter(|t| t.0 == b).collect();
        assert_eq!(found.first().copied().copied(), want, "buffer {b}");
        assert!(found.iter().all(|t| Some(**t) == want), "buffer {b}");
    }
}

/// An index and a reader by the other number are caught as by the table's own.
#[test]
fn a_contract_that_names_the_table_by_another_number_is_refused() {
    let f = laid(&[(0, 0, 2), (0, 0, 1), (0, 1, 1), (0, 3, 1)]);
    let ts = by_memory(&f, vec![(0, 16, 24)]);
    for (b, refused) in [(0, true), (1, true), (2, true), (3, false)] {
        let by_word = reading(view(vec![cell(PAGES, loading(b, 4))]));
        let index = check_no_plugin_index(&by_word, &f, &ts);
        let want = if refused { Err(PLUGIN_INDEX) } else { Ok(()) };
        assert_eq!(index, want, "an index by buffer {b}");
        let mut copies = reader(&[SCRATCH], OperandData::Body(0), F32);
        copies.events[0].reads = vec![view(vec![cell(b, number16())])];
        let read = check_reader(&copies, &f, &ts, &[0], &[F32]);
        let want = if refused {
            Err(PLUGIN_READER)
        } else {
            Ok(vec![])
        };
        assert_eq!(read, want, "a reader by buffer {b}");
    }
}
