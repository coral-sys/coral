//! A pool of 3 pages of 64 bytes with a cache of two rows of 8 bytes in each page, and a kernel
//! that loads 8 bytes of it at a place that the plan fixes, like a kernel that reads the end of
//! page 0 for an entry that says "none". Another buffer has 100 bytes. The load is accepted if the
//! store reserves page 0 and the load ends with it. Refused by name: the same load if nothing is
//! reserved, a load that runs on into page 1, one that starts before the pool, a reserved page that
//! nobody loads, two reserved pages, all pages reserved, a second cache whose buffer may have bytes
//! of the first, and the load from another buffer that has the pool's bytes.
use super::{ReservedPagesRefused, ReservedPagesCheck};
use coral_runtime_session_tables::ids::StoreShape;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{
    AffineData, AllocData, BindingData, BufferData, CellData, ContractData, DeploymentData,
    DeviceData, DeviceKindData, EventData, FrameData, LinearData, PlanData, PolicyData, UnitData,
    VarData, ViewData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx, StreamIx};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_plan_dataflow::values_kv_x::KvPoolLayoutData;
use coral_spec::model::value::WordKindData;

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// A load of eight bytes from buffer `b`: four at `at` and four after them. `by`: the word that
/// names the page, if there is one.
fn load(b: u64, at: i64, by: Option<WordData>) -> ViewData {
    load_times(b, at, by.map(|w| (64, w)))
}

/// The same, with the number of times that the word is counted.
fn load_times(b: u64, at: i64, by: Option<(i64, WordData)>) -> ViewData {
    let offset = LinearData {
        constant: at,
        terms: vec![(4, VarData::Dim(0))],
        stride_terms: vec![],
    };
    let words = by.into_iter().collect();
    ViewData {
        rank: 1,
        bounds: vec![number(2)],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(b),
            offset: affine(offset, words),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    }
}

/// One plan with one unit that makes these loads.
fn deployment(reads: Vec<ViewData>) -> DeploymentData {
    let none = || affine(number(0), vec![]);
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    let on = |bytes| AllocData {
        device: 0,
        tiles: vec![number(bytes)],
    };
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    let frame = FrameData {
        params: vec![(1, 9), (1, 1)],
        allocs: vec![on(192), on(100)],
        buffers: vec![buffer(0), buffer(1), buffer(0)],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Device {
                backend: "cpu:test".into(),
            },
            ordinal: 0,
        }],
        reference_graph: GraphData {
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
        },
        cert: vec![],
        contracts: vec![ContractData {
            events: vec![event],
            items: none(),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![PlanData {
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
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

/// A cache in buffer `b`, with pages of `pb` bytes.
fn cache(b: u64, pb: i64) -> (PagedCacheLayoutData, u32) {
    (
        PagedCacheLayoutData {
            layout: KvPoolLayoutData {
                pool: BufferIx(b),
                cell_width_bytes: 4,
                page_bytes: pb,
                row_bytes: 8,
                elements_per_row: 2,
                first_row_offset: 0,
            },
            rows_per_page: 2,
            places: 1,
        },
        3,
    )
}

/// What the check says of these loads if the store of all `caches` has 3 pages and reserves
/// `reserved_pages`.
fn said(
    reads: Vec<ViewData>,
    caches: &[(PagedCacheLayoutData, u32)],
    reserved_pages: u32,
) -> Result<(), ReservedPagesRefused> {
    let stores = (
        vec![StoreShape {
            units: 3,
            reserved_pages,
            parts: 1,
            rows: 1,
            width: 3,
            cells: 2,
            table: None,
            pass_rows: false,
        }],
        vec![0; caches.len()],
    );
    let (all, mut seen) = (
        ReservedPagesCheck {
            pools: caches,
            stores: &stores,
        },
        vec![false],
    );
    all.check_plan(&deployment(reads), 0, &mut seen)?;
    all.check_stores(&seen)
}

const SHORT: ReservedPagesRefused = ReservedPagesRefused::Short {
    plan: 0,
    unit: 0,
    store: 0,
};

#[test]
fn a_load_in_the_page_that_the_store_sets_aside_is_accepted() {
    let pool = [cache(0, 64)];
    assert_eq!(
        said(vec![load(0, 56, None)], &pool, 1),
        Ok(()),
        "the end of page 0"
    );
    assert_eq!(
        said(vec![load(0, 56, None), load(0, 0, None)], &pool, 1),
        Ok(())
    );
    // A store without such a reader reserves nothing: the check asks nothing of a load by a word of
    // memory, or from another buffer.
    let table = WordData {
        buffer: BufferIx(1),
        index: number(0),
        kind: WordKindData::I32,
    };
    assert_eq!(
        said(vec![load(0, 56, Some(table)), load(1, 0, None)], &pool, 0),
        Ok(())
    );
    assert_eq!(said(vec![], &pool, 0), Ok(()));
}

#[test]
fn a_load_that_a_request_may_have_is_refused() {
    let pool = [cache(0, 64)];
    assert_eq!(
        said(vec![load(0, 56, None)], &pool, 0),
        Err(SHORT),
        "nothing is set aside"
    );
    assert_eq!(
        said(vec![load(0, 60, None)], &pool, 1),
        Err(SHORT),
        "four bytes of page 1"
    );
    assert_eq!(
        said(vec![load(0, 64, None)], &pool, 1),
        Err(SHORT),
        "row 0 of page 1"
    );
    assert_eq!(
        said(vec![load(0, -4, None)], &pool, 1),
        Err(SHORT),
        "before the pool"
    );
}

/// A word that counts 0 times says nothing of the place, so the load goes by the plan alone.
#[test]
fn a_word_counted_zero_times_names_no_page() {
    let word = || WordData {
        buffer: BufferIx(1),
        index: number(0),
        kind: WordKindData::I32,
    };
    let pool = [cache(0, 64)];
    assert_eq!(
        said(vec![load_times(0, 64, Some((0, word())))], &pool, 1),
        Err(SHORT),
        "row 0 of page 1"
    );
    assert_eq!(
        said(vec![load_times(0, 56, Some((0, word())))], &pool, 0),
        Err(SHORT),
        "nothing is set aside"
    );
    assert_eq!(
        said(vec![load_times(0, 56, Some((0, word())))], &pool, 1),
        Ok(()),
        "the end of page 0"
    );
    assert_eq!(
        said(vec![load_times(0, 64, Some((1, word())))], &pool, 0),
        Ok(()),
        "a word that counts"
    );
}

/// The pool's bytes under another name: page 1 is a request's, whichever buffer the kernel gets it
/// as.
#[test]
fn a_load_of_another_buffer_over_the_pool_is_refused() {
    let shared = |cache| {
        Err(ReservedPagesRefused::Shared {
            plan: 0,
            unit: 0,
            cache,
        })
    };
    let pool = [cache(0, 64)];
    assert_eq!(said(vec![load(2, 64, None)], &pool, 0), shared(0));
    assert_eq!(
        said(vec![load(0, 56, None), load(2, 0, None)], &pool, 1),
        shared(0),
        "in page 0 too"
    );
    assert_eq!(
        said(vec![load(2, 64, None)], &[cache(1, 32), cache(0, 64)], 0),
        shared(1),
        "the second cache's"
    );
    assert_eq!(
        said(vec![load(1, 0, None)], &pool, 0),
        Ok(()),
        "a buffer of its own"
    );
    assert_eq!(
        said(vec![load(3, 0, None)], &pool, 0),
        shared(0),
        "one that the plan does not have"
    );
}

/// The guards of the load do not count: they leave points out, and the kernel's author wrote them.
#[test]
fn a_load_with_a_guard_is_asked_at_every_point_of_its_box() {
    let mut far = load(0, 56, None);
    far.bounds[0] = number(3);
    far.guards.push(affine(
        LinearData {
            constant: 1,
            terms: vec![(-1, VarData::Dim(0))],
            stride_terms: vec![],
        },
        vec![],
    ));
    assert_eq!(said(vec![far], &[cache(0, 64)], 1), Err(SHORT));
}

#[test]
fn a_page_that_nobody_loads_is_not_set_aside() {
    let pool = [cache(0, 64)];
    assert_eq!(
        said(vec![], &pool, 1),
        Err(ReservedPagesRefused::Unused { store: 0 })
    );
    assert_eq!(
        said(vec![load(0, 56, None)], &pool, 2),
        Err(ReservedPagesRefused::Pages { store: 0 }),
        "two of them"
    );
    assert_eq!(
        said(vec![load(0, 56, None)], &pool, 3),
        Err(ReservedPagesRefused::Pages { store: 0 }),
        "all"
    );
}

#[test]
fn another_cache_has_no_byte_of_the_loaded_buffer() {
    let shared = |cache| {
        Err(ReservedPagesRefused::Shared {
            plan: 0,
            unit: 0,
            cache,
        })
    };
    let last = || vec![load(0, 56, None)];
    assert_eq!(
        said(last(), &[cache(0, 64), cache(1, 32)], 1),
        Ok(()),
        "an allocation of its own"
    );
    assert_eq!(
        said(last(), &[cache(0, 64), cache(0, 64)], 1),
        Ok(()),
        "keys and values in one buffer"
    );
    assert_eq!(
        said(last(), &[cache(0, 64), cache(2, 64)], 1),
        shared(1),
        "another buffer over the same bytes"
    );
    // For each cache of the buffer the check uses that cache's page size and its own store's
    // reserved pages.
    assert_eq!(
        said(last(), &[cache(0, 64), cache(0, 32)], 1),
        Err(SHORT),
        "a smaller page of the other"
    );
    let stores = (
        vec![1, 0]
            .into_iter()
            .map(|reserved_pages| StoreShape {
                units: 3,
                reserved_pages,
                parts: 1,
                rows: 1,
                width: 3,
                cells: 2,
                table: None,
                pass_rows: false,
            })
            .collect(),
        vec![0, 1],
    );
    let two = ReservedPagesCheck {
        pools: &[cache(0, 64), cache(0, 64)],
        stores: &stores,
    };
    let short = ReservedPagesRefused::Short {
        plan: 0,
        unit: 0,
        store: 1,
    };
    assert_eq!(
        two.check_plan(&deployment(last()), 0, &mut vec![false; 2]),
        Err(short),
        "a second store there that sets nothing aside"
    );
}

/// Four bytes of the pool at `4 b + step p + 8 i`, for `b`, `p` and `i` below `most`, where
/// `guards` hold. A guard gives how often the word counts, how often `p` and `i` count, and a
/// constant, and it holds if the sum is at least 0. The word is the first of buffer 1.
fn where_of(most: [i64; 3], step: i64, guards: &[(i64, i64, i64, i64)]) -> ViewData {
    let word = || WordData {
        buffer: BufferIx(1),
        index: number(0),
        kind: WordKindData::I32,
    };
    let guard = |(times, p, i, more): &(i64, i64, i64, i64)| {
        let terms = vec![(*p, VarData::Dim(1)), (*i, VarData::Dim(2))];
        affine(
            LinearData {
                constant: *more,
                terms,
                stride_terms: vec![],
            },
            vec![(*times, word())],
        )
    };
    let terms = vec![
        (4, VarData::Dim(0)),
        (step, VarData::Dim(1)),
        (8, VarData::Dim(2)),
    ];
    let offset = affine(
        LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        },
        vec![],
    );
    ViewData {
        rank: 3,
        bounds: most.map(number).to_vec(),
        guards: guards.iter().map(guard).collect(),
        cells: vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    }
}

/// Eight bytes of a row of the pool: row `i` of 2, in page `p` of 3.
fn row_where(guards: &[(i64, i64, i64, i64)]) -> ViewData {
    where_of([2, 3, 2], 64, guards)
}

/// **A row that a word of memory names by guards is not loaded by the plan alone**: `word <= 2 p +
/// i` and `2 p + i <= word` leave only the row that the word names, as a word in the offset does. A
/// store with only such a reader reserves nothing, and a load of page 0's last row beside it is
/// still checked.
#[test]
fn a_row_that_a_word_names_from_both_sides_is_the_words() {
    let named = || row_where(&[(-1, 2, 1, 0), (1, -2, -1, 0)]);
    let pool = [cache(0, 64)];
    assert_eq!(said(vec![named()], &pool, 0), Ok(()));
    assert_eq!(
        said(vec![row_where(&[(1, -2, -1, 0), (-1, 2, 1, 0)])], &pool, 0),
        Ok(()),
        "in the other order"
    );
    assert_eq!(
        said(vec![named(), load(0, 56, None)], &pool, 1),
        Ok(()),
        "the end of page 0 beside it"
    );
    assert_eq!(
        said(vec![named(), load(0, 56, None)], &pool, 0),
        Err(SHORT),
        "which is not set aside"
    );
}

/// **If one condition is missing, the guards name no row**: each of these loads reads rows of pages
/// that a request may have.
#[test]
fn a_guard_that_leaves_pages_open_names_none() {
    let pool = [cache(0, 64)];
    for (guards, what) in [
        (&[][..], "no guard"),
        (&[(-1, 2, 1, 0)], "every row from the word's on"),
        (&[(1, -2, -1, 0)], "every row up to the word's"),
        (&[(-1, 2, 1, 1), (1, -2, -1, 1)], "a band of rows about it"),
        (&[(-1, 2, 1, 0), (-1, 2, 1, 0)], "one side twice"),
        (&[(0, 2, 1, 0), (0, -2, -1, 0)], "a word counted 0 times"),
        (
            &[(-1, 0, 1, 0), (1, 0, -1, 0)],
            "the row in the page alone: that one of every page",
        ),
        (&[(-1, 0, 0, 0), (1, 0, 0, 0)], "a word alone"),
        (&[(-1, 2, 1, 0), (1, -1, -1, 0)], "two sides of two things"),
    ] {
        for reserved_pages in [0, 1] {
            assert_eq!(
                said(vec![row_where(guards)], &pool, reserved_pages),
                Err(SHORT),
                "{what}, {reserved_pages} set aside"
            );
        }
    }
}

/// **The word names one page, and all that is loaded lies in it.** Refused: a load that reaches
/// beyond the page that its word names, though both sides of the equality are there, and a load
/// from a page that no word chooses.
#[test]
fn a_word_names_one_page_and_no_more() {
    let pool = [cache(0, 64)];
    let row = [(-1, 2, 1, 0), (1, -2, -1, 0)];
    let page = [(-1, 1, 0, 0), (1, -1, 0, 0)];
    for (load, what) in [
        (where_of([2, 3, 2], 128, &row), "a step of two pages"),
        (
            where_of([17, 3, 2], 64, &row),
            "more bytes behind the row than a page has",
        ),
        (
            where_of([2, 1, 24], 64, &page),
            "a word for a page that is the only one, and the rows of all of them",
        ),
    ] {
        for reserved_pages in [0, 1] {
            assert_eq!(
                said(vec![load.clone()], &pool, reserved_pages),
                Err(SHORT),
                "{what}, {reserved_pages} set aside"
            );
        }
    }
    // The same if the bound of the page is 1 by a sum whose terms add nothing: a parameter counted
    // 0 times, and a coordinate.
    for more in [VarData::Param(ParamIx(0)), VarData::Dim(0)] {
        let mut one = where_of([2, 1, 2], 64, &row);
        one.bounds[1].terms = vec![(0, more)];
        assert_eq!(
            said(vec![one], &pool, 0),
            Err(SHORT),
            "a bound that is always 1"
        );
    }
    // A parameter may count the pages if it can be above 1.
    let pages = |k, reserved_pages| {
        let mut one = where_of([2, 0, 2], 64, &row);
        one.bounds[1].terms = vec![(1, VarData::Param(ParamIx(k)))];
        said(vec![one], &pool, reserved_pages)
    };
    assert_eq!(pages(0, 0), Ok(()), "up to 9 pages");
    assert_eq!(pages(1, 0), Err(SHORT), "one page at the most");
    // Two rows of page 0, of which a word names one. No word names the page, so it has to be
    // reserved.
    assert_eq!(
        said(vec![where_of([2, 1, 2], 64, &row)], &pool, 0),
        Err(SHORT),
        "a row of page 0"
    );
    assert_eq!(
        said(vec![where_of([2, 1, 2], 64, &row)], &pool, 1),
        Ok(()),
        "which is set aside"
    );
}

/// Two words of an offset may cancel each other, and then the load goes by the plan alone. So a
/// load from a cache's buffer may have only one word that counts.
#[test]
fn two_words_in_an_offset_name_no_page() {
    let word = |at| WordData {
        buffer: BufferIx(1),
        index: number(at),
        kind: WordKindData::I32,
    };
    let twice = |b, words: [(i64, WordData); 2]| {
        let mut v = load(b, 64, None);
        v.cells[0].offset.words = words.into();
        v
    };
    let pool = [cache(0, 64)];
    let words = Err(ReservedPagesRefused::Words {
        plan: 0,
        unit: 0,
        store: 0,
    });
    for reserved_pages in [0, 1] {
        assert_eq!(
            said(
                vec![twice(0, [(64, word(0)), (-64, word(0))])],
                &pool,
                reserved_pages
            ),
            words,
            "they cancel"
        );
        assert_eq!(
            said(
                vec![twice(0, [(64, word(0)), (4, word(1))])],
                &pool,
                reserved_pages
            ),
            words,
            "two places"
        );
    }
    // Three cases that a search for equal words would miss: the index written in another way, three
    // words, and another kind over the same bytes.
    let spelled = |terms| WordData {
        index: LinearData { terms, ..number(0) },
        ..word(0)
    };
    let kind = WordData {
        kind: WordKindData::U32,
        ..word(0)
    };
    for (more, what) in [
        (
            vec![
                (1, spelled(vec![])),
                (-1, spelled(vec![(0, VarData::Dim(0))])),
            ],
            "one index in two spellings",
        ),
        (
            vec![(1, word(0)), (1, word(0)), (-2, word(0))],
            "three words",
        ),
        (vec![(1, word(0)), (-1, kind)], "two kinds"),
    ] {
        for reserved_pages in [0, 1] {
            let mut v = load(0, 64, None);
            v.cells[0].offset.words = more.clone();
            assert_eq!(said(vec![v], &pool, reserved_pages), words, "{what}");
        }
    }
    assert_eq!(
        said(vec![twice(0, [(64, word(0)), (0, word(0))])], &pool, 0),
        Ok(()),
        "one that counts"
    );
    assert_eq!(
        said(vec![twice(1, [(64, word(0)), (-64, word(0))])], &pool, 0),
        Ok(()),
        "a buffer of its own"
    );
    let shared = Err(ReservedPagesRefused::Shared {
        plan: 0,
        unit: 0,
        cache: 0,
    });
    assert_eq!(
        said(vec![twice(2, [(64, word(0)), (-64, word(0))])], &pool, 0),
        shared,
        "the pool by another name"
    );
}

/// **A guard whose sum moves with more than its one word fixes no page**: in each case both sides
/// are there, and the page is still free.
#[test]
fn a_guard_that_moves_with_more_than_its_word_names_no_page() {
    type Change = fn(&mut ViewData);
    let cases: [(&str, Change); 6] = [
        ("a second word that takes the first one away", |v| {
            for g in &mut v.guards {
                let (times, word) = g.words[0].clone();
                g.words.push((-times, word));
            }
        }),
        ("a word that the page finds", |v| {
            v.guards
                .iter_mut()
                .for_each(|g| g.words[0].1.index.terms.push((1, VarData::Dim(1))));
        }),
        ("a word that a digit of the item finds", |v| {
            v.guards
                .iter_mut()
                .for_each(|g| g.words[0].1.index.terms.push((1, VarData::ItemDiv(1))));
        }),
        ("a free coordinate that makes up for the page", |v| {
            v.rank = 4;
            v.guards[0].linear.terms.push((-1, VarData::Dim(3)));
            v.guards[1].linear.terms.push((1, VarData::Dim(3)));
            v.bounds.push(number(5));
        }),
        ("the page counted twice, once each way", |v| {
            v.guards[0].linear.terms.push((-2, VarData::Dim(1)));
            v.guards[1].linear.terms.push((2, VarData::Dim(1)));
        }),
        ("a stride in the load", |v| {
            v.cells[0].offset.linear.stride_terms.push((1, 0))
        }),
    ];
    for (what, change) in cases {
        for reserved_pages in [0, 1] {
            let mut load = row_where(&[(-1, 2, 1, 0), (1, -2, -1, 0)]);
            change(&mut load);
            assert_eq!(
                said(vec![load], &[cache(0, 64)], reserved_pages),
                Err(SHORT),
                "{what}, {reserved_pages} set aside"
            );
        }
    }
}
