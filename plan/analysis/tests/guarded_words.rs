//! Bounds that a guard gives, on the two lists of a sorted expert layer (made up; the sizes are
//! small).
//!
//! `order[m]`, for `m < 16`, names a token below `n = 2 * T`, or holds the mark `n` where no token
//! stands. `expert[b]`, for `b < 4`, names one of three experts for the block `b` of four places,
//! or holds -1 from the first unused block on. `used[0]` is the number of places in use. An expert
//! that got no token has no block, which no fact here rules out.
//!
//! The write puts a token's two bytes at the place `order[m]`; the read loads the eight bytes of
//! the block's expert.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::{CheckExecutor, Sequential};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_analysis::contract_check::{check_contract, LEAVES_BUFFER, UNWRITTEN_WORD};
use coral_plan_analysis::int_lists::{collect_unit_writes, CAUSE_WRITE_AT_WORD};
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_analysis::reach_sound;
use coral_spec::model::value::WordKindData;

/// `check_reaching_src` with the lists of `d`'s events made for it, as a start makes them.
fn check_reaching_src<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    reach_sound::check_reaching_src(d, &lists, hands, steps)
}

const ORDER: u64 = 0;
const EXPERT: u64 = 1;
const USED: u64 = 2;
const TOKENS: u64 = 3;
const WEIGHTS: u64 = 4;

fn lin(c: i64, ts: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms: ts,
        stride_terms: vec![],
    }
}

fn con(c: i64) -> LinearData {
    lin(c, vec![])
}

/// `c + 2 * T`.
fn tokens(c: i64) -> LinearData {
    lin(c, vec![(2, VarData::Param(ParamIx(0)))])
}

fn word(b: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

fn at(b: u64, x: VarData) -> WordData {
    word(b, lin(0, vec![(1, x)]))
}

fn term(l: LinearData, k: i64, w: WordData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![(k, w)],
    }
}

fn dim(k: u64) -> VarData {
    VarData::Dim(k)
}

/// `used[0] + c - 4 * x`.
fn in_use(c: i64, x: VarData) -> AffineData {
    term(lin(c, vec![(-4, x)]), 1, word(USED, con(0)))
}

/// `c + n - order[x]`.
fn a_token(c: i64, x: VarData) -> AffineData {
    term(tokens(c), -1, at(ORDER, x))
}

fn all(n: i64, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![con(n)],
        guards,
        conclusion,
    }
}

/// The fact that a block in use names an expert.
const NAMES_ONE: usize = 5;

/// What the sort leaves: `0 <= order <= n`, `-1 <= expert <= 2`, `used <= 16`, and `0 <= expert[b]`
/// for a block in use.
fn facts() -> Vec<AssertData> {
    vec![
        all(16, vec![], term(con(0), 1, at(ORDER, dim(0)))),
        all(16, vec![], a_token(0, dim(0))),
        all(4, vec![], term(con(1), 1, at(EXPERT, dim(0)))),
        all(4, vec![], term(con(2), -1, at(EXPERT, dim(0)))),
        all(1, vec![], term(con(16), -1, at(USED, dim(0)))),
        all(
            4,
            vec![in_use(-1, dim(0))],
            term(con(0), 1, at(EXPERT, dim(0))),
        ),
    ]
}

/// A view of two coordinates, below `n` and `len`, whose byte is `coordinate 1 + k * w` in buffer
/// `b`.
fn view(n: i64, len: i64, guards: Vec<AffineData>, b: u64, k: i64, w: WordData) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(b),
        offset: term(lin(0, vec![(1, dim(1))]), k, w),
        width: 1,
    };
    ViewData {
        rank: 2,
        bounds: vec![con(n), con(len)],
        guards,
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: con(0),
    }
}

/// The write of the tokens, under `guards`.
fn write(guards: Vec<AffineData>) -> ViewData {
    view(16, 2, guards, TOKENS, 2, at(ORDER, dim(0)))
}

/// The read of the experts' weights by block, under `guards`.
fn read(guards: Vec<AffineData>) -> ViewData {
    view(4, 8, guards, WEIGHTS, 8, at(EXPERT, dim(0)))
}

/// The same read with the block as the view's last coordinate, after a place of its own: the fact's
/// coordinate 0 is the view's coordinate 2.
fn read_block_last(guards: Vec<AffineData>) -> ViewData {
    let mut v = view(1, 8, guards, WEIGHTS, 8, at(EXPERT, dim(2)));
    v.rank = 3;
    v.bounds.push(con(4));
    v
}

fn good_write() -> ViewData {
    write(vec![a_token(-1, dim(0))])
}

fn good_read() -> ViewData {
    read(vec![in_use(-1, dim(0))])
}

/// One plan of one unit of one event, whose facts hold at the plan's entry. `T` is 1 to 4.
fn deployment(r: ViewData, w: ViewData, pre: Vec<AssertData>) -> DeploymentData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let srcs = (0..pre.len() as u64).map(SrcData::Entry).collect();
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![r],
        writes: vec![w],
        int_pre: pre.clone(),
        int_post: vec![],
    };
    let none = || AffineData {
        linear: con(0),
        words: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: none(),
            item_index: none(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![EventFactSourcesData { srcs }],
    };
    let tiles = vec![
        con(64),
        con(16),
        con(4),
        lin(0, vec![(4, VarData::Param(ParamIx(0)))]),
        con(24),
    ];
    let frame = FrameData {
        params: vec![(1, 4)],
        buffers: (0..tiles.len() as u64)
            .map(|t| BufferData {
                alloc: 0,
                first: t,
                count: 1,
            })
            .collect(),
        allocs: vec![AllocData { device: 0, tiles }],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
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
            items: AffineData {
                linear: con(1),
                words: vec![],
            },
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![PlanData {
            units: vec![unit],
            streams: 1,
            entry: pre,
            exit: vec![],
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

fn contract(r: ViewData, w: ViewData, pre: Vec<AssertData>) -> Result<(), Refusal> {
    check_contract(&deployment(r, w, pre), PlanIx(0), UnitIx(0), &mut 0)
}

/// The refusal that a view may leave its buffer: the buffer, and 0 for the read or 1 for the write.
/// `None`: accepted. Any other refusal is the error.
fn leaves(r: ViewData, w: ViewData, pre: Vec<AssertData>) -> Result<Option<(u64, i64)>, Refusal> {
    match contract(r, w, pre) {
        Ok(()) => Ok(None),
        Err(Refusal::Failed {
            rule: Rule::Contract,
            cause,
            site: Site {
                buffer: Some(b), ..
            },
            values,
        }) if cause == LEAVES_BUFFER => Ok(Some((b.0, values[1]))),
        Err(e) => Err(e),
    }
}

/// How the integer pass refuses the write; `None`: accepted. A refusal by another rule is the
/// error.
fn pass(w: ViewData, pre: Vec<AssertData>) -> Result<Option<&'static str>, Refusal> {
    match check_reaching_src(&deployment(good_read(), w, pre), &Sequential, &mut 0) {
        Ok(()) => Ok(None),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            ..
        }) => Ok(Some(cause)),
        Err(e) => Err(e),
    }
}

#[test]
fn the_sorted_layer_is_accepted() {
    assert_eq!(leaves(good_read(), good_write(), facts()), Ok(None));
    assert_eq!(
        leaves(
            read_block_last(vec![in_use(-1, dim(2))]),
            good_write(),
            facts()
        ),
        Ok(None)
    );
    assert_eq!(pass(good_write(), facts()), Ok(None));
}

#[test]
fn the_write_is_listed_as_its_whole_buffer() {
    let d = deployment(good_read(), good_write(), facts());
    let lists =
        collect_unit_writes(&d.plans[0], &d.contracts, &mut 0).expect("the write is listed");
    assert_eq!(lists[0].writes, vec![TOKENS as usize]);
}

// ---------------------------------------------------------------- The mark `n`
/// The facts alone admit the mark, one token past the end; so does a guard that admits it.
#[test]
fn the_mark_is_no_token() {
    for guards in [vec![], vec![a_token(0, dim(0))]] {
        assert_eq!(
            leaves(good_read(), write(guards.clone()), facts()),
            Ok(Some((TOKENS, 1)))
        );
        assert_eq!(pass(write(guards), facts()), Ok(Some(CAUSE_WRITE_AT_WORD)));
    }
}

/// A guard says nothing of another entry, of another table, or in the other direction.
#[test]
fn a_guard_bounds_its_own_word_only() {
    let other_table = term(tokens(-1), -1, word(EXPERT, con(0)));
    // Place 0 may hold the same token as place `m` in some memory; the guard still says nothing of
    // place `m`.
    let first_place = term(tokens(-1), -1, word(ORDER, con(0)));
    let from_below = term(tokens(-1), 1, at(ORDER, dim(0)));
    for g in [a_token(-1, dim(1)), first_place, other_table, from_below] {
        assert_eq!(
            leaves(good_read(), write(vec![g.clone()]), facts()),
            Ok(Some((TOKENS, 1)))
        );
        assert_eq!(pass(write(vec![g]), facts()), Ok(Some(CAUSE_WRITE_AT_WORD)));
    }
}

// Not judged here: `order[0] == order[1]`, two tokens written to one place. Both writes stay in the
// buffer, and a list holds whole buffers. The rule for a unit's outputs asks for a fact that the
// tokens are pairwise distinct (`coral-plan-units`, `one_output`, `ELEMENTS_MEET`).

/// The guard gives the upper end only: without `0 <= order[m]` the write may start before the
/// buffer.
#[test]
fn a_guard_from_above_gives_no_lower_end() {
    let mut pre = facts();
    pre[0] = all(16, vec![], term(con(1), 1, at(ORDER, dim(0))));
    assert_eq!(
        leaves(good_read(), good_write(), pre),
        Ok(Some((TOKENS, 1)))
    );
}

// ---------------------------------------------------------------- The unused blocks' -1
/// Without the guard, or with one that admits the first unused block, the block may hold -1.
#[test]
fn an_unused_block_names_no_expert() {
    for guards in [vec![], vec![in_use(0, dim(0))]] {
        assert_eq!(
            leaves(read(guards), good_write(), facts()),
            Ok(Some((WEIGHTS, 0)))
        );
    }
    for guards in [vec![], vec![in_use(-1, dim(0))]] {
        assert_eq!(
            leaves(read_block_last(guards), good_write(), facts()),
            Ok(Some((WEIGHTS, 0)))
        );
    }
}

/// The guard must speak of the block that is read, and of the table `used`.
#[test]
fn a_guard_on_another_block_is_no_guard() {
    let other_table = term(lin(-1, vec![(-4, dim(0))]), 1, word(ORDER, con(0)));
    for g in [in_use(-1, dim(1)), other_table] {
        assert_eq!(
            leaves(read(vec![g]), good_write(), facts()),
            Ok(Some((WEIGHTS, 0)))
        );
    }
}

/// The guard alone gives nothing: the fact ties it to the expert's number.
#[test]
fn a_guard_without_its_fact_gives_nothing() {
    let mut pre = facts();
    pre.remove(NAMES_ONE);
    assert_eq!(
        leaves(good_read(), good_write(), pre),
        Ok(Some((WEIGHTS, 0)))
    );
}

// ---------------------------------------------------------------- Both ends from the view's own
// guards
/// `c + k * w >= 0`.
fn from_zero(c: i64, k: i64, w: WordData) -> AffineData {
    term(con(c), k, w)
}

/// The sort's facts, but for `order` only that its words are written: they are at least -5, which
/// bounds neither end.
fn order_written() -> Vec<AssertData> {
    let mut pre = facts().split_off(2);
    pre.push(all(16, vec![], from_zero(5, 1, at(ORDER, dim(0)))));
    pre
}

/// A view that asks `0 <= order[m]` and `order[m] <= n - 1` itself needs no fact of the word's
/// range: where a guard fails it touches nothing. A guard on something else beside them, as "this
/// token has a state" is, takes nothing away.
#[test]
fn two_guards_bound_a_word_that_no_fact_bounds() {
    let (low, up) = (from_zero(0, 1, at(ORDER, dim(0))), a_token(-1, dim(0)));
    for guards in [
        vec![low.clone(), up.clone()],
        vec![up.clone(), low.clone()],
        vec![in_use(-1, dim(0)), low, up],
    ] {
        assert_eq!(
            leaves(good_read(), write(guards.clone()), order_written()),
            Ok(None)
        );
        assert_eq!(pass(write(guards), order_written()), Ok(None));
    }
}

/// Each planted lower guard leaves the word unbounded from below: none at all, on another table's
/// word, on the same table at another place, times a factor, from the other side, and one that
/// admits -1.
#[test]
fn a_lower_guard_bounds_its_own_word_only() {
    let own = at(ORDER, dim(0));
    let planted = [
        ("none", None),
        ("another table", Some(from_zero(0, 1, at(EXPERT, dim(0))))),
        ("place 0", Some(from_zero(0, 1, word(ORDER, con(0))))),
        ("another place", Some(from_zero(0, 1, at(ORDER, dim(1))))),
        ("a factor", Some(from_zero(0, 2, own.clone()))),
        ("the other side", Some(from_zero(0, -1, own.clone()))),
        ("one that admits -1", Some(from_zero(1, 1, own))),
    ];
    for (what, low) in planted {
        let guards: Vec<_> = low.into_iter().chain([a_token(-1, dim(0))]).collect();
        assert_eq!(
            leaves(good_read(), write(guards.clone()), order_written()),
            Ok(Some((TOKENS, 1))),
            "{what}"
        );
        assert_eq!(
            pass(write(guards), order_written()),
            Ok(Some(CAUSE_WRITE_AT_WORD)),
            "{what}"
        );
    }
}

/// The guards say where a written word may point, not that the word is written: without any fact of
/// it the view is refused.
#[test]
fn guards_do_not_say_that_a_word_is_written() {
    let guards = vec![from_zero(0, 1, at(ORDER, dim(0))), a_token(-1, dim(0))];
    match leaves(good_read(), write(guards), facts().split_off(2)) {
        Err(Refusal::Failed {
            rule: Rule::Contract,
            cause,
            ..
        }) => assert_eq!(cause, UNWRITTEN_WORD),
        other => panic!("{other:?}"),
    }
}
