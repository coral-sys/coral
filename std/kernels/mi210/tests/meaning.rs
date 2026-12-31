//! **What the contracts say by meaning**, where the recorded words and the pins would say nothing,
//! or only "changed": the masked cells against the block's size, one buffer for one recorded
//! address, a step that the split pair cannot do, and, from the kernels' own sources, the launch of
//! the add and norm, which no record has, and the places of the sampler's settings.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{self, Maker, Paged, GROUP, KV_WRITE, PAIR, PREFIX, ROTARY, UNIFIED};
use common::recorded::{numbers, recorded, slots, Recorded, Said, Word};
use common::step::Step;
use coral_kernel_mi210::catalog::masked_family;
use coral_kernel_mi210::contracts::rows::{add_norm::add_norm_split, rope_rows::rope, sample::sampler};
use coral_plan_schema::binary::{constant, Binary, BinaryUse};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use std::collections::{BTreeMap, BTreeSet};

/// The number of the buffer that the contract calls `name`.
fn buffer(of: &Paged, name: &str) -> u64 {
    of.buffers
        .iter()
        .find(|b| b.1 == name)
        .unwrap_or_else(|| panic!("{}: no buffer {name}", of.name()))
        .0
         .0
}

/// Where `view` is not the values that a row's block loads past the row. By vLLM's sources a block
/// of `block` rows loads its request's positions up to that of its last row, or to the request's
/// end, and multiplies those past a row by 0. For a block's first row the view names exactly these,
/// for the others at least these. One request has `own` rows and up to 1,000 positions before them.
fn unlike_the_block(
    view: &ViewWire,
    [lens, starts]: [u64; 2],
    block: i64,
    own: i64,
) -> Vec<String> {
    let mut out = vec![];
    for len in [own, own + 1, own + 1000] {
        let step = Step {
            params: BTreeMap::new(),
            words: BTreeMap::from([(lens, vec![len]), (starts, vec![0, own])]),
        };
        for t in 0..own {
            let (last, place) = (len - own + t, t % block);
            let loaded: Vec<i64> = (last + 1..(last + block - place).min(len)).collect();
            let near = (last - 2 * block).max(0)..(last + 2 * block).min(len);
            let named: Vec<i64> = near
                .filter(|&j| {
                    view.guards
                        .iter()
                        .all(|g| step.value(g, &[t, j, 0, 0, j / 16, j % 16]) >= 0)
                })
                .collect();
            if loaded.iter().any(|j| !named.contains(j)) || (place == 0 && named != loaded) {
                out.push(format!(
                    "row {t} of {own}, {len} positions: loads {loaded:?}, masked {named:?}"
                ));
            }
        }
    }
    out
}

/// The masked cells of the kernels over the pool are what another row of the block needs. Planted:
/// a mask of one position less, one of none, and one of a position more.
#[test]
fn the_masked_cells_are_what_the_rest_of_the_block_needs() {
    // The two attentions, each with the constant that says how many rows a block has, and a class
    // where it is served.
    for (make, rows, name, class) in [
        (PREFIX, 0..2, "BLOCK_M", (1, 384)),
        (UNIFIED, 0..2, "BLOCK_Q", (32, 128)),
    ] {
        for n in rows {
            let of = make(n, class.0, class.1).expect("a row");
            let (build, words) = (of.builds[0], [buffer(&of, "lens"), buffer(&of, "starts")]);
            let block = constant(build, name) as i64;
            let views = masked_family(build.entry, class.1, class.0)
                .expect("a served kernel")
                .expect("masked cells")
                .1;
            let [view] = &views[..] else {
                panic!("{}: {} lists of masked cells", of.name(), views.len())
            };
            for own in [1, block - 1, block, 2 * block + 3] {
                assert_eq!(
                    unlike_the_block(view, words, block, own),
                    Vec::<String>::new(),
                    "{}",
                    build.entry
                );
            }
            let past = view
                .guards
                .iter()
                .position(|g| g.linear.constant == block - 1)
                .expect("the guard of the last row");
            for other in [block - 2, 0, block] {
                let mut view = view.clone();
                view.guards[past].linear.constant = other;
                let said = unlike_the_block(&view, words, block, 2 * block + 3);
                assert!(
                    !said.is_empty(),
                    "{}: a mask of {other} positions passes",
                    build.entry
                );
            }
        }
    }
}

/// **Beside a picture a block loads as far as the farthest group of its rows goes**, and the masked
/// cells of a row are the values among these that lie behind its own group; none that the row reads
/// is among them. One request has five tokens, a picture of 256 places and forty tokens behind it,
/// so there are blocks that begin before the picture and that go on after it.
#[test]
fn the_masked_cells_beside_a_picture_lie_behind_the_rows_own_group() {
    let of = GROUP(0, 32, 320).expect("a row");
    let build = of.builds[0];
    let views = masked_family(build.entry, 320, 32)
        .expect("a served kernel")
        .expect("masked cells")
        .1;
    let [view] = &views[..] else {
        panic!("{} lists of masked cells", views.len())
    };
    let (own, picture, block) = (301, 5..261, constant(build, "BLOCK_Q") as i64);
    let behind = |t: i64| {
        if picture.contains(&t) {
            picture.end
        } else {
            t + 1
        }
    };
    let [listed, starts, high] = ["listed", "starts", "high"].map(|name| buffer(&of, name));
    let words = [
        (listed, vec![own]),
        (starts, vec![0, own]),
        (high, (0..own).map(behind).collect()),
    ];
    let step = Step {
        params: BTreeMap::new(),
        words: BTreeMap::from(words),
    };
    let mut loaded = 0;
    for t in 0..own {
        let first = t - t % block;
        let far = (first..(first + block).min(own))
            .map(behind)
            .max()
            .expect("a block has a row");
        for j in 0..own {
            let masked = view
                .guards
                .iter()
                .all(|g| step.value(g, &[t, j, 0, 0, j / 16, j % 16]) >= 0);
            assert!(
                !masked || j >= behind(t),
                "row {t} reads place {j}, and it is masked"
            );
            assert!(
                masked || j < behind(t) || j >= far,
                "row {t} gets place {j} from its block, and it is not masked"
            );
            loaded += u32::from(j >= behind(t) && j < far);
        }
    }
    assert!(loaded > 256, "{loaded} values of other rows are loaded");
}

/// A pointer that a launch gives a slot: the address that was recorded there (`b` or `m` for the
/// two kinds of regions, its number, the byte), and the contract's name of the buffer.
#[derive(Clone, Debug)]
struct Pointer {
    slot: String,
    address: String,
    name: &'static str,
}

/// The region of the pool among the recorded ones: K and V are two places of one buffer.
const POOL: u64 = 3;

/// The pointers of `launch`, of `build`, beside those of a recorded launch.
fn pointers(
    build: &Binary,
    launch: &LaunchWire,
    buffers: &[(u64, &'static str)],
    of: &Recorded,
) -> Vec<Pointer> {
    let said = slots(build, launch, &|_| Ok(None)).unwrap_or_else(|why| panic!("{why}"));
    let mut out = vec![];
    // The word as it stands says which kind of region it is; the shared reader leaves that out.
    let words = of
        .given("args")
        .words
        .into_iter()
        .zip(of.field("args").split(';'));
    for ((slot, said), (word, text)) in said.into_iter().zip(words) {
        let (Said::Pool { buffer, .. }, Word::Buffer { region, from, .. }) = (said, word) else {
            continue;
        };
        if region != POOL {
            let of = buffers.iter().find(|b| b.0 == buffer);
            let name = of
                .unwrap_or_else(|| panic!("{}: no buffer {buffer}", build.entry))
                .1;
            let kind = text.split(':').next().unwrap_or_default();
            out.push(Pointer {
                slot: format!("{}, {slot}", build.entry),
                address: format!("{kind}:{region}:{from}"),
                name,
            });
        }
    }
    out
}

/// Each two pointers that one recorded address and one name of a buffer do not tell alike.
fn unlike_the_record(all: &[Pointer]) -> Vec<String> {
    let two = all
        .iter()
        .enumerate()
        .flat_map(|(i, a)| all[i + 1..].iter().map(move |b| (a, b)));
    two.filter(|(a, b)| (a.address == b.address) != (a.name == b.name))
        .map(|(a, b)| {
            format!(
                "{} is `{}` at {}, {} is `{}` at {}",
                a.slot, a.name, a.address, b.slot, b.name, b.address
            )
        })
        .collect()
}

/// The slots that say themselves which buffer they take: were two exchanged on both sides of a
/// link, the addresses would still agree.
const SAID_BY_THE_SLOT: [(&str, &str); 4] = [
    ("cos_out", "cos"),
    ("sin_out", "sin"),
    ("segm_max_ptr", "max"),
    ("segm_expsum_ptr", "sum"),
];

/// The pointers of `all` that such a slot does not get by its name.
fn unlike_the_slot(all: &[Pointer]) -> Vec<String> {
    let wrong = |g: &&Pointer| {
        let slot = g.slot.rsplit(", ").next().unwrap_or_default();
        SAID_BY_THE_SLOT
            .iter()
            .any(|(s, name)| *s == slot && *name != g.name)
    };
    all.iter()
        .filter(wrong)
        .map(|g| format!("{} is `{}`", g.slot, g.name))
        .collect()
}

/// The recorded program of a launch, and its step: the plan, the rank and the class.
fn program(of: &Recorded) -> [&'static str; 3] {
    ["plan", "rank", "class"].map(|name| of.field(name))
}

/// The contract's launch of a recorded line, `change` made to it first, as [`pointers`].
fn of_line(
    make: Maker,
    of: &Recorded,
    change: fn(&'static Binary, &mut LaunchWire),
) -> Vec<Pointer> {
    // Column `rows` counts the requests, column `tokens` the rows.
    let (entry, requests, rows) = (of.field("entry"), of.number("rows"), of.number("tokens"));
    // The served builds of the attentions have the marks on K and V, `_r32`; the recorded ones do
    // not, and take the same arguments.
    let is = |b: &Binary| b.entry == entry || b.entry.strip_suffix("_r32") == Some(entry);
    let mut rows = (0..).map_while(|n| make(n, requests, rows));
    let row = rows
        .find(|p| p.builds.iter().any(|b| is(b)))
        .unwrap_or_else(|| panic!("no row of the build {entry}"));
    let (launch, build) = row.launches().find(|(_, b)| is(b)).expect("the launch");
    let mut launch = launch.clone();
    change(build, &mut launch);
    pointers(
        build,
        &launch,
        &row.buffers
            .iter()
            .map(|b| (b.0 .0, b.1))
            .collect::<Vec<_>>(),
        of,
    )
}

/// Exchanges what a launch gives two slots, if its build has them.
fn exchange(build: &Binary, launch: &mut LaunchWire, two: [&str; 2]) {
    let at = |name| build.params.iter().position(|p| p.name == name);
    if let [Some(a), Some(b)] = two.map(at) {
        launch.args.swap(a, b);
    }
}

const TURN: &str = include_str!("data/rotary_launch_words.tsv");
const PAIRS: &str = include_str!("data/split_kv_launch_words.tsv");

/// The recorded pairs of the split attention, a decode with its reduce, and how many are told
/// unlike.
fn pairs(change: fn(&'static Binary, &mut LaunchWire)) -> (usize, Vec<String>) {
    let (decodes, reduces): (Vec<Recorded>, Vec<Recorded>) = recorded(PAIRS)
        .into_iter()
        .partition(|l| l.field("entry").starts_with("vua_decode_"));
    let mut said = vec![];
    for d in &decodes {
        let reduce = reduces
            .iter()
            .find(|r| program(r) == program(d))
            .expect("its reduce");
        let both = [of_line(PAIR, d, change), of_line(PAIR, reduce, change)].concat();
        said.extend(
            unlike_the_record(&both)
                .into_iter()
                .chain(unlike_the_slot(&both)),
        );
    }
    (decodes.len(), said)
}

/// The recorded turns, each with the gather that writes its two rows of the table, and how many are
/// told unlike.
fn turns(change: fn(&'static Binary, &mut LaunchWire)) -> (usize, Vec<String>) {
    let (all, gathers) = (
        recorded(TURN),
        recorded(include_str!("data/rope_rows_launch_words.tsv")),
    );
    let mut said = vec![];
    for turn in &all {
        let gather = gathers
            .iter()
            .find(|g| program(g) == program(turn))
            .expect("its gather");
        let variant =
            rope::variant(0, paged::ROWS, gather.number("tokens") as usize).expect("a row");
        let (build, contract) = (
            common::build(gather.field("entry")),
            variant.contract().expect("a contract"),
        );
        let mut launch = contract.events[0].launches[0].clone();
        change(build, &mut launch);
        let names: Vec<_> = variant
            .buffers()
            .expect("its buffers")
            .iter()
            .map(|b| (b.0 .0, b.1))
            .collect();
        let both = [
            of_line(ROTARY, turn, change),
            pointers(build, &launch, &names, gather),
        ]
        .concat();
        said.extend(
            unlike_the_record(&both)
                .into_iter()
                .chain(unlike_the_slot(&both)),
        );
    }
    (all.len(), said)
}

/// Where one address was recorded in two slots the contract gives both one buffer, and where two
/// were it gives two: within each launch, from the decode of a pair to its reduce, and from the
/// gather of the cos and sin rows, whose slots say which is which, to the turn.
#[test]
fn one_recorded_address_is_one_buffer() {
    let alone = [
        (include_str!("data/attention_launch_words.tsv"), UNIFIED),
        (include_str!("data/pfx_launch_words.tsv"), PREFIX),
        (include_str!("data/kv_write_launch_words.tsv"), KV_WRITE),
    ];
    for (table, make) in alone {
        for line in recorded(table) {
            let all = of_line(make, &line, |_, _| ());
            assert!(all.len() > 2, "{line:?}: {all:?}");
            assert_eq!(unlike_the_record(&all), Vec::<String>::new(), "{line:?}");
        }
    }
    // 8 decode classes on two ranks at two layers; 17 one-GPU classes and 24 two-GPU classes on two
    // ranks.
    assert_eq!(pairs(|_, _| ()), (2 * 8 * 2, vec![]));
    assert_eq!(turns(|_, _| ()), (17 + 2 * 24, vec![]));
}

/// Planted: two pointers of one launch exchanged, which leaves every word's bytes as they were.
/// Each recorded launch says it.
#[test]
fn an_exchanged_buffer_is_named() {
    let of_the_reduce = |(n, said): (usize, Vec<String>)| {
        assert!(
            said.len() >= n && said[0].contains("segm_max_ptr") && said[0].contains("`sum`"),
            "{said:?}"
        );
    };
    of_the_reduce(pairs(|b, l| {
        if b.entry.starts_with("vua_reduce_") {
            exchange(b, l, ["segm_max_ptr", "segm_expsum_ptr"]);
        }
    }));
    for change in [
        (|b, l| exchange(b, l, ["in_ptr1", "in_ptr2"])) as fn(&'static Binary, &mut LaunchWire),
        |b, l| exchange(b, l, ["cos_out", "sin_out"]),
    ] {
        let (n, said) = turns(change);
        assert!(
            said.len() >= n && said[0].contains("`cos`") && said[0].contains("`sin`"),
            "{said:?}"
        );
    }
}

/// Planted: the same exchange on both sides of a link, so that every address has one name still.
/// The slots' own names say it.
#[test]
fn an_exchange_on_both_sides_is_named_by_the_slots() {
    let (n, said) = turns(|b, l| {
        exchange(b, l, ["in_ptr1", "in_ptr2"]);
        exchange(b, l, ["cos_out", "sin_out"]);
    });
    assert_eq!(said.len(), 2 * n, "{said:?}");
    assert!(said.iter().all(|s| s.contains("_out is `")), "{said:?}");
    let (n, said) = pairs(|b, l| exchange(b, l, ["segm_max_ptr", "segm_expsum_ptr"]));
    assert_eq!(said.len(), 4 * n, "{said:?}");
}

/// The split pair gives every request one block, so a step with two rows of one request is not one
/// that it can do. The contract's own facts refuse it, one of them and no other; the step with a
/// row for each of two requests holds them all.
#[test]
fn two_rows_of_one_request_are_no_step_of_the_split_pair() {
    let of = |n| PAIR(n, 2, 2);
    // The first row is for steps of one row.
    let all: Vec<Paged> = (1..).map_while(of).collect();
    assert!(all.len() > 3, "{} rows", all.len());
    for pair in all {
        let step = |requests, lens: [i64; 2], starts: [i64; 3]| Step {
            params: BTreeMap::from([
                (paged::PAGES.0, 4),
                (paged::ROWS.0, 2),
                (paged::REQUESTS.0, requests),
                (paged::SLOTS.0, 2),
            ]),
            words: BTreeMap::from([
                (buffer(&pair, "lens"), lens.to_vec()),
                (buffer(&pair, "starts"), starts.to_vec()),
                (buffer(&pair, "table"), vec![0; 2 * 8192]),
            ]),
        };
        let facts: Vec<&AssertWire> = pair
            .contract
            .events
            .iter()
            .flat_map(|e| &e.int_pre)
            .collect();
        let false_of = |s: &Step| {
            facts
                .iter()
                .filter(|f| !s.holds(f))
                .map(|f| (*f).clone())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            false_of(&step(2, [10, 7], [0, 1, 2])),
            BTreeSet::new(),
            "{}: a step of two requests",
            pair.name()
        );
        let refusing = false_of(&step(1, [10, 0], [0, 2, 2]));
        assert_eq!(
            refusing.len(),
            1,
            "{}: two rows of one request: {refusing:?}",
            pair.name()
        );
    }
}

/// The launch of the generated add and norm, slot by slot from its source, `k_5727e995.py`: it adds
/// what `in_ptr0` and `in_ptr1` hold for each row, multiplies the norm by `in_ptr2`, and stores
/// that to `out_ptr1` and the sum to `out_ptr2`. A block takes a row.
#[test]
fn the_add_and_norm_is_launched_as_its_source_reads_and_stores() -> Result<(), &'static str> {
    for rows in [1, 33, 2048] {
        let variant = add_norm_split::variant(0, paged::ROWS, rows)?;
        let (contract, names) = (variant.contract()?, variant.buffers()?);
        let (launch, build) = (
            &contract.events[0].launches[0],
            common::build(variant.entries()?[0]),
        );
        let named = |(slot, said): (&'static str, Said)| match said {
            Said::Pool { buffer, from: 0 } => (
                slot,
                names
                    .iter()
                    .find(|b| b.0 .0 == buffer)
                    .map_or("no buffer", |b| b.1)
                    .to_string(),
            ),
            Said::Number { value, width: 4 } => (slot, value.to_string()),
            other => (slot, format!("{other:?}")),
        };
        let said = slots(build, launch, &|_| Ok(None)).unwrap_or_else(|why| panic!("{why}"));
        let rows_said = rows.to_string();
        let want = [
            ("in_ptr0", "a"),
            ("in_ptr1", "b"),
            ("in_ptr2", "w"),
            ("out_ptr1", "y"),
            ("out_ptr2", "sum"),
            ("xnumel", &rows_said),
            ("r0_numel", "4096"),
            ("global_scratch", "Null"),
            ("profile_scratch", "Null"),
        ];
        let said: Vec<_> = said.into_iter().map(named).collect();
        assert_eq!(said, want.map(|(slot, holds)| (slot, holds.to_string())));
        assert_eq!(
            (numbers(&launch.grid), numbers(&launch.block)),
            (Ok(vec![rows as i64, 1, 1]), Ok(vec![512, 1, 1]))
        );
    }
    Ok(())
}

/// The kernel takes top-p and min-p from two of a pick's settings words. The contract's facts bound
/// the words at the same two places: a top-p of 0 keeps no token and is refused, a min-p of 0 is
/// accepted, and neither may be above 1.
#[test]
fn the_samplers_settings_stand_where_its_source_reads_them() {
    let path = format!(
        "{}/kernels/gfx90a/src/sample.cuh",
        env!("CARGO_MANIFEST_DIR")
    );
    let source = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let place = |name: &str| {
        let start = format!("s.{name} = sample_setting(w[");
        let all: Vec<&str> = source
            .lines()
            .filter_map(|l| l.trim().strip_prefix(start.as_str()))
            .collect();
        let [one] = all[..] else {
            panic!("{name} is read at {} places", all.len())
        };
        one.split(']')
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .expect("a place")
    };
    let rows: Vec<_> = (0..)
        .map_while(|n| sampler::variant(n, paged::REQUESTS, 8, paged::ROWS).ok())
        .collect();
    assert!(rows.len() > 1, "{} rows", rows.len());
    for row in rows {
        assert_eq!((row.TOP_P, row.MIN_P), (place("top_p"), place("min_p")));
        let (contract, names) = (
            row.contract().expect("a contract"),
            row.buffers().expect("its buffers"),
        );
        let facts: Vec<&AssertWire> = contract.events.iter().flat_map(|e| &e.int_pre).collect();
        let refusing = |top_p: f32, min_p: f32| {
            let mut settings = vec![0; 7];
            settings[place("top_p")] = i64::from(top_p.to_bits());
            settings[place("min_p")] = i64::from(min_p.to_bits());
            let words = |b: &(BufferIxWire, &'static str, BinaryUse, Option<u64>)| {
                if b.1 == "words" {
                    settings.clone()
                } else {
                    vec![0]
                }
            };
            let step = Step {
                params: BTreeMap::from([(paged::REQUESTS.0, 1), (paged::ROWS.0, 1)]),
                words: names.iter().map(|b| (b.0 .0, words(b))).collect(),
            };
            facts.iter().filter(|f| !step.holds(f)).count()
        };
        assert_eq!([refusing(1.0, 0.0), refusing(0.5, 1.0)], [0, 0]);
        assert_eq!(
            [refusing(0.0, 0.5), refusing(1.5, 0.5), refusing(0.5, 1.5)],
            [1, 1, 1]
        );
    }
}
