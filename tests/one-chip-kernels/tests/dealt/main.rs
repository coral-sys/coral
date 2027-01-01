//! **A contract of the dealt form says of the one value what another text says of it**: of what
//! each result is computed, down to the bytes of its operands, and what the launch reads, writes,
//! asks and promises. Where an operator has the same sizes as over eight ranks, the other text is
//! the contract over all ranks (`ranks_alike` and `ranks_layers` hold that one against its own
//! second text): the eight copies of a value are laid on one, and every rank's result has to be the
//! one value. For the store, the attention and the uncut products it is a text of one chip
//! ([`texts`]).
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../ranks_alike/renamed.rs"]
mod renamed;
mod texts;

use coral_kernel_tpu::contracts::dealt::{
    dealt_last_norm, dealt_add, dealt_angles, dealt_attend, dealt_embed, dealt_experts,
    dealt_latent_in, dealt_norm, dealt_picked_head, dealt_picked_head_greedy, dealt_product,
    dealt_head, dealt_head_greedy, dealt_products, dealt_products_summed, dealt_routes,
};
use coral_kernel_tpu::contracts::ranks::experts::{all_experts_shared, all_routes};
use coral_kernel_tpu::contracts::ranks::{
    all_adds, all_embeds, all_heads_greedy, all_heads_once, all_feeds_once, all_norms,
    all_picked_heads_sampled, all_heads_sampled, all_products, all_products_summed,
};
use coral_kernel_tpu::pools::dealt::{PAGES, PART_BYTES, REQUESTS, STEPS, STEPS_OF_FEW};
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::data::*;
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::BufferIxWire;
use renamed::renamed;
use std::collections::{BTreeMap, BTreeSet};

/// What a contract says, by the names of its buffers.
#[derive(PartialEq, Eq, Debug)]
struct Said {
    /// Each result with the expression that it is computed by.
    results: BTreeSet<String>,
    reads: BTreeSet<String>,
    writes: BTreeSet<String>,
    asks: BTreeSet<String>,
    promises: BTreeSet<String>,
    items: String,
    buffers: BTreeSet<String>,
}

/// A name of the contract over all ranks, for the value that the dealt form has once, if it is in
/// `once`; every other name as it is.
fn as_one<'a>(name: &'a str, once: &[&str]) -> &'a str {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if once.contains(&stem) {
        stem
    } else {
        name
    }
}

/// The operand `o`, written out: a port with its view, or a node with its operands.
fn written(d: &DeclaredWire, c: &ContractWire, o: &OperandWire) -> String {
    match o {
        OperandWire::Input(i) => {
            let own = &c.inputs[*i as usize];
            let of = &c.inputs[own.mirror.unwrap_or(*i) as usize];
            format!("{:?}", (&of.view, &of.members, &of.zero, &of.pin))
        }
        OperandWire::Body(n) => {
            let n = &c.body[*n as usize];
            let args: Vec<_> = n.args.iter().map(|a| written(d, c, a)).collect();
            let (op, len) = (&d.ops[n.op as usize], &n.len);
            format!("{op:?} of {len:?} ({})", args.join(", "))
        }
        other => panic!("{other:?}"),
    }
}

/// A number for each name, the same in every contract.
fn number(name: &str) -> BufferIxWire {
    let n = name.bytes().fold(7_u64, |n, b| {
        n.wrapping_mul(1_000_003).wrapping_add(b.into())
    });
    BufferIxWire(n)
}

/// What `d` says, with the names in `once` for the copies of all ranks.
fn said(d: &DeclaredWire, once: &[&str]) -> Said {
    let name = |b: BufferIxWire| as_one(d.buffers[b.0 as usize].name, once);
    let mut c = d.contract.clone();
    renamed(&mut c, &|b| number(name(b)));
    let results = c.outputs.iter().map(|o| {
        let by = written(d, &c, &o.source);
        format!("{:?} := {by}", (&o.view, &o.live, &o.pin))
    });
    let e = &c.events[0];
    let views = |all: &[ViewWire]| all.iter().map(|v| format!("{v:?}")).collect();
    let facts = |all: &[AssertWire]| all.iter().map(|a| format!("{a:?}")).collect();
    let buffers = d.buffers.iter().map(|b| {
        let of = (b.bytes, b.requests, b.usage);
        format!("{} {of:?}", as_one(b.name, once))
    });
    Said {
        results: results.collect(),
        reads: views(&e.reads),
        writes: views(&e.writes),
        asks: facts(&e.int_pre),
        promises: facts(&e.int_post),
        items: format!("{:?}", c.items),
        buffers: buffers.collect(),
    }
}

/// `d` with what is said of the results of chips 1 to 7 left out: `beside1` to `beside7` of the
/// head whose tokens chip 0 has, `out1` to `out7` of that which gives them to all, and the picked
/// rows `k1` to `k7`, which the dealt head keeps on chip 0 alone.
fn on_chip_0(mut d: Said) -> Said {
    let others = || (1..8).flat_map(|k| ["beside", "out", "k"].map(|n| format!("{n}{k}")));
    let of: Vec<_> = others().map(|n| format!("{:?}", number(&n))).collect();
    for all in [&mut d.results, &mut d.writes, &mut d.promises] {
        all.retain(|s| !of.iter().any(|n| s.contains(n)));
    }
    let names: BTreeSet<_> = others().collect();
    d.buffers
        .retain(|b| !names.contains(b.split(' ').next().expect("a name")));
    d
}

/// Whether the head says nothing of what chips 1 to 7 give beside chip 0's results: `kept` and
/// seven arrays of tokens as long as the longest list, that nobody may read, no result and no
/// promise.
fn others_are_unread(d: &DeclaredWire, kept: &[&str]) -> bool {
    let own = said(d, &[]);
    let unread = |name: String| {
        let of = format!("{:?}", number(&name));
        let buffer = d.buffers.iter().find(|b| b.name == name);
        let mut all = own.results.iter().chain(&own.promises);
        !all.any(|s| s.contains(&of))
            && buffer.is_some_and(|b| {
                let long = format!("{:?}", b.bytes).contains(&(REQUESTS * 8).to_string());
                matches!(b.usage, BinaryUse::Unread) && (long || !name.starts_with("beside"))
            })
    };
    let of = |k| {
        kept.iter()
            .chain(&["beside"])
            .all(|n| unread(format!("{n}{k}")))
    };
    (1..8).all(of)
}

/// In what `one` and `other` differ, if they do.
fn differs(one: &Said, other: &Said) -> Option<&'static str> {
    [
        ("buffers", one.buffers != other.buffers),
        ("results", one.results != other.results),
        ("reads", one.reads != other.reads),
        ("writes", one.writes != other.writes),
        ("asks", one.asks != other.asks),
        ("promises", one.promises != other.promises),
        ("items", one.items != other.items),
    ]
    .into_iter()
    .find_map(|(what, differ)| differ.then_some(what))
}

/// The contract of a text at given sizes.
fn made(of: Result<DeclaredWire, coral_plan_contract_builders::WhyNot>) -> DeclaredWire {
    of.unwrap_or_else(|e| panic!("no contract at these sizes: {e:?}"))
}

/// A contract of the form, the other text, and the names whose copies of all ranks are one value.
type Pair = (
    &'static str,
    DeclaredWire,
    DeclaredWire,
    &'static [&'static str],
);

/// The operators that have the same sizes over eight ranks, at the steps for which there are both.
fn over_ranks() -> Vec<Pair> {
    let mut all: Vec<Pair> = vec![];
    for rows in [32, 512] {
        let n = [rows];
        all.extend([
            (
                "embedding",
                made(dealt_embed::said(0, &n)),
                made(all_embeds::said(1, &n)),
                &["table", "out"][..],
            ),
            (
                "norm",
                made(dealt_norm::said(0, &n)),
                made(all_norms::said(2, &n)),
                &["x", "w", "y"],
            ),
            (
                "sum of two",
                made(dealt_add::said(0, &n)),
                made(all_adds::said(4, &n)),
                &["a", "b", "y"],
            ),
            (
                "experts",
                made(dealt_experts::said(0, &n)),
                made(all_experts_shared::said(0, &n)),
                &["x", "ids", "weights", "out"],
            ),
            (
                "products cut over the chips",
                made(dealt_products::said(0, &n)),
                made(all_products::said(16, &n)),
                &["x"],
            ),
            (
                "their sum",
                made(dealt_products_summed::said(0, &n)),
                made(all_products_summed::said(8, &n)),
                &["y"],
            ),
            (
                "router",
                made(dealt_routes::said(0, &n)),
                made(all_routes::said(1, &n)),
                &["x", "weights"],
            ),
        ]);
    }
    all
}

/// The head, against that over ranks which gives its tokens to all chips. Chip 0's are the same.
fn heads() -> (DeclaredWire, DeclaredWire) {
    (
        made(dealt_head::said(0, &[32])),
        made(all_heads_sampled::said(2, &[32])),
    )
}

/// The operators that no text over ranks has at these sizes, at every step of the form.
fn over_one() -> Vec<Pair> {
    let mut all: Vec<Pair> = vec![];
    for step in STEPS {
        let (requests, rows) = (step.requests as i64, step.tokens as i64);
        let (n, pool) = ([rows], [rows, requests, PAGES as i64]);
        all.extend([
            (
                "cosines and sines",
                made(dealt_angles::said(0, &n)),
                made(texts::angles::said(0, &n)),
                &[][..],
            ),
            (
                "norm, turns and store of latents",
                made(dealt_latent_in::said(0, &pool)),
                made(texts::latent_in::said(0, &pool)),
                &[][..],
            ),
            (
                "attention over latents",
                made(dealt_attend::said(
                    u64::from(STEPS_OF_FEW.contains(step)),
                    &pool,
                )),
                made(texts::attend_latent::said(0, &pool)),
                &[],
            ),
        ]);
        for row in 0..3 {
            let one = made(dealt_product::said(row, &n));
            all.push(("product", one, made(texts::product::said(row, &n)), &[]));
        }
    }
    all
}

#[test]
fn each_contract_says_what_the_other_text_says() {
    let (ranks, one) = (over_ranks(), over_one());
    assert_eq!((ranks.len(), one.len()), (2 * 7, 10 * 6));
    for (name, dealt, other, once) in ranks.iter().chain(&one) {
        let (dealt, other) = (said(dealt, &[]), said(other, once));
        assert!(!dealt.results.is_empty());
        let why = differs(&dealt, &other);
        assert_eq!(why, None, "{name}: {dealt:#?} and not {other:#?}");
    }
}

/// **The head's tokens are those of the head over ranks, on chip 0 alone.**
#[test]
fn the_head_is_that_over_ranks_on_chip_0() {
    let (mut one, all) = heads();
    let (dealt, other) = (on_chip_0(said(&one, &[])), on_chip_0(said(&all, &["x"])));
    assert_eq!((dealt.results.len(), dealt.promises.len()), (1, 2));
    assert_eq!(
        differs(&dealt, &other),
        None,
        "{dealt:#?} and not {other:#?}"
    );
    assert!(others_are_unread(&one, &[]));
    // Planted: the head that gives its tokens to all; and a result of chip 3.
    assert!(!others_are_unread(&all, &[]));
    swapped(&mut one, "out0", "beside3");
    assert!(!others_are_unread(&one, &[]));
}

/// **The token of an earlier step is fed as over the other vocabulary**: the same contract, with
/// 102,400 words for 128,256.
#[test]
fn the_fed_token_is_that_of_the_other_vocabulary() {
    let to = |all: &BTreeSet<String>| -> BTreeSet<String> {
        let own = |s: &String| s.replace("128256", "102400").replace("128255", "102399");
        all.iter().map(own).collect()
    };
    for step in STEPS {
        let n = [step.tokens as i64, REQUESTS as i64];
        let (one, all) = (
            said(&made(all_feeds_once::said(4, &n)), &[]),
            said(&made(all_feeds_once::said(0, &n)), &[]),
        );
        assert_eq!(one.results.len(), 8);
        for (what, own, its, moved) in [
            ("results", &one.results, &all.results, true),
            ("reads", &one.reads, &all.reads, false),
            ("writes", &one.writes, &all.writes, false),
            ("asks", &one.asks, &all.asks, true),
            ("promises", &one.promises, &all.promises, true),
            ("buffers", &one.buffers, &all.buffers, false),
        ] {
            assert!(!own.is_empty(), "{what}");
            assert_eq!(*own, to(its), "{what}");
            // The other vocabulary's own words are seen.
            assert_eq!(own != its, moved, "{what}");
        }
        assert_eq!(one.items, all.items);
    }
}

/// `s` for `picks` picked rows of `rows`, where it was made for 32 of 512. Neither number is any
/// other size of the head's text.
fn at_sizes(s: &str, picks: i64, rows: i64) -> String {
    let mut s = s.to_owned();
    for (was, is) in [(512, rows), (32, picks)] {
        for end in [",", " }"] {
            let (was, is) = (
                format!("constant: {was}{end}"),
                format!("constant: {is}{end}"),
            );
            s = s.replace(&was, &is);
        }
    }
    s
}

/// The head over picked rows, against that over ranks, whose text is there for 32 picks of 512 rows
/// and here for 32 and for 256 of 512, of 1,024 and of 2,048. Chip 0 alone keeps its picked rows.
#[test]
fn the_picked_head_is_that_over_ranks() {
    let all = made(all_picked_heads_sampled::said(1, &[32, 512]));
    let other = on_chip_0(said(&all, &[]));
    let mut seen = 0;
    let sizes = [(0, 512), (1, 1_024), (2, 2_048)];
    for (row, rows, picks) in [32, 256]
        .into_iter()
        .flat_map(|p| sizes.map(|(row, rows)| (row, rows, p)))
    {
        let mut one = made(dealt_picked_head::said(row, &[picks, rows]));
        assert!(others_are_unread(&one, &["k"]));
        let dealt = on_chip_0(said(&one, &[]));
        let to = |all: &BTreeSet<String>| -> BTreeSet<String> {
            all.iter().map(|s| at_sizes(s, picks, rows)).collect()
        };
        for (what, own, its) in [
            ("results", &dealt.results, &other.results),
            ("reads", &dealt.reads, &other.reads),
            ("writes", &dealt.writes, &other.writes),
            ("asks", &dealt.asks, &other.asks),
            ("promises", &dealt.promises, &other.promises),
        ] {
            assert!(!own.is_empty());
            assert_eq!(*own, to(its), "{what} of {rows}");
            seen += 1;
        }
        assert_eq!(dealt.items, at_sizes(&other.items, picks, rows));
        // Planted: two chips' parts of the head exchanged.
        swapped(&mut one, "w3", "w5");
        assert_ne!(on_chip_0(said(&one, &[])).results, to(&other.results));
    }
    assert_eq!(seen, 30);
}

/// What `one` asks and `other` does not.
fn asked_beside(one: &Said, other: &Said) -> Vec<String> {
    one.asks.difference(&other.asks).cloned().collect()
}

/// **A greedy head is the head with the sampler, and asks one thing more**: that nobody draws. It
/// is the very fact by which Llama's two heads part, whose text is another one.
#[test]
fn a_greedy_head_asks_that_nobody_draws_and_nothing_else_is_new() {
    let mut pairs = vec![];
    for picks in [32, 64, 128, 256] {
        pairs.push((
            picks,
            made(dealt_head_greedy::said(0, &[picks])),
            made(dealt_head::said(0, &[picks])),
        ));
    }
    for (row, rows) in [(0, 512), (1, 1_024), (2, 2_048)] {
        for picks in [32, 256] {
            pairs.push((
                picks,
                made(dealt_picked_head_greedy::said(row, &[picks, rows])),
                made(dealt_picked_head::said(row, &[picks, rows])),
            ));
        }
    }
    assert_eq!(pairs.len(), 10);
    for (picks, greedy, whole) in &pairs {
        let llama = asked_beside(
            &said(&made(all_heads_greedy::said(0, &[*picks])), &[]),
            &said(&made(all_heads_once::said(0, &[*picks])), &[]),
        );
        let (own, other) = (said(greedy, &[]), said(whole, &[]));
        assert_eq!(asked_beside(&own, &other).len(), 1);
        assert_eq!(asked_beside(&own, &other), llama, "{picks}");
        assert_eq!(differs(&own, &other), Some("asks"));
        // Beside that one fact they say the same; planted: a greedy head that does not ask it.
        let mut lax = own;
        lax.asks.retain(|a| other.asks.contains(a));
        assert_eq!(differs(&lax, &other), None);
        assert!(asked_beside(&lax, &other).is_empty());
    }
}

/// **The last sum and norm say what the sum and the norm say one after the other**, and give the
/// one normed row on each chip. The other text is the join of the two over all ranks: what the norm
/// reads is the sum's expression.
#[test]
fn the_last_norm_is_the_sum_and_the_norm() {
    for rows in [512, 2_048] {
        let n = [rows];
        let last = made(dealt_last_norm::said(0, &n));
        let (sum, norm) = (
            said(&made(dealt_add::said(0, &n)), &[]),
            said(&made(dealt_norm::said(0, &n)), &[]),
        );
        let by = |s: &Said| {
            let one: Vec<_> = s.results.iter().collect();
            assert_eq!(one.len(), 1);
            one[0].split_once(" := ").expect("a result").1.to_owned()
        };
        // The port through which the norm reads its row is the first operand; the sum stands there.
        let whole = by(&norm);
        let (head, operands) = whole.split_once(" (").expect("operands");
        let weight = operands.rsplit_once(", (ViewWire").expect("a weight").1;
        let want = format!("{head} ({}, (ViewWire{weight}", by(&sum));
        let got = said(&last, &[]);
        assert_eq!(got.results.len(), 8);
        for r in &got.results {
            assert_eq!(r.split_once(" := ").expect("a result").1, want);
        }
        // Planted: the norm of one of its two rows alone.
        let mut bad = last.clone();
        let one = nodes(&mut bad, "coral/add")[0].args[0].clone();
        nodes(&mut bad, "coral/rms-norm")[0].args[0] = one;
        let bad = said(&bad, &[]);
        assert!(bad.results.iter().all(|r| !r.ends_with(&want)));
    }
}

/// The program of each contract gets every buffer that its text says it does, and the pool by
/// eight pointers in place of the other text's one.
#[test]
fn the_launch_names_every_buffer() {
    let (one, all) = heads();
    let head: Pair = ("head", one, all, &["x"]);
    for (name, dealt, other, once) in over_ranks().iter().chain(&over_one()).chain([&head]) {
        let args = |d: &DeclaredWire, once: &[&str]| -> BTreeMap<String, Vec<i64>> {
            let mut all: BTreeMap<String, Vec<i64>> = BTreeMap::new();
            for a in &d.contract.events[0].launches[0].args {
                let ArgWire::Ptr { buffer, offset } = a else {
                    panic!("{a:?}")
                };
                // What another chip gives beside chip 0's tokens stands where its own would.
                let of = as_one(d.buffers[buffer.0 as usize].name, once).replace("beside", "out");
                let at = offset.linear.constant;
                let all = all.entry(of).or_default();
                if !all.contains(&at) {
                    all.push(at);
                }
            }
            all
        };
        let (mut dealt, mut other) = (args(dealt, &[]), args(other, once));
        if let Some(pool) = dealt.remove("pool") {
            let parts: Vec<_> = (0..8).map(|k| k * PART_BYTES as i64).collect();
            assert_eq!(pool, parts, "{name}");
            assert_eq!(other.remove("pool"), Some(vec![0]), "{name}");
        }
        assert_eq!(dealt, other, "{name}");
    }
}

type Fault = (&'static str, &'static str, fn(&mut DeclaredWire));

/// The buffers `a` and `b` exchanged.
fn swapped(d: &mut DeclaredWire, a: &str, b: &str) {
    let at = |n: &str| {
        let own = d.buffers.iter().position(|b| b.name == n);
        BufferIxWire(own.expect(n) as u64)
    };
    let (a, b) = (at(a), at(b));
    renamed(&mut d.contract, &|x| match x {
        x if x == a => b,
        x if x == b => a,
        x => x,
    });
}

/// The nodes of operator `id`.
fn nodes<'a>(d: &'a mut DeclaredWire, id: &str) -> Vec<&'a mut BodyNodeWire> {
    let ops = &d.ops;
    let all = d.contract.body.iter_mut();
    all.filter(|n| format!("{:?}", ops[n.op as usize]).contains(&format!("\"{id}\"")))
        .collect()
}

/// **Planted**: each fault is seen, as what it is.
#[test]
fn a_wrong_contract_is_seen() {
    let angles: &[Fault] = &[
        ("the sines for the cosines", "results", |d| {
            swapped(d, "cos", "sin")
        }),
        ("the second half twice", "results", |d| {
            let halves = d.contract.outputs.iter().map(|o| o.source.clone());
            let halves: Vec<_> = halves.collect();
            d.contract.outputs[0].source = halves[1].clone();
        }),
        ("a position behind the table", "asks", |d| {
            d.contract.events[0].int_pre.pop();
        }),
    ];
    let store: &[Fault] = &[
        ("the key for the latent", "results", |d| {
            let kept: Vec<_> = (0..d.contract.outputs.len())
                .filter(|o| d.contract.outputs[*o].view.rank == 5)
                .collect();
            let [c, k] = kept[..] else { panic!("{kept:?}") };
            let latent = d.contract.outputs[c].source.clone();
            d.contract.outputs[c].source = d.contract.outputs[k].source.clone();
            d.contract.outputs[k].source = latent;
        }),
        ("sines for cosines", "results", |d| {
            nodes(d, "coral/rotate-pairs")[0].args.swap(1, 2)
        }),
        ("the free room written", "writes", |d| {
            let writes = &mut d.contract.events[0].writes;
            let mut key = writes
                .iter_mut()
                .filter(|v| v.cells[0].offset.linear.constant == 1024);
            key.next().expect("the key's part").bounds[2].constant = 128;
        }),
        ("a slot that may be in use", "asks", |d| {
            let asks = &mut d.contract.events[0].int_pre;
            asks.retain(|f| !matches!(f, AssertWire::Apart { .. }));
        }),
    ];
    let attention: &[Fault] = &[
        ("the key for the latent", "results", |d| {
            nodes(d, "coral/mla-attend-latent")[0].args.swap(3, 4)
        }),
        ("the turned queries for the others", "results", |d| {
            nodes(d, "coral/mla-attend-latent")[0].args.swap(0, 1)
        }),
        ("one position too many", "results", |d| {
            let mut ports = d.contract.inputs.iter_mut();
            let keys = ports.rfind(|p| p.pin.is_some()).expect("the keys");
            keys.members.linear.constant += 1;
        }),
    ];
    let experts: &[Fault] = &[
        ("two chips' experts", "results", |d| {
            swapped(d, "down3", "down5")
        }),
        ("the gate for the up", "results", |d| {
            nodes(d, "coral/gated-silu")[2].args.swap(0, 1)
        }),
        ("one chip left out", "results", |d| {
            // The chip's part of the experts' sum is another one's a second time.
            let sum = &mut nodes(d, "coral/add")[0].args;
            sum[3] = sum[2].clone();
        }),
        ("an expert that is none", "asks", |d| {
            d.contract.events[0].int_pre.pop();
        }),
    ];
    let products: &[Fault] = &[
        ("two chips' rows of the weight", "results", |d| {
            swapped(d, "w3", "w5")
        }),
        ("two chips' parts of the result", "results", |d| {
            swapped(d, "y3", "y5")
        }),
    ];
    let sum: &[Fault] = &[("two chips' columns of the weight", "results", |d| {
        swapped(d, "w3", "w5")
    })];
    let router: &[Fault] = &[
        ("two chips' scores", "results", |d| swapped(d, "w3", "w5")),
        ("a choice that may name an expert twice", "promises", |d| {
            let said = &mut d.contract.events[0].int_post;
            said.retain(|f| !matches!(f, AssertWire::Distinct { .. }));
        }),
    ];
    let head: &[Fault] = &[
        ("two chips' parts of the scores", "results", |d| {
            swapped(d, "w3", "w5")
        }),
        ("a token that may be none", "promises", |d| {
            d.contract.events[0].int_post.pop();
        }),
    ];
    let (ranks, one) = (over_ranks(), over_one());
    let (dealt, all) = heads();
    let of_heads: Pair = ("head", dealt, all, &["x"]);
    let mut seen = 0;
    for (pair, faults) in [
        (&one[0], angles),
        (&one[1], store),
        (&one[2], attention),
        (&ranks[3], experts),
        (&ranks[4], products),
        (&ranks[5], sum),
        (&ranks[6], router),
        (&of_heads, head),
    ] {
        let (name, right, other, once) = pair;
        for (what, by, change) in faults {
            let mut bad = right.clone();
            change(&mut bad);
            let (bad, other) = (said(&bad, &[]), said(other, once));
            let why = if *name == "head" {
                differs(&on_chip_0(bad), &on_chip_0(other))
            } else {
                differs(&bad, &other)
            };
            assert_eq!(why, Some(*by), "{name}: {what}");
            seen += 1;
        }
    }
    assert_eq!(seen, 21);
}
