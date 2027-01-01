//! **A contract over all ranks says for each rank what the contract of one rank says**, whole:
//! every operator of `coral_kernel_tpu::contracts::ranks` whose ranks work side by side, against
//! the one-chip text, at a rank's share of the sizes where the operator is cut. What is of rank `r`
//! is taken out of the contract over all ranks, its ports, nodes, results, reads, writes, facts and
//! arguments, with the tables that all ranks have once; its buffers get the numbers of the other's
//! by their names, and nothing is left over: what the ranks have together is all of it.
//!
//! Three kinds join their ranks, and no text of one chip says that. Each is held against its parts:
//! the summed product against eight products of one rank and the sum of two with eight terms, the
//! embedding cut by its rows against eight look-ups, each with its own rows, and the same sum, the
//! head against a rank's product, the gather of the picked rows, and the sampler for one chip.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
mod gated_share_texts;
mod gemma_share_texts;
mod latent_share_texts;
mod picture;
mod pictures;
mod pictures_share_texts;
mod picture_cut;
mod renamed;
mod share_texts;
mod within;

use renamed::{renamed, visit, Place};
use coral_kernel_tpu::contracts::ranks::{
    all_adds, all_angles, all_attend, all_embeds, all_embeds_fed, all_feeds_once, all_gate,
    all_heads_once, all_heads_sampled, all_keep, all_norms, all_picked_heads_once,
    all_picked_heads_sampled, all_products, all_products_summed, all_turn,
};
use coral_kernel_tpu::contracts::ranks::attention::{
    all_attend_own_heads, all_attention_gate, all_cut_gates, all_keep_own_head, all_norm_queries,
    all_turn_first,
};
use coral_kernel_tpu::binaries::ranks::width_5376::BUILT_FOR;
use coral_kernel_tpu::contracts::ranks::latent::{all_attend_latent, all_latent_in};
use coral_kernel_tpu::contracts::ranks::dense::{
    all_norms_plus_one, all_picked_heads_once_plus_one, all_picked_heads_plus_one,
};
use coral_kernel_tpu::contracts::ranks::windowed::{
    all_embeds_fed_by_rows, all_attend_scaled, all_attend_slid, all_embeds_by_rows, all_gelu_gates,
    all_keep_slid, all_norms_of_heads, all_scales,
};
use coral_kernel_tpu::pools::{width_2048, MOST_PAGES};
use coral_one_chip_kernels::contracts as single;
use coral_plan_schema::data::*;
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::fact_buffers;
use std::collections::BTreeMap;

const RANKS: u64 = 8;

/// A buffer's name in the contract of one rank, and the rank whose it is. `None`: a table that all
/// have once.
fn whose(name: &str) -> (&str, Option<u64>) {
    match name.as_bytes().last() {
        Some(n @ b'0'..=b'7') => (&name[..name.len() - 1], Some(u64::from(n - b'0'))),
        _ => (name, None),
    }
}

/// The buffers of a view: its cells', and those of the words that it is computed with.
fn of_view(v: &ViewWire) -> Vec<BufferIxWire> {
    let words = |a: &AffineWire| a.words.iter().map(|(_, w)| w.buffer).collect::<Vec<_>>();
    let cells = v.cells.iter().chain(&v.write_units);
    cells
        .flat_map(|c| [vec![c.buffer], words(&c.offset)].concat())
        .chain(v.guards.iter().flat_map(words))
        .collect()
}

/// Keeps those of `all` that `mine` says yes to, and counts them.
fn keep<T>(all: &mut Vec<T>, count: &mut usize, mine: impl Fn(&T) -> bool) {
    all.retain(mine);
    *count += all.len();
}

/// How much of a contract the ranks have together: ports, nodes, results, reads and writes.
type Taken = [usize; 5];

/// What `all` says of rank `r`, with the buffers' numbers and the operators of `one`. An error:
/// something that the contract of one rank has no word for.
fn of_rank(
    all: &DeclaredWire,
    one: &DeclaredWire,
    r: u64,
    taken: &mut Taken,
) -> Result<ContractWire, String> {
    let name = |b: BufferIxWire| all.buffers[b.0 as usize].name;
    let is_mine = |b: &BufferIxWire| whose(name(*b)).1.is_none_or(|q| q == r);
    let mine = |v: &ViewWire| of_view(v).iter().all(is_mine);
    let mut c = all.contract.clone();
    // The ports: a mirror stands for the port whose value it is.
    let mut ports = BTreeMap::new();
    let mut inputs = vec![];
    for (i, p) in c.inputs.iter().enumerate() {
        if mine(&p.view) {
            ports.insert(p.mirror.unwrap_or(i as u64), inputs.len() as u64);
            inputs.push(PortWire {
                mirror: None,
                ..p.clone()
            });
        }
    }
    taken[0] += inputs.len();
    c.inputs = inputs;
    // The nodes that rest on them alone.
    let mut nodes = BTreeMap::new();
    let mut body = vec![];
    for (j, n) in c.body.iter().enumerate() {
        let of = |o: &OperandWire| match o {
            OperandWire::Input(i) => ports.get(i).copied().map(OperandWire::Input),
            OperandWire::Body(b) => nodes.get(b).copied().map(OperandWire::Body),
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => None,
        };
        let Some(args) = n.args.iter().map(of).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let op = &all.ops[n.op as usize];
        let op = one.ops.iter().position(|o| o == op);
        nodes.insert(j as u64, body.len() as u64);
        body.push(BodyNodeWire {
            op: op.ok_or(format!("node {j} has an operator of its own"))? as u64,
            args,
            ..n.clone()
        });
    }
    taken[1] += body.len();
    c.body = body;
    keep(&mut c.outputs, &mut taken[2], |o| mine(&o.view));
    for o in &mut c.outputs {
        o.source = match &o.source {
            OperandWire::Input(i) => ports.get(i).copied().map(OperandWire::Input),
            OperandWire::Body(b) => nodes.get(b).copied().map(OperandWire::Body),
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => None,
        }
        .ok_or("a result of another rank's value")?;
    }
    for e in &mut c.events {
        keep(&mut e.reads, &mut taken[3], |v| mine(v));
        keep(&mut e.writes, &mut taken[4], |v| mine(v));
        for facts in [&mut e.int_pre, &mut e.int_post] {
            facts.retain(|f| fact_buffers(f).iter().all(is_mine));
        }
        for l in &mut e.launches {
            l.digest.clear();
            l.args.retain(|a| match a {
                ArgWire::Ptr { buffer, .. } => is_mine(buffer),
                _ => true,
            });
        }
    }
    let to: BTreeMap<BufferIxWire, BufferIxWire> = (0..)
        .map(BufferIxWire)
        .zip(&all.buffers)
        .filter(|(b, _)| is_mine(b))
        .map(|(b, role)| {
            let own = one
                .buffers
                .iter()
                .position(|o| o.name == whose(role.name).0);
            let own = own.ok_or(format!("no buffer is {}", role.name))?;
            let (is, was) = (&one.buffers[own], role);
            if (is.bytes, is.requests, is.usage) != (was.bytes, was.requests, was.usage) {
                return Err(format!("{} is {was:?} and was {is:?}", role.name));
            }
            Ok((b, BufferIxWire(own as u64)))
        })
        .collect::<Result<_, String>>()?;
    if to.len() != one.buffers.len() {
        return Err(format!("{} buffers of {}", to.len(), one.buffers.len()));
    }
    renamed(&mut c, &|b| {
        to.get(&b).copied().unwrap_or(BufferIxWire(u64::MAX))
    });
    Ok(c)
}

/// What each rank is held against: one text for all, or one for each where they cut other numbers.
type OfRanks = Vec<DeclaredWire>;

/// `all` with the one join of the ranks' parts done by each rank for itself, over its own part in
/// every place. A part that is another rank's then stands where no text of that rank has it.
fn with_own_joins(all: &DeclaredWire) -> DeclaredWire {
    let mut own = all.clone();
    let c = &mut own.contract;
    let at = c.body.len() as u64 - 1;
    let join = c.body.pop().expect("a join");
    assert_eq!(join.args.len() as u64, RANKS, "a part from each rank");
    assert_eq!(c.outputs.len() as u64, RANKS, "a row for each rank");
    for (r, part) in join.args.iter().enumerate() {
        c.body.push(BodyNodeWire {
            args: vec![part.clone(); RANKS as usize],
            ..join.clone()
        });
        assert_eq!(c.outputs[r].source, OperandWire::Body(at), "the whole row");
        c.outputs[r].source = OperandWire::Body(at + r as u64);
    }
    own
}

/// Why `all` is not `ones` for each rank, if it is not.
fn differs(all: &DeclaredWire, ones: &[DeclaredWire]) -> Option<String> {
    let one = &ones[0];
    let mut taken = [0; 5];
    // Ports and facts of a table that all have once are every rank's.
    let mut shared = [0; 5];
    for r in 0..RANKS {
        let one = &ones[r as usize % ones.len()];
        let mut right = one.contract.clone();
        right.events[0].launches[0].digest.clear();
        // Two nodes may have one operator with the same words, which the text's list then has
        // twice: each is the first of them.
        for n in &mut right.body {
            let of = &one.ops[n.op as usize];
            n.op = one.ops.iter().take_while(|o| *o != of).count() as u64;
        }
        let own = match of_rank(all, one, r, &mut taken) {
            Ok(own) => own,
            Err(why) => return Some(format!("rank {r}: {why}")),
        };
        for (what, a, b) in [
            (
                "ports",
                format!("{:?}", own.inputs),
                format!("{:?}", right.inputs),
            ),
            (
                "nodes",
                format!("{:?}", own.body),
                format!("{:?}", right.body),
            ),
            (
                "results",
                format!("{:?}", own.outputs),
                format!("{:?}", right.outputs),
            ),
            (
                "launch and facts",
                format!("{:?}", own.events),
                format!("{:?}", right.events),
            ),
        ] {
            if a != b {
                return Some(format!("rank {r}: other {what}: {a} and not {b}"));
            }
        }
        if own != right {
            return Some(format!("rank {r}: other items"));
        }
    }
    let is_shared = |v: &ViewWire| {
        let own = |b: &BufferIxWire| whose(all.buffers[b.0 as usize].name).1.is_some();
        !of_view(v).iter().any(own)
    };
    let c = &all.contract;
    shared[0] = c.inputs.iter().filter(|p| is_shared(&p.view)).count();
    shared[3] = c.events[0].reads.iter().filter(|v| is_shared(v)).count();
    let e = &c.events[0];
    let there = [
        c.inputs.len(),
        c.body.len(),
        c.outputs.len(),
        e.reads.len(),
        e.writes.len(),
    ];
    // One node that every rank rests on is counted by each.
    let once = usize::from(c.body.len() == one.contract.body.len()) * c.body.len();
    let more = RANKS as usize - 1;
    let together = [
        there[0] + more * shared[0],
        there[1] + more * once,
        there[2],
        there[3] + more * shared[3],
        there[4],
    ];
    (taken != together)
        .then(|| format!("the ranks have {taken:?} together, and there are {together:?}"))
}

/// The contract of a text at given sizes.
fn made(of: Result<DeclaredWire, coral_plan_contract_builders::WhyNot>) -> DeclaredWire {
    of.unwrap_or_else(|e| panic!("no contract at these sizes: {e:?}"))
}

/// A rank's product, whose result has the name that it has over all ranks.
fn product_of_one(row: u64, rows: i64) -> DeclaredWire {
    named_y(made(share_texts::product::said(row, &[rows])))
}

/// The product `one` with that name for its result.
fn named_y(mut one: DeclaredWire) -> DeclaredWire {
    let result = one.buffers.iter_mut().find(|b| b.name == "d");
    result.expect("a result").name = "y";
    one
}

/// How many kinds of Llama have their ranks side by side: two turns, gate, store, attention,
/// embedding, angles, norm, sum of two, and three products.
const KINDS: usize = 12;
/// How many of Qwen3.6: two norms by `1 + w`, that of the queries, two turns, the cut of the gates,
/// the gate, store, attention, embedding, angles, sum of two, and five products.
const GATED_KINDS: usize = 17;

/// The rows, the requests and the pages of a step of Qwen3.6 with `rows` rows: its form for v6e,
/// the one that is served.
fn step_of(rows: i64) -> [i64; 3] {
    let mut sizes = width_2048::STEPS.iter();
    let size = sizes.find(|s| s.tokens as i64 == rows);
    let requests = size.expect("a step size").requests as i64;
    [rows, requests, width_2048::PAGES as i64]
}

/// The rows of the steps at which DeepSeek-V2-Lite's kinds are compared.
const LATENT_STEPS: [i64; 2] = [32, 512];
/// How many of DeepSeek-V2-Lite: what comes before the attention, the attention, embedding, norm,
/// gate, and three products.
const LATENT_KINDS: usize = 8;

/// The kinds of DeepSeek-V2-Lite at `rows` rows, each with its operator's contract for one chip.
fn latent_pairs(rows: i64) -> Vec<(&'static str, DeclaredWire, DeclaredWire)> {
    use latent_share_texts as one;
    let (n, pool) = ([rows], [rows, 32, 5120]);
    let mut all = vec![
        (
            "norm, turns and store of latents",
            made(all_latent_in::said(0, &pool)),
            made(one::latent_in::said(0, &pool)),
        ),
        (
            "attention over latents",
            made(all_attend_latent::said(0, &pool)),
            made(one::attend_latent::said(0, &pool)),
        ),
        (
            "embedding of 102,400",
            made(all_embeds::said(1, &n)),
            made(single::embed::said(2, &n)),
        ),
        (
            "norm of 2,048",
            made(all_norms::said(2, &n)),
            made(single::norm::said(1, &n)),
        ),
        (
            "gate of the dense layer",
            made(all_gate::said(2, &n)),
            made(one::gate::said(0, &n)),
        ),
    ];
    for (row, name, whole) in [
        (14, "queries of two heads", 0),
        (15, "latent and key", 1),
        (16, "dense gate and up", 2),
    ] {
        all.push((
            name,
            made(all_products::said(row, &n)),
            named_y(made(one::product::said(whole, &n))),
        ));
    }
    all
}

/// How many of Gemma 3 27B, beside those that it has of Llama's sizes: three norms by `1 + w`, the
/// scale, the gate, the turn of the keys, the sum of two, three products, [`gemma_layers`], and the
/// angles and the turn of the queries, which are Llama's.
const GEMMA_KINDS: usize = 16;

/// The stores and the attentions of Gemma 3 27B at a step of so many rows and requests: of a layer
/// that sees the whole text, and of one with a window.
fn gemma_layers((rows, requests): (i64, i64)) -> [(&'static str, DeclaredWire, DeclaredWire); 4] {
    use gemma_share_texts as one;
    let [whole, window] = BUILT_FOR.map(|pages| [rows, requests, pages as i64]);
    [
        (
            "store of 2 key heads",
            made(all_keep::said(2, &whole)),
            made(one::keep::said(0, &whole)),
        ),
        (
            "attention of 4 heads over 2",
            made(all_attend_scaled::said(0, &whole)),
            made(one::attend_scaled::said(0, &whole)),
        ),
        (
            "store whose old pages leave",
            made(all_keep_slid::said(0, &window)),
            made(one::keep_slid::said(0, &window)),
        ),
        (
            "attention with a window",
            made(all_attend_slid::said(0, &window)),
            made(one::attend_slid::said(0, &window)),
        ),
    ]
}

/// The kinds of Gemma 3 27B at a step of so many rows and requests, each with its operator's
/// contract for one chip.
fn gemma_pairs(step: (i64, i64)) -> Vec<(&'static str, DeclaredWire, DeclaredWire)> {
    use gemma_share_texts as one;
    let n = [step.0];
    let mut all = vec![
        (
            "norm of 5,376",
            made(all_norms_plus_one::said(2, &n)),
            made(one::norm::said(0, &n)),
        ),
        (
            "norm of 4 query heads",
            made(all_norms_of_heads::said(0, &n)),
            made(one::norm::said(1, &n)),
        ),
        (
            "norm of 2 key heads",
            made(all_norms_of_heads::said(1, &n)),
            made(one::norm::said(2, &n)),
        ),
        (
            "scale",
            made(all_scales::said(0, &n)),
            made(one::scale::said(0, &n)),
        ),
        (
            "gate by GELU",
            made(all_gelu_gates::said(0, &n)),
            made(one::gelu_gate::said(0, &n)),
        ),
        (
            "turn of 2 keys",
            made(all_turn::said(4, &n)),
            made(one::turn::said(0, &n)),
        ),
        (
            "turn of 4 queries",
            made(all_turn::said(2, &n)),
            made(share_texts::turn::said(0, &n)),
        ),
        (
            "angles of either table",
            made(all_angles::said(2, &n)),
            made(single::angles::said(0, &n)),
        ),
        (
            "sum of two of 5,376",
            made(all_adds::said(3, &n)),
            made(single::add::said(2, &n)),
        ),
    ];
    for (row, name) in [(0, "4 queries"), (1, "2 keys or values"), (2, "gate or up")] {
        all.push((
            name,
            made(all_products::said(11 + row, &n)),
            named_y(made(one::product::said(row, &n))),
        ));
    }
    all.extend(gemma_layers(step));
    all
}

/// The kinds of Qwen3.6 at `rows` rows, each with its operator's contract for one chip.
fn gated_pairs(rows: i64) -> Vec<(&'static str, DeclaredWire, OfRanks)> {
    use gated_share_texts as one;
    let (n, pool) = ([rows], step_of(rows));
    let mut all = vec![
        (
            "norm by 1 + w",
            made(all_norms_plus_one::said(0, &n)),
            made(single::norm_plus_one::said(0, &n)),
        ),
        (
            "norm of the keys",
            made(all_norms_plus_one::said(1, &n)),
            made(single::norm_plus_one::said(1, &n)),
        ),
        (
            "norm of the queries",
            made(all_norm_queries::said(0, &n)),
            made(single::norm_queries::said(0, &n)),
        ),
        (
            "cut of the gates",
            made(all_cut_gates::said(0, &n)),
            made(single::cut_gates::said(0, &n)),
        ),
        (
            "gate of the attention",
            made(all_attention_gate::said(0, &n)),
            made(single::attention_gate::said(0, &n)),
        ),
        (
            "embedding of 2,048",
            made(all_embeds_fed::said(1, &n)),
            made(single::embed::said(1, &n)),
        ),
        (
            "angles of 64",
            made(all_angles::said(1, &n)),
            made(single::angles::said(1, &n)),
        ),
        (
            "sum of two of 2,048",
            made(all_adds::said(1, &n)),
            made(single::add::said(1, &n)),
        ),
    ];
    for (row, name) in [
        (0, "partial turn of the queries"),
        (1, "partial turn of the keys"),
    ] {
        all.push((
            name,
            made(all_turn_first::said(row, &n)),
            made(single::turn_first::said(row, &n)),
        ));
    }
    for (row, name, whole) in [
        (3, "queries with gates", single::product::said(0, &n)),
        (4, "keys, values and z", single::product::said(1, &n)),
        (5, "output", single::product::said(2, &n)),
        (6, "q, k, v of a memory", one::product::said(0, &n)),
        (7, "a rate", one::product::said(1, &n)),
    ] {
        all.push((
            name,
            made(all_products::said(row, &n)),
            named_y(made(whole)),
        ));
    }
    let same = |(name, all, one)| (name, all, vec![one]);
    let mut all: Vec<_> = all.into_iter().map(same).collect();
    let ranks = 0..RANKS;
    all.push((
        "store of a rank's key head",
        made(all_keep_own_head::said(0, &pool)),
        ranks
            .clone()
            .map(|r| made(one::keep_own_head::said(r / 4, &pool)))
            .collect(),
    ));
    all.push((
        "attention of a rank's query heads",
        with_own_joins(&made(all_attend_own_heads::said(0, &pool))),
        ranks
            .map(|r| made(one::attend_own_heads::said(r, &pool)))
            .collect(),
    ));
    all
}

/// The steps of Llama: rows, and requests at the most.
const STEPS: [(i64, i64); 2] = [(32, 32), (512, 32)];
/// The steps of Qwen3.6 that are asked: rows, of as many requests as its form has ([`step_of`]).
const GATED_STEPS: [i64; 2] = [32, 512];
/// The steps of Gemma 3 27B: rows, and requests at the most.
const GEMMA_STEPS: [(i64, i64); 6] = [
    (32, 32),
    (64, 64),
    (128, 64),
    (256, 64),
    (512, 64),
    (1024, 64),
];
/// The shortest and the longest of them, for the planted faults.
const GEMMA_ENDS: [(i64, i64); 2] = [GEMMA_STEPS[0], GEMMA_STEPS[5]];

/// Each of them at each step size of its model, and its operator's contract for one chip.
fn pairs() -> Vec<(&'static str, DeclaredWire, OfRanks)> {
    let mut all = vec![];
    for (rows, requests) in STEPS {
        let (n, pool) = ([rows], [rows, requests, MOST_PAGES as i64]);
        for (row, name) in [(0, "turn of the queries"), (1, "turn of the keys")] {
            all.push((
                name,
                made(all_turn::said(row, &n)),
                made(share_texts::turn::said(row, &n)),
            ));
        }
        for (row, name) in [(0, "q"), (1, "k and v"), (2, "gate and up")] {
            all.push((
                name,
                made(all_products::said(row, &n)),
                product_of_one(row, rows),
            ));
        }
        all.extend([
            (
                "gate",
                made(all_gate::said(0, &n)),
                made(share_texts::gate::said(0, &n)),
            ),
            (
                "store",
                made(all_keep::said(0, &pool)),
                made(share_texts::keep::said(0, &pool)),
            ),
            (
                "attention",
                made(all_attend::said(0, &pool)),
                made(share_texts::attend::said(0, &pool)),
            ),
            (
                "embedding",
                made(all_embeds::said(0, &n)),
                made(single::embed::said(0, &n)),
            ),
            (
                "angles",
                made(all_angles::said(0, &n)),
                made(single::angles::said(0, &n)),
            ),
            (
                "norm",
                made(all_norms::said(0, &n)),
                made(single::norm::said(0, &n)),
            ),
            (
                "sum of two",
                made(all_adds::said(0, &n)),
                made(single::add::said(0, &n)),
            ),
        ]);
    }
    all.extend(GEMMA_STEPS.into_iter().flat_map(gemma_pairs));
    all.extend(LATENT_STEPS.into_iter().flat_map(latent_pairs));
    all.extend(pictures::pairs());
    let same = |(name, all, one)| (name, all, vec![one]);
    let mut every: Vec<_> = all.into_iter().map(same).collect();
    every.extend(GATED_STEPS.into_iter().flat_map(gated_pairs));
    every
}

#[test]
fn each_rank_has_the_contract_of_one() {
    let all = pairs();
    assert_eq!(
        all.len(),
        STEPS.len() * KINDS
            + GATED_STEPS.len() * GATED_KINDS
            + GEMMA_STEPS.len() * GEMMA_KINDS
            + LATENT_STEPS.len() * LATENT_KINDS
            + pictures::PAIRS
    );
    for (name, all, one) in &all {
        assert_eq!(differs(all, one), None, "{name}");
    }
}

/// The buffer of rank `r` with the first of these names that there is.
fn buffer_of(all: &DeclaredWire, r: u64, names: &[&str]) -> BufferIxWire {
    let own = |n: &&str| {
        let mut all = all.buffers.iter();
        all.position(|b| whose(b.name) == (*n, Some(r)))
    };
    let at = names.iter().find_map(own);
    BufferIxWire(at.expect("a buffer") as u64)
}

/// `all` with what it says of the buffers `a` and `b` said of the other one. The launch gives each
/// its own as before.
fn exchanged(all: &DeclaredWire, a: BufferIxWire, b: BufferIxWire) -> DeclaredWire {
    let mut bad = all.clone();
    let args = bad.contract.events[0].launches[0].args.clone();
    renamed(&mut bad.contract, &|x| match x {
        x if x == a => b,
        x if x == b => a,
        x => x,
    });
    bad.contract.events[0].launches[0].args = args;
    bad
}

/// Planted in each: what rank 3 reads stands in rank 5's buffer and the other way round, or what
/// they write does. The launch gives each its own as before.
#[test]
fn exchanged_buffers_of_two_ranks_are_seen() {
    for (name, all, one) in &pairs() {
        for names in [
            &["x", "gate", "k", "q", "table", "a"],
            &["y", "kv", "pool", "out", "cos", "gate"][..],
        ] {
            let (a, b) = (buffer_of(all, 3, names), buffer_of(all, 5, names));
            let why = differs(&exchanged(all, a, b), one);
            let why = why.unwrap_or_else(|| panic!("{name}: not seen"));
            assert!(why.starts_with("rank 3: "), "{name}: {why}");
        }
    }
}

/// Planted in the store and in the attention, where the ranks cut other numbers: each cut of each
/// rank, taken where another rank takes its own.
#[test]
fn another_ranks_cut_is_seen() {
    let mut seen = [0; 2];
    for rows in [32, 512] {
        let pairs = gated_pairs(rows);
        let of = pairs.iter().filter(|(_, _, ones)| ones.len() > 1);
        for (which, (name, all, ones)) in of.enumerate() {
            let words = |op: u64| &all.ops[op as usize];
            let body = &all.contract.body;
            for (at, n) in body.iter().enumerate() {
                // The same cut from elsewhere: a slice whose words differ in the first number
                // alone.
                let is_moved = |op: &u64| {
                    let ((id, a), (other, b)) = (words(n.op), words(*op));
                    let but_first = |w: &[Option<u64>]| [&w[..2], &w[3..]].concat();
                    *id == "coral/slice" && id == other && a != b && but_first(a) == but_first(b)
                };
                let others: std::collections::BTreeSet<u64> =
                    body.iter().map(|n| n.op).filter(is_moved).collect();
                for op in others {
                    let mut bad = all.clone();
                    bad.contract.body[at].op = op;
                    assert!(differs(&bad, ones).is_some(), "{name}: node {at} not seen");
                    seen[which] += 1;
                }
            }
        }
    }
    // Of the numbers of a list of operators that names each cut once: a store has 16 cuts with one
    // other place each; an attention 8 halves with one and 8 parts of a half with three.
    println!("cuts of another rank, seen: {seen:?}");
    assert!(seen[0] >= 2 * 16 && seen[1] >= 2 * (8 + 24), "{seen:?}");
}

/// Planted in the join of the attention: two ranks' parts exchanged, and a part taken twice.
#[test]
fn a_wrong_join_of_the_parts_is_seen() {
    for rows in [32, 512] {
        let all = made(all_attend_own_heads::said(0, &step_of(rows)));
        let ones: OfRanks = (0..RANKS)
            .map(|r| made(gated_share_texts::attend_own_heads::said(r, &step_of(rows))))
            .collect();
        assert_eq!(differs(&with_own_joins(&all), &ones), None);
        for change in [
            |args: &mut Vec<OperandWire>| args.swap(3, 5),
            |args: &mut Vec<OperandWire>| args[4] = args[0].clone(),
        ] {
            let mut bad = all.clone();
            change(&mut bad.contract.body.last_mut().expect("a join").args);
            assert!(differs(&with_own_joins(&bad), &ones).is_some());
        }
    }
}

/// Asks that each of `bad`, a fault planted in `all`, is seen, and says how many there were.
fn all_seen(what: &str, bad: Vec<DeclaredWire>, one: &DeclaredWire) -> usize {
    for (n, bad) in bad.iter().enumerate() {
        assert!(
            differs(bad, std::slice::from_ref(one)).is_some(),
            "{what}: fault {n} is not seen"
        );
    }
    println!("{what}: {} of {} planted faults seen", bad.len(), bad.len());
    bad.len()
}

/// `all` once for each of its terms that `is` says yes to, with that one changed.
fn one_term_changed(
    all: &DeclaredWire,
    is: impl Fn(&AffineWire) -> bool,
    change: impl Fn(&mut AffineWire),
) -> Vec<DeclaredWire> {
    let mut faults = vec![];
    loop {
        let (mut bad, mut at) = (all.clone(), 0);
        visit(&mut bad.contract, &mut |place| {
            if let Place::Term(a) = place {
                if is(a) {
                    if at == faults.len() {
                        change(a);
                    }
                    at += 1;
                }
            }
        });
        if at == faults.len() {
            return faults;
        }
        faults.push(bad);
    }
}

/// Planted in the store and the attention of a layer with a window: `first` left out, at one place
/// after the other, so that a request's table would begin at its first page there.
#[test]
fn a_first_page_left_out_is_seen() {
    for step in GEMMA_ENDS {
        let mut seen = vec![];
        for (name, all, one) in &gemma_layers(step) {
            let Some(first) = all.buffers.iter().position(|b| b.name == "first") else {
                continue;
            };
            let first = BufferIxWire(first as u64);
            let bad = one_term_changed(
                all,
                |a| a.words.iter().any(|(_, w)| w.buffer == first),
                |a| a.words.retain(|(_, w)| w.buffer != first),
            );
            seen.push(all_seen(&format!("{name}, no first page"), bad, one));
        }
        // The store: two facts, the rows in use, and the two bounds of a row's place in each of the
        // two facts of where it is written. The attention: six facts, and the two bounds of a
        // member's place in 16 operands.
        assert_eq!(seen, [2 + 1 + 2 * 2, 6 + 2 * 16]);
    }
}

/// Every contract that Gemma 3 27B has at a step of so many rows and requests.
fn gemma_all(step: (i64, i64)) -> Vec<(String, DeclaredWire)> {
    let rows = step.0;
    let own = gemma_pairs(step).into_iter();
    let mut all: Vec<_> = own.map(|(name, all, _)| (name.to_string(), all)).collect();
    let is_own = |name: &str| name.contains("5,376") || name.contains("embedding");
    let of_step = |name: &str| name.ends_with(&format!(" {rows} rows"));
    let sums = summed().into_iter();
    let sums = sums.filter(|(name, _, _)| is_own(name) && of_step(name));
    all.extend(sums.map(|(name, all, _)| (name, all)));
    all.push(("feed".into(), made(all_feeds_once::said(1, &[rows, KEPT]))));
    all
}

/// The bytes of a page of a rank's pool of Gemma 3 27B: 128 positions of two keys and two values of
/// 128 numbers.
const PAGE: u64 = 128 * 2 * 2 * 128 * 2;

/// **Every place that a contract of Gemma's names lies in its buffer**, by the contract's own
/// bounds, at every step size, and so do those of the second texts of its layers. Planted: loads up
/// to the longest request in a table that lists its last pages alone; a fed row whose pick no fact
/// and no guard bounds; a load of the picks behind their last; and a picked row without a bound.
#[test]
fn every_place_lies_in_its_buffer() {
    use coral_kernel_tpu::pools::{WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
    let mut asked = 0;
    let mut ask = |name: &str, of: &DeclaredWire| {
        let said = within::places(of, PAGE);
        assert_eq!(said.past, Vec::<String>::new(), "{name}");
        assert!(said.asked > 0, "{name}: nothing was asked");
        asked += said.asked;
    };
    for step in GEMMA_STEPS {
        let all = gemma_all(step);
        // Side by side, two products and two embeddings that are summed, and the feed.
        assert_eq!(all.len(), GEMMA_KINDS + 4 + 1);
        all.iter().for_each(|(name, all)| ask(name, all));
        let layers = gemma_layers(step);
        layers.iter().for_each(|(name, _, one)| ask(name, one));
    }
    for (name, all, _, _) in &heads() {
        if name.contains("262,208") || name.contains("kept on a chip") {
            ask(name, all);
        }
    }
    println!("{asked} places asked, each in its buffer");
    for step in GEMMA_ENDS {
        let past = |bad: &DeclaredWire| within::places(bad, PAGE).past;
        let [.., (_, mut bad, _)] = gemma_layers(step);
        for v in &mut bad.contract.events[0].reads {
            for b in &mut v.bounds {
                for of_table in [1, 128] {
                    if b.constant == (of_table * WINDOW_TABLE_ROW) as i64 {
                        b.constant = (of_table * WHOLE_TABLE_ROW) as i64;
                    }
                }
            }
        }
        let said = past(&bad);
        assert!(said.iter().any(|s| s.contains("of table")), "{said:?}");

        let feed = made(all_feeds_once::said(1, &[step.0, KEPT]));
        let at = |name: &str| {
            let at = feed.buffers.iter().position(|b| b.name == name);
            BufferIxWire(at.expect("a buffer") as u64)
        };
        let src = at("src");
        let bounds_it = |a: &AffineWire| matches!(&a.words[..], [(-1, w)] if w.buffer == src);
        let mut bad = feed.clone();
        let c = &mut bad.contract;
        c.events[0].int_pre.retain(|f| match f {
            AssertWire::AllHold { conclusion, .. } => !bounds_it(conclusion),
            _ => true,
        });
        c.inputs[1].view.guards.retain(|g| !bounds_it(g));
        let said = past(&bad);
        assert!(
            said.iter()
                .any(|s| s.contains("last0 by a word without a bound")),
            "{said:?}"
        );
        let mut bad = feed.clone();
        let last = at("last0");
        let of_first =
            |v: &&mut ViewWire| v.cells[0].buffer == last && v.cells[0].offset.words.is_empty();
        let mut reads = bad.contract.events[0].reads.iter_mut();
        let first = reads.find(of_first).expect("the load of the first pick");
        // Behind the last pick, which ends at byte 512.
        first.cells[0].offset.linear.constant = 8 * KEPT;
        let said = past(&bad);
        assert!(
            said.iter().any(|s| s.contains("of last0, which has 512")),
            "{said:?}"
        );
    }
    let picked = heads()
        .into_iter()
        .filter(|h| h.0 == "picked head kept on a chip");
    for (_, mut bad, _, _) in picked {
        let at = bad.buffers.iter().position(|b| b.name == "pick_rows");
        let rows = BufferIxWire(at.expect("the picked rows") as u64);
        let bounds_it = |a: &AffineWire| matches!(&a.words[..], [(-1, w)] if w.buffer == rows);
        let c = &mut bad.contract;
        c.events[0].int_pre.retain(|f| match f {
            AssertWire::AllHold { conclusion, .. } => !bounds_it(conclusion),
            _ => true,
        });
        for v in c.inputs.iter_mut().map(|p| &mut p.view) {
            v.guards.retain(|g| !bounds_it(g));
        }
        let said = within::places(&bad, PAGE).past;
        assert!(
            said.iter().any(|s| s.contains("by a word without a bound")),
            "{said:?}"
        );
    }
}

/// The picks that a step may leave for the next one, a token each of so many requests.
const KEPT: i64 = 64;

/// Why `all` is not `one`, the feed of one chip, on every chip, with the picks on chip 0 alone.
fn fed_differs(all: &DeclaredWire, one: &DeclaredWire) -> Option<String> {
    let c = &all.contract;
    let e = &c.events[0];
    let (mut results, mut writes, mut post, mut args) = (vec![], vec![], vec![], vec![]);
    let is_beside = |b: &BufferIxWire| whose(all.buffers[b.0 as usize].name).0 == "beside";
    let mut loads = e.reads.clone();
    loads.retain(|v| !of_view(v).iter().any(is_beside));
    for r in 0..RANKS {
        let own = under_names_of(all, one, |n| match n {
            "last" => "last0".into(),
            "tok" => format!("tok{r}"),
            n => n.into(),
        });
        if c.inputs != own.inputs {
            return Some(format!(
                "other operands: {:?}, not {:?}",
                c.inputs, own.inputs
            ));
        }
        let words = |d: &DeclaredWire, b: &[BodyNodeWire]| -> Vec<_> {
            let of =
                |n: &BodyNodeWire| (d.ops[n.op as usize].clone(), n.args.clone(), n.len.clone());
            b.iter().map(of).collect()
        };
        if words(all, &c.body) != words(one, &own.body) {
            return Some("another word".into());
        }
        results.extend(own.outputs);
        for of in own.events {
            if in_order(&e.int_pre) != in_order(&of.int_pre) {
                return Some(format!(
                    "other facts: {:?}, not {:?}",
                    e.int_pre, of.int_pre
                ));
            }
            if in_order(&loads) != in_order(&of.reads) {
                return Some(format!("other loads: {loads:?}, not {:?}", of.reads));
            }
            add_new(&mut writes, of.writes);
            add_new(&mut post, of.int_post);
            for l in of.launches {
                add_new(&mut args, l.args);
            }
        }
    }
    let beside = |a: &ArgWire| match a {
        ArgWire::Ptr { buffer, .. } => is_beside(buffer),
        _ => false,
    };
    let handed: Vec<ArgWire> = e.launches[0]
        .args
        .iter()
        .filter(|a| !beside(a))
        .cloned()
        .collect();
    let of_one = |b: &coral_plan_schema::declared::DeclaredBuffer| {
        let name = match whose(b.name).0 {
            "beside" => "last",
            name => name,
        };
        let own = one.buffers.iter().find(|o| o.name == name);
        own.is_some_and(|o| (o.bytes, o.requests, o.usage) == (b.bytes, b.requests, b.usage))
    };
    // The leaf and the two tables of the host once, the picks and the token on each chip.
    let count = all.buffers.len() == 3 + 2 * RANKS as usize;
    [
        ("other results", in_order(&c.outputs) == in_order(&results)),
        ("other stores", in_order(&e.writes) == in_order(&writes)),
        ("other promises", in_order(&e.int_post) == in_order(&post)),
        ("other arguments", in_order(&handed) == in_order(&args)),
        ("other buffers", count && all.buffers.iter().all(of_one)),
        ("other items", c.items == one.contract.items),
    ]
    .into_iter()
    .find(|(_, same)| !same)
    .map(|(what, _)| what.into())
    .or_else(|| said_beside(all, 1))
}

/// The feed at each step size, and that of one chip.
fn feeds() -> Vec<(DeclaredWire, DeclaredWire)> {
    let of = |(rows, _)| {
        let all = made(all_feeds_once::said(1, &[rows, KEPT]));
        (all, made(gemma_share_texts::feed::said(0, &[rows, KEPT])))
    };
    GEMMA_STEPS.map(of).into()
}

#[test]
fn each_chip_gets_the_fed_token_of_one() {
    for (all, one) in &feeds() {
        assert_eq!(fed_differs(all, one), None);
    }
}

/// Planted in the feed: **the picks of another chip**; **the host's token where the chip's is
/// asked, and the chip's where the host's is**, in the operand, in each load and in each fact after
/// the other; the two operands in each other's place; **a token outside the vocabulary**, by the
/// word and by each promise; a pick behind those that the earlier step made; a chip that gets no
/// token; and something said of an array that is handed in for nothing.
#[test]
fn a_wrong_feed_is_seen() {
    let mut seen = vec![];
    for (all, one) in &feeds() {
        let at = |name: &str| {
            let at = all.buffers.iter().position(|b| b.name == name);
            BufferIxWire(at.expect("a buffer") as u64)
        };
        let mut faults: Vec<(&str, DeclaredWire)> = vec![];
        for r in 1..RANKS {
            let bad = exchanged(all, at("last0"), at(&format!("beside{r}")));
            faults.push(("other operands", bad));
        }
        let has = at("has");
        let of_has = |a: &AffineWire| a.words.iter().any(|(_, w)| w.buffer == has);
        // `x >= 0` of a word that is 0 or 1 becomes what holds at the other one.
        let other = |a: &mut AffineWire| {
            let sum: i64 = a.words.iter().map(|(k, _)| k).sum();
            a.words.iter_mut().for_each(|(k, _)| *k = -*k);
            a.linear.constant += sum;
        };
        let turned = one_term_changed(all, of_has, other);
        // Four loads and facts of the fed rows, two of the host's, the two bounds of the word, and
        // the operand by its guard and by how many picks it has.
        faults.extend(turned.into_iter().map(|bad| ("other ", bad)));
        let mut bad = all.clone();
        bad.contract.body[0].args.swap(0, 1);
        faults.push(("another word", bad));
        let mut bad = all.clone();
        bad.ops[0].1[0] = Some(262_209);
        faults.push(("another word", bad));
        let raised = |facts: fn(&mut EventWire) -> &mut Vec<AssertWire>, says: &'static str| {
            let mut out = vec![];
            for n in 0..facts(&mut all.clone().contract.events[0]).len() {
                let mut bad = all.clone();
                let fact = &mut facts(&mut bad.contract.events[0])[n];
                if let AssertWire::AllHold { conclusion, .. } = fact {
                    conclusion.linear.constant += 1;
                    out.push((says, bad));
                }
            }
            out
        };
        faults.extend(raised(|e| &mut e.int_post, "other promises"));
        faults.extend(raised(|e| &mut e.int_pre, "other facts"));
        let mut bad = all.clone();
        bad.contract.outputs.pop();
        faults.push(("other results", bad));
        let mut bad = all.clone();
        let mut more = bad.contract.events[0].int_post[0].clone();
        let AssertWire::AllHold { conclusion, .. } = &mut more else {
            panic!("a promise of a token's range")
        };
        conclusion.words[0].1.buffer = at("beside3");
        bad.contract.events[0].int_post.push(more);
        faults.push(("other promises", bad));
        // Of an array that a chip hands in for nothing: its load left out, and the last pick of it.
        let beside = at("beside3");
        let load = |v: &ViewWire| of_view(v).contains(&beside);
        let mut bad = all.clone();
        bad.contract.events[0].reads.retain(|v| !load(v));
        faults.push(("other loads of beside3", bad));
        let mut bad = all.clone();
        let mut reads = bad.contract.events[0].reads.iter_mut();
        let of = reads.find(|v| load(v)).expect("its load");
        of.bounds.last_mut().expect("its picks").constant -= 1;
        faults.push(("other loads of beside3", bad));
        for (n, (says, bad)) in faults.iter().enumerate() {
            let why = fed_differs(bad, one);
            let why = why.unwrap_or_else(|| panic!("fault {n}, {says}: not seen"));
            assert!(why.starts_with(says), "fault {n}: {why}, not {says}");
        }
        seen.push(faults.len());
    }
    println!("the feed: {seen:?} planted faults, all seen");
    assert!(seen
        .iter()
        .all(|n| *n == seen[0] && *n >= 7 + 6 + 2 + 16 + 2 + 2));
}

/// Planted in the embedding of the fed token: a chip may be handed a token outside the vocabulary,
/// or nothing is asked of it.
#[test]
fn an_embedding_of_no_token_is_seen() {
    let mut seen = 0;
    for (name, all, ones) in &summed() {
        if !name.contains("of the fed token") {
            continue;
        }
        let two = sum_of_two(all);
        let facts = &all.contract.events[0].int_pre;
        for n in 0..facts.len() {
            let mut wider = all.clone();
            let AssertWire::AllHold { conclusion, .. } = &mut wider.contract.events[0].int_pre[n]
            else {
                panic!("a fact of a range")
            };
            conclusion.linear.constant += 1;
            let mut without = all.clone();
            without.contract.events[0].int_pre.remove(n);
            for bad in [wider, without] {
                let why = summed_differs(&bad, ones, &two).expect("a fault");
                assert!(why.starts_with("other facts"), "{name}: {why}");
                seen += 1;
            }
        }
        // Both ends of the token's range on each chip, at the least.
        assert!(facts.len() >= 2 * RANKS as usize, "{name}");
    }
    println!("the fed embedding: {seen} planted faults, all seen");
    assert!(seen >= GEMMA_STEPS.len() * 4 * RANKS as usize);
}

/// Planted in each head whose token stays on chip 0: another chip has it, or something is said of
/// an array that a chip gives back for nothing.
#[test]
fn a_token_kept_on_another_chip_is_seen() {
    let mut seen = 0;
    for (name, all, [rank, sampler], take) in &heads() {
        if !name.contains("kept on a chip") {
            continue;
        }
        let at = |name: &str| {
            let at = all.buffers.iter().position(|b| b.name == name);
            BufferIxWire(at.expect("a buffer") as u64)
        };
        for r in 1..RANKS {
            let bad = exchanged(all, at("out0"), at(&format!("beside{r}")));
            let why = head_differs(&bad, rank, sampler, take.as_ref());
            assert_eq!(
                why,
                Some(format!("something is said of beside{r}")),
                "{name}"
            );
            seen += 1;
        }
    }
    // Gemma's at each of its steps, two of Llama and two of Qwen3.6.
    assert_eq!(seen, 7 * (GEMMA_STEPS.len() + 4));
}

/// Planted in the attention with a window: one of 1,025 positions, in the operator's words, in one
/// operand after the other, and in one fact after the other that speaks of a row's first position;
/// and another divisor.
#[test]
fn a_window_one_longer_is_seen() {
    for step in GEMMA_ENDS {
        let [.., (name, all, one)] = gemma_layers(step);
        let of_window = |b: &LinearWire| b.constant == 1024 && b.terms.is_empty();
        let mut bad = vec![];
        for (word, was, is) in [(5, 1024, 1025), (8, 168, 128)] {
            for at in 0..all.ops.len() {
                let mut changed = all.clone();
                assert_eq!(changed.ops[at].1[word], Some(was));
                changed.ops[at].1[word] = Some(is);
                bad.push(changed);
            }
        }
        for at in 0..all.contract.inputs.len() {
            let mut changed = all.clone();
            let bounds = &mut changed.contract.inputs[at].view.bounds;
            if let Some(b) = bounds.iter_mut().find(|b| of_window(b)) {
                b.constant += 1;
                bad.push(changed);
            }
        }
        let low = all.buffers.iter().position(|b| b.name == "low");
        let low = BufferIxWire(low.expect("the first positions") as u64);
        for at in 0..all.contract.events[0].int_pre.len() {
            let mut changed = all.clone();
            let AssertWire::AllHold { conclusion, .. } =
                &mut changed.contract.events[0].int_pre[at]
            else {
                continue;
            };
            if conclusion.words.iter().any(|(_, w)| w.buffer == low) {
                conclusion.linear.constant += 1;
                bad.push(changed);
            }
        }
        // Two words of eight operators, 16 operands, and five facts.
        assert_eq!(all_seen(name, bad, &one), 2 * 8 + 16 + 5);
    }
}

/// Planted in the four, rank by rank: the keys stored or read as values and the values as keys.
#[test]
fn exchanged_keys_and_values_are_seen() {
    for step in GEMMA_ENDS {
        for (name, all, one) in &gemma_layers(step) {
            let c = &all.contract;
            let is_store = c.body.is_empty();
            for r in 0..RANKS as usize {
                let mut bad = vec![];
                if is_store {
                    let mut changed = all.clone();
                    let (a, b) = (2 * r, 2 * r + 1);
                    changed.contract.outputs[a].source = c.outputs[b].source.clone();
                    changed.contract.outputs[b].source = c.outputs[a].source.clone();
                    bad.push(changed);
                } else {
                    let mut changed = all.clone();
                    changed.contract.body[r].args.swap(1, 2);
                    bad.push(changed);
                }
                // The places themselves: what is said of a key is said of the value.
                let mut changed = all.clone();
                if is_store {
                    let (a, b) = (2 * r, 2 * r + 1);
                    changed.contract.outputs[a].view = c.outputs[b].view.clone();
                    changed.contract.outputs[b].view = c.outputs[a].view.clone();
                } else {
                    changed.contract.inputs.swap(3 * r + 1, 3 * r + 2);
                }
                bad.push(changed);
                for bad in bad {
                    let why = differs(&bad, std::slice::from_ref(one));
                    let why = why.unwrap_or_else(|| panic!("{name}, rank {r}: not seen"));
                    assert!(why.starts_with(&format!("rank {r}: ")), "{name}: {why}");
                }
            }
        }
    }
}

/// A fault of a contract: what it is, what sees it, and the change.
type Fault = (&'static str, &'static str, fn(&mut DeclaredWire));

/// `d` with what it says of the buffers `a` and `b` said of the other one.
fn swapped(d: &mut DeclaredWire, a: &str, b: &str) {
    let of = |n: &str| d.buffers.iter().position(|o| o.name == n);
    let [a, b] = [a, b].map(|n| BufferIxWire(of(n).expect("a buffer") as u64));
    *d = exchanged(d, a, b);
}

/// The node of an operator that stands as number `n` of its kind.
fn nth<'a>(d: &'a mut DeclaredWire, id: &str, n: usize) -> &'a mut BodyNodeWire {
    let ops = &d.ops;
    let mut all = d.contract.body.iter_mut();
    all.by_ref()
        .filter(|b| ops[b.op as usize].0 == id)
        .nth(n)
        .expect("such a node")
}

/// **Planted in the store of latents and in the attention over them**, each fault seen as what it
/// is: an exchange between two ranks leaves a result of the one that rests on a value of the other.
/// A rank's outputs are its queries, its latent and its key's part, in this order.
#[test]
fn a_wrong_latent_is_seen() {
    const OF_ANOTHER: &str = "a result of another rank's value";
    let store: [Fault; 8] = [
        ("two ranks' pools", OF_ANOTHER, |d| {
            swapped(d, "pool3", "pool5")
        }),
        ("two ranks' latents", OF_ANOTHER, |d| {
            swapped(d, "kv3", "kv5")
        }),
        ("two ranks' queries", OF_ANOTHER, |d| swapped(d, "q3", "q5")),
        ("the key for the latent", "other results", |d| {
            let (c, k) = (3 * 3 + 1, 3 * 3 + 2);
            let latent = d.contract.outputs[c].source.clone();
            d.contract.outputs[c].source = d.contract.outputs[k].source.clone();
            d.contract.outputs[k].source = latent;
        }),
        ("the latent as it was before its norm", "other nodes", |d| {
            let first = nth(d, "coral/rms-norm", 3).args[0].clone();
            nth(d, "coral/rms-norm", 3).args[1] = first;
        }),
        ("sines for cosines", "other nodes", |d| {
            nth(d, "coral/rotate-pairs", 7).args.swap(1, 2)
        }),
        ("the free room written", "other launch and facts", |d| {
            let pool = d.buffers.iter().position(|b| b.name == "pool3");
            let pool = BufferIxWire(pool.expect("a pool") as u64);
            let mut writes = d.contract.events[0].writes.iter_mut();
            let of_key = |v: &&mut ViewWire| {
                v.cells[0].buffer == pool && v.cells[0].offset.linear.constant == 1024
            };
            let key = writes.find(of_key).expect("the key's part");
            key.bounds[2].constant = 128;
        }),
        ("a slot that may be in use", "other launch and facts", |d| {
            let asked = &mut d.contract.events[0].int_pre;
            let before = asked.len();
            asked.retain(|f| !matches!(f, AssertWire::Apart { .. }));
            assert_eq!(asked.len() + 1, before);
        }),
    ];
    let attention: [Fault; 6] = [
        ("two ranks' pools", OF_ANOTHER, |d| {
            swapped(d, "pool3", "pool5")
        }),
        ("two ranks' rows of the weight", OF_ANOTHER, |d| {
            swapped(d, "w3", "w5")
        }),
        ("the key for the latent", "other nodes", |d| {
            nth(d, "coral/mla-attend-latent", 3).args.swap(3, 4)
        }),
        ("the turned queries for the others", "other nodes", |d| {
            nth(d, "coral/mla-attend-latent", 3).args.swap(0, 1)
        }),
        ("the free room as an operand", "other ports", |d| {
            let wide = d.contract.inputs.iter_mut().rfind(|p| p.view.rank == 6);
            wide.expect("the last rank's keys").view.bounds[2].constant = 128;
        }),
        ("one position too many", "other ports", |d| {
            let far = d.contract.inputs.iter_mut().rfind(|p| p.view.rank == 6);
            far.expect("the last rank's keys").members.linear.constant += 1;
        }),
    ];
    let (mut asked, mut wrong) = (0, vec![]);
    for rows in [32, 512] {
        let all = latent_pairs(rows);
        for ((name, all, one), faults) in all.iter().zip([&store[..], &attention[..]]) {
            for (what, by, change) in faults {
                let mut bad = all.clone();
                change(&mut bad);
                let why = differs(&bad, std::slice::from_ref(one)).unwrap_or("not seen".into());
                if !why.contains(&format!(": {by}")) {
                    wrong.push(format!("{name}, {what}: {}", &why[..why.len().min(200)]));
                }
                asked += 1;
            }
        }
    }
    assert_eq!((asked, wrong), (2 * (8 + 6), Vec::<String>::new()));
}

/// What the attention loads and what counts for nothing of it: on each rank the numbers behind the
/// key's part, and the positions behind a row's own.
#[test]
fn the_free_room_is_masked_on_each_rank() {
    let d = made(all_attend_latent::said(0, &[512, 32, 5120]));
    let pools = d.masked.iter().map(|v| v.cells[0].buffer.0 as usize);
    let names: Vec<_> = pools.map(|b| d.buffers[b].name).collect();
    let want: Vec<_> = (0..RANKS)
        .flat_map(|r| [format!("pool{r}"), format!("pool{r}")])
        .collect();
    assert_eq!(names, want);
}

/// `one` with its buffers under the numbers that `all` has for the names that `to` gives them.
fn under_names_of(
    all: &DeclaredWire,
    one: &DeclaredWire,
    to: impl Fn(&str) -> String,
) -> ContractWire {
    let mut c = one.contract.clone();
    let number = |b: BufferIxWire| {
        let name = to(one.buffers[b.0 as usize].name);
        let at = all.buffers.iter().position(|o| o.name == name);
        at.map_or(BufferIxWire(u64::MAX), |at| BufferIxWire(at as u64))
    };
    renamed(&mut c, &number);
    c
}

/// The items of a list in one order, for lists whose order says nothing.
fn in_order<T: std::fmt::Debug>(all: &[T]) -> Vec<String> {
    let mut all: Vec<String> = all.iter().map(|x| format!("{x:?}")).collect();
    all.sort_unstable();
    all
}

/// Adds to `all` what a rank says, `more`: what an earlier rank said too, of the launch or of a
/// table that all ranks have once, is said once.
fn add_new<T: PartialEq>(all: &mut Vec<T>, more: Vec<T>) {
    let before = all.len();
    for x in more {
        if !all[..before].contains(&x) {
            all.push(x);
        }
    }
}

/// Why `all` is not the sum over the ranks of their parts, given to each rank. `ones` are the
/// texts of a rank's part, one for all ranks or one for each: a product with the rank's own row and
/// part of the weight, or a look-up among the rank's own rows. `two` is the sum of two terms of the
/// same width.
fn summed_differs(all: &DeclaredWire, ones: &[DeclaredWire], two: &DeclaredWire) -> Option<String> {
    let c = &all.contract;
    let [event] = &c.events[..] else {
        return Some("several events".into());
    };
    let [launch] = &event.launches[..] else {
        return Some("several launches".into());
    };
    let said = |d: &DeclaredWire, n: &BodyNodeWire| (d.ops[n.op as usize].clone(), n.len.clone());
    let node = |n: usize| c.body.get(n).map(|b| (said(all, b), b.args.clone()));
    let once = |n: &str| all.buffers.iter().any(|b| b.name == n);
    let (mut ports, mut results, mut reads, mut writes) = (vec![], vec![], vec![], vec![]);
    let (mut pre, mut post, mut args) = (vec![], vec![], vec![]);
    for r in 0..RANKS {
        let one = &ones[r as usize % ones.len()];
        let own = under_names_of(
            all,
            one,
            |n| {
                if once(n) {
                    n.into()
                } else {
                    format!("{n}{r}")
                }
            },
        );
        // A port of a table that all ranks have once is the first rank's.
        let mut operands = vec![];
        for p in &own.inputs {
            let at = ports.iter().position(|q| q == p).unwrap_or(ports.len());
            if at == ports.len() {
                ports.push(p.clone());
            }
            if c.inputs.get(at) != Some(p) {
                return Some(format!("rank {r}: other operands"));
            }
            operands.push(OperandWire::Input(at as u64));
        }
        let [part] = &own.body[..] else {
            return Some("a part of several nodes".into());
        };
        let in_order = (0..own.inputs.len() as u64).map(OperandWire::Input);
        assert_eq!(part.args, in_order.collect::<Vec<_>>());
        if node(r as usize) != Some((said(one, part), operands)) {
            return Some(format!("rank {r}: another part"));
        }
        // What the rank gets is the sum, where its own part would stand.
        results.extend(own.outputs.into_iter().map(|o| OutputWire {
            source: OperandWire::Body(RANKS),
            ..o
        }));
        for e in own.events {
            add_new(&mut reads, e.reads);
            add_new(&mut writes, e.writes);
            add_new(&mut pre, e.int_pre);
            add_new(&mut post, e.int_post);
            for l in e.launches {
                add_new(&mut args, l.args);
            }
        }
    }
    let (mut words, len) = said(two, &two.contract.body[0]);
    words.1[1] = Some(RANKS);
    let parts: Vec<_> = (0..RANKS).map(OperandWire::Body).collect();
    if node(RANKS as usize) != Some(((words, len), parts)) {
        return Some("another join".into());
    }
    if c.body.len() != RANKS as usize + 1 || c.inputs.len() != ports.len() {
        return Some("more than the parts and their sum".into());
    }
    let one = &ones[0];
    let buffer = |b: &coral_plan_schema::declared::DeclaredBuffer| {
        let own = one.buffers.iter().find(|o| o.name == whose(b.name).0);
        own.is_some_and(|o| (o.bytes, o.requests, o.usage) == (b.bytes, b.requests, b.usage))
    };
    let copies = one.buffers.iter().map(|b| match once(b.name) {
        true => 1,
        false => RANKS as usize,
    });
    let count = all.buffers.len() == copies.sum::<usize>();
    let sizes = (&launch.grid, &launch.block, &c.items);
    for (is, right) in [(&event.int_pre, &pre), (&event.int_post, &post)] {
        if in_order(is) != in_order(right) {
            return Some(format!("other facts: {is:?} and not {right:?}"));
        }
    }
    let launch_of_one = &one.contract.events[0].launches[0];
    [
        ("other results", in_order(&c.outputs) == in_order(&results)),
        ("other reads", in_order(&event.reads) == in_order(&reads)),
        ("other writes", in_order(&event.writes) == in_order(&writes)),
        ("other arguments", in_order(&launch.args) == in_order(&args)),
        (
            "another grid or other items",
            sizes
                == (
                    &launch_of_one.grid,
                    &launch_of_one.block,
                    &one.contract.items,
                ),
        ),
        ("other buffers", count && all.buffers.iter().all(buffer)),
    ]
    .into_iter()
    .find(|(_, same)| !same)
    .map(|(what, _)| what.into())
}

/// What is summed over the ranks, at both step sizes, each with the text of a rank's part: the last
/// product of an MLP, that of an attention, and that of a recurrent layer; the first two at Gemma's
/// width, and its embedding, of which each rank has other rows.
fn summed() -> Vec<(String, DeclaredWire, Vec<DeclaredWire>)> {
    let mut all = vec![];
    for (rows, _) in STEPS {
        for (row, one, name) in [(0, 3, "down"), (1, 4, "o")] {
            all.push((
                format!("{name} of {rows} rows"),
                made(all_products_summed::said(row, &[rows])),
                vec![product_of_one(one, rows)],
            ));
        }
    }
    for rows in GATED_STEPS {
        all.push((
            format!("output of a memory of {rows} rows"),
            made(all_products_summed::said(2, &[rows])),
            vec![named_y(made(gated_share_texts::product::said(2, &[rows])))],
        ));
    }
    for (rows, _) in GEMMA_STEPS {
        for (row, name) in [(3, "o"), (4, "down")] {
            all.push((
                format!("{name} of 5,376 of {rows} rows"),
                made(all_products_summed::said(2 + row, &[rows])),
                vec![named_y(made(gemma_share_texts::product::said(
                    row,
                    &[rows],
                )))],
            ));
        }
        let ones = || -> Vec<DeclaredWire> {
            let one = |r| made(gemma_share_texts::embed_rows::said(r, &[rows]));
            (0..RANKS).map(one).collect()
        };
        all.push((
            format!("embedding by rows of {rows} rows"),
            made(all_embeds_by_rows::said(0, &[rows])),
            ones(),
        ));
        all.push((
            format!("embedding by rows of the fed token, {rows} rows"),
            made(all_embeds_fed_by_rows::said(0, &[rows])),
            ones(),
        ));
    }
    for rows in LATENT_STEPS {
        for (row, one, name) in [
            (7, 3, "output of two heads"),
            (8, 4, "down of the dense layer"),
        ] {
            all.push((
                format!("{name} of {rows} rows"),
                made(all_products_summed::said(row, &[rows])),
                vec![named_y(made(latent_share_texts::product::said(
                    one,
                    &[rows],
                )))],
            ));
        }
    }
    all
}

/// The sum of two terms with as many rows as the summed product `rows`, and as wide: 256 rows of
/// 4,096 numbers have as many bytes as 512 rows of 2,048.
fn sum_of_two(rows: &DeclaredWire) -> DeclaredWire {
    let bytes = |d: &DeclaredWire| {
        d.buffers
            .iter()
            .find(|b| ["y", "out"].contains(&whose(b.name).0))
            .map(|b| b.bytes)
    };
    let all = STEPS.map(|(n, _)| (0, n));
    let others = GATED_STEPS.map(|n| (1, n));
    let others = others.into_iter().chain(GEMMA_STEPS.map(|(n, _)| (2, n)));
    let all = all.into_iter().chain(others);
    let mut all = all.map(|(row, n)| made(single::add::said(row, &[n])));
    let width = |d: &DeclaredWire| d.contract.body.last().map(|n| n.len.clone());
    let same = all.find(|d| (bytes(d), width(d)) == (bytes(rows), width(rows)));
    same.expect("a sum of as many rows")
}

#[test]
fn what_is_summed_is_the_ranks_parts_and_their_sum() {
    let all = summed();
    assert_eq!(
        all.len(),
        2 * (STEPS.len() + LATENT_STEPS.len()) + GATED_STEPS.len() + 4 * GEMMA_STEPS.len()
    );
    for (name, all, ones) in &all {
        assert_eq!(summed_differs(all, ones, &sum_of_two(all)), None, "{name}");
    }
}

/// Planted: two ranks' weights, or rows, exchanged; two ranks' first rows of the table exchanged; a
/// part taken twice; a sum of fewer terms; a rank that gets nothing; one that gets its own part
/// alone; and a fact that is not asked.
#[test]
fn a_wrong_sum_over_the_ranks_is_seen() {
    type Fault = (&'static str, fn(&mut DeclaredWire));
    let faults: [Fault; 5] = [
        ("other facts", |d| drop(d.contract.events[0].int_pre.pop())),
        ("another join", |d| {
            let args = &mut d.contract.body[RANKS as usize].args;
            args[1] = args[0].clone();
        }),
        ("another join", |d| {
            let sum = d.contract.body[RANKS as usize].op as usize;
            d.ops[sum].1[1] = Some(7);
        }),
        ("other results", |d| drop(d.contract.outputs.pop())),
        ("other results", |d| {
            d.contract.outputs[3].source = OperandWire::Body(3)
        }),
    ];
    let mut offsets = 0;
    for (name, all, ones) in &summed() {
        let why = |bad: &DeclaredWire| {
            summed_differs(bad, ones, &sum_of_two(all))
                .unwrap_or_else(|| panic!("{name}: not seen"))
        };
        // Another rank's rows: the look-ups of ranks 3 and 5 are among each other's.
        if ones.len() > 1 {
            let mut bad = all.clone();
            let [a, b] = [3, 5].map(|r: usize| bad.contract.body[r].op);
            assert_ne!(all.ops[a as usize], all.ops[b as usize], "{name}");
            (bad.contract.body[3].op, bad.contract.body[5].op) = (b, a);
            assert_eq!(why(&bad), "rank 3: another part", "{name}");
            offsets += 1;
        }
        let of_a_rank = ["w", "x", "held", "tok"].into_iter().filter(|of| {
            let own = format!("{of}3");
            all.buffers.iter().any(|b| b.name == own)
        });
        for of in of_a_rank {
            let (a, b) = (buffer_of(all, 3, &[of]), buffer_of(all, 5, &[of]));
            let mut bad = all.clone();
            renamed(&mut bad.contract, &|x| match x {
                x if x == a => b,
                x if x == b => a,
                x => x,
            });
            assert_eq!(why(&bad), "rank 3: other operands", "{name}, {of}");
        }
        for (said, change) in faults {
            let mut bad = all.clone();
            change(&mut bad);
            assert!(why(&bad).starts_with(said), "{name}: {}", why(&bad));
        }
    }
    // The embedding of the host's token and that of the fed one, at each step size.
    assert_eq!(offsets, 2 * GEMMA_STEPS.len());
}

/// Why `all` is not the head of eight ranks with the sampler behind it, if it is not. `rank` is a
/// rank's product with its part of the weight, `sampler` the sampler for one chip, `take` the
/// gather of the picked rows, for a head that has them.
fn head_differs(
    all: &DeclaredWire,
    rank: &DeclaredWire,
    sampler: &DeclaredWire,
    take: Option<&DeclaredWire>,
) -> Option<String> {
    let c = &all.contract;
    let e = &c.events[0];
    let words_of = |d: &DeclaredWire, n: &BodyNodeWire| d.ops[n.op as usize].clone();
    let of = |n: usize| c.body.get(n).map(|b| (words_of(all, b), &b.args));
    let mut ports = c.inputs.iter();
    // Whether chip 0 alone has the token, for the next step.
    let stays = all.buffers.iter().any(|b| whose(b.name).0 == "beside");
    let (mut pre, mut post): (Vec<AssertWire>, Vec<AssertWire>) = (vec![], vec![]);
    let mut stores = vec![];
    for r in 0..RANKS {
        let own = |n: &str| match n {
            "d" => String::new(),
            n => format!("{n}{r}"),
        };
        let product = under_names_of(all, rank, own);
        // The picked rows are gathered from the norm's, and each rank stores its own of them.
        let x = match take {
            None => product.inputs[0].clone(),
            Some(take) => {
                let gather = under_names_of(all, take, |n| match n {
                    "pick_rows" => n.into(),
                    "out" => format!("k{r}"),
                    n => format!("{n}{r}"),
                });
                stores.extend(gather.outputs.iter().map(|o| o.view.clone()));
                pre.extend(
                    gather.events[0]
                        .int_pre
                        .iter()
                        .filter(|a| !pre.contains(a))
                        .cloned()
                        .collect::<Vec<_>>(),
                );
                gather.inputs[0].clone()
            }
        };
        let first = c.inputs.len() - ports.len();
        if ports.next() != Some(&x) || ports.next() != Some(&product.inputs[1]) {
            return Some(format!("rank {r}: other operands"));
        }
        let args = [first, first + 1]
            .map(|i| OperandWire::Input(i as u64))
            .to_vec();
        if of(r as usize) != Some((words_of(rank, &rank.contract.body[0]), &args)) {
            return Some(format!("rank {r}: another product"));
        }
        let token = under_names_of(all, sampler, |n| match n {
            "out" => format!("out{r}"),
            n => n.into(),
        });
        if r == 0 || !stays {
            post.extend(token.events[0].int_post.clone());
            stores.extend(token.outputs.iter().map(|o| o.view.clone()));
        }
        if r == 0 {
            let asked = token.events[0].int_pre.iter();
            let new: Vec<_> = asked.filter(|a| !pre.contains(a)).cloned().collect();
            pre.extend(new);
        }
    }
    let parts: Vec<_> = (0..RANKS).map(OperandWire::Body).collect();
    if !of(RANKS as usize).is_some_and(|(words, args)| words.0 == "coral/concat" && *args == parts)
    {
        return Some("another join".into());
    }
    let tables = under_names_of(all, sampler, str::to_string);
    let first = c.inputs.len() - ports.len();
    let mut last = vec![OperandWire::Body(RANKS)];
    for (at, p) in tables.inputs[1..].iter().enumerate() {
        if ports.next() != Some(p) {
            return Some("other settings of the choice".into());
        }
        last.push(OperandWire::Input((first + at) as u64));
    }
    if ports.next().is_some() || c.body.len() != RANKS as usize + 2 {
        return Some("more than the head and the sampler".into());
    }
    if of(RANKS as usize + 1) != Some((words_of(sampler, &sampler.contract.body[0]), &last)) {
        return Some("another choice".into());
    }
    let token = OperandWire::Body(RANKS + 1);
    let tokens = c.outputs.iter().filter(|o| o.source == token).count();
    if tokens != if stays { 1 } else { RANKS as usize } {
        return Some(format!("{tokens} ranks get the token"));
    }
    if stays {
        if let Some(why) = said_beside(all, 0) {
            return Some(why);
        }
    }
    let same =
        |a: &[ViewWire], b: &[ViewWire]| a.len() == b.len() && a.iter().all(|v| b.contains(v));
    let given: Vec<ViewWire> = c.outputs.iter().map(|o| o.view.clone()).collect();
    if !same(&given, &stores) {
        return Some("other results".into());
    }
    let alike =
        |a: &[AssertWire], b: &[AssertWire]| a.len() == b.len() && a.iter().all(|f| b.contains(f));
    if !alike(&e.int_pre, &pre) || !alike(&e.int_post, &post) {
        return Some(format!(
            "other facts: {:?} {:?}, not {pre:?} {post:?}",
            e.int_pre, e.int_post
        ));
    }
    None
}

/// Whether `v` is an array of `bytes` bytes whole, under no condition.
fn is_whole(v: &ViewWire, bytes: u64) -> bool {
    let [cell] = &v.cells[..] else {
        return false;
    };
    let points: i64 = v.bounds.iter().map(|b| b.constant).product();
    v.guards.is_empty()
        && v.bounds.iter().all(|b| b.terms.is_empty())
        && (cell.offset.words.is_empty() && cell.offset.linear.constant == 0)
        && points * cell.width as i64 == bytes as i64
}

/// What `all` says of the arrays beside the token's, one on each chip but chip 0: each is handed to
/// the launch once, from its first byte on, and no operand, result or fact names it. `loads`: how
/// many loads of it are said, each of the whole array under no condition. A feed takes it, and may
/// read the place though nothing comes of it, so one is said; a head only stores there, what is
/// nobody's value. `None`: that and no more.
fn said_beside(all: &DeclaredWire, loads: usize) -> Option<String> {
    let c = &all.contract;
    let e = &c.events[0];
    for r in 1..RANKS {
        let at = all
            .buffers
            .iter()
            .position(|b| b.name == format!("beside{r}"));
        let Some(at) = at.map(|at| BufferIxWire(at as u64)) else {
            return Some(format!("chip {r} hands in no array of its own"));
        };
        let names = |v: &ViewWire| of_view(v).contains(&at);
        let bytes = all.buffers[at.0 as usize].bytes.expect("an array");
        let of: Vec<&ViewWire> = e.reads.iter().filter(|v| names(v)).collect();
        if of.len() != loads || !of.iter().all(|v| is_whole(v, bytes)) {
            return Some(format!("other loads of beside{r}"));
        }
        let said =
            c.inputs.iter().any(|p| names(&p.view)) || c.outputs.iter().any(|o| names(&o.view));
        let mut facts = e.int_pre.iter().chain(&e.int_post);
        if said || facts.any(|f| fact_buffers(f).contains(&at)) {
            return Some(format!("something is said of beside{r}"));
        }
        let first = |a: &&ArgWire| match a {
            ArgWire::Ptr { buffer, offset } => {
                *buffer == at && offset.linear.constant == 0 && offset.words.is_empty()
            }
            _ => false,
        };
        if e.launches[0].args.iter().filter(first).count() != 1 {
            return Some(format!("beside{r} is not handed in once"));
        }
    }
    None
}

/// A head with its parts: a rank's product and the sampler, and the gather of the picked rows.
type Head = (
    &'static str,
    DeclaredWire,
    [DeclaredWire; 2],
    Option<DeclaredWire>,
);

/// The heads of Llama, at each step whose rows all give a token and for the rows that a longer
/// step picks, the two of Qwen3.6, those of Gemma at each of its steps, and the two of
/// DeepSeek-V2-Lite, each with its parts.
fn heads() -> Vec<Head> {
    // Row 5 is a rank's part of the head. The sampler's row 1 is that of a step whose rows all give
    // a token, row 0 that of the picked ones.
    let parts = |sampler, rows| {
        [
            made(share_texts::product::said(5, &[rows])),
            made(single::sampler::said(sampler, &[rows])),
        ]
    };
    let gated_parts = |sampler, picks| {
        [
            made(gated_share_texts::product::said(3, &[picks])),
            made(single::sampler::said(sampler, &[picks])),
        ]
    };
    let latent_parts = |sampler| {
        [
            made(latent_share_texts::product::said(5, &[32])),
            made(single::sampler::said(sampler, &[32])),
        ]
    };
    // Row 5 is a rank's part of Gemma's head.
    let gemma_parts = |sampler, rows| {
        [
            made(gemma_share_texts::product::said(5, &[rows])),
            made(single::sampler::said(sampler, &[rows])),
        ]
    };
    let mut all = vec![];
    for (rows, requests) in STEPS {
        all.push(if rows == requests {
            let head = made(all_heads_sampled::said(0, &[rows]));
            ("head", head, parts(1, rows), None)
        } else {
            let sizes = [requests, rows];
            let head = made(all_picked_heads_sampled::said(0, &sizes));
            let take = made(single::take_rows::said(0, &sizes));
            ("picked head", head, parts(0, requests), Some(take))
        });
    }
    // Those whose token stays on chip 0, of Llama and of Qwen3.6.
    all.push((
        "Llama's head kept on a chip",
        made(all_heads_once::said(0, &[32])),
        parts(1, 32),
        None,
    ));
    all.push((
        "Llama's picked head kept on a chip",
        made(all_picked_heads_once::said(0, &[256, 512])),
        parts(0, 256),
        Some(made(single::take_rows::said(0, &[256, 512]))),
    ));
    all.push((
        "head of 248,320 kept on a chip",
        made(all_heads_once::said(2, &[32])),
        gated_parts(3, 32),
        None,
    ));
    all.push((
        "picked head of 248,320 kept on a chip",
        // Behind the four of Gemma.
        made(all_picked_heads_once_plus_one::said(4, &[256, 512])),
        gated_parts(2, 256),
        Some(made(single::take_rows::said(1, &[256, 512]))),
    ));
    for (n, (rows, requests)) in GEMMA_STEPS.into_iter().enumerate() {
        all.push(if n < 2 {
            let head = made(all_heads_sampled::said(1, &[rows]));
            ("head of 262,208", head, gemma_parts(5, rows), None)
        } else {
            // Behind the row of Qwen3.6 and the two takes of other widths, a row for each step.
            let (row, sizes) = (n as u64 - 2, [requests, rows]);
            let head = made(all_picked_heads_plus_one::said(row, &sizes));
            let take = made(single::take_rows::said(2 + row, &sizes));
            let parts = gemma_parts(4, requests);
            ("picked head of 262,208", head, parts, Some(take))
        });
        // The same whose token stays on chip 0.
        all.push(if n < 2 {
            let head = made(all_heads_once::said(1, &[rows]));
            ("head kept on a chip", head, gemma_parts(5, rows), None)
        } else {
            let (row, sizes) = (n as u64 - 2, [requests, rows]);
            let head = made(all_picked_heads_once_plus_one::said(row, &sizes));
            let take = made(single::take_rows::said(2 + row, &sizes));
            let parts = gemma_parts(4, requests);
            ("picked head kept on a chip", head, parts, Some(take))
        });
    }
    all.push((
        "head of 102,400",
        made(all_heads_sampled::said(2, &[32])),
        latent_parts(7),
        None,
    ));
    all.push((
        "picked head of 102,400",
        made(all_picked_heads_sampled::said(1, &[32, 512])),
        latent_parts(6),
        Some(made(single::take_rows::said(6, &[32, 512]))),
    ));
    all
}

#[test]
fn the_head_is_the_ranks_products_joined_and_sampled() {
    for (name, all, [rank, sampler], take) in &heads() {
        assert_eq!(
            head_differs(all, rank, sampler, take.as_ref()),
            None,
            "{name}"
        );
    }
}

/// Planted in each head: two ranks' weights exchanged, two parts joined in each other's place, a
/// rank without its token, and the choice by another one's settings.
#[test]
fn a_wrong_head_is_seen() {
    for (name, all, [rank, sampler], take) in &heads() {
        let why = |bad: &DeclaredWire| {
            head_differs(bad, rank, sampler, take.as_ref())
                .unwrap_or_else(|| panic!("{name}: not seen"))
        };
        let (a, b) = (buffer_of(all, 3, &["w"]), buffer_of(all, 5, &["w"]));
        let mut bad = all.clone();
        renamed(&mut bad.contract, &|x| match x {
            x if x == a => b,
            x if x == b => a,
            x => x,
        });
        assert_eq!(why(&bad), "rank 3: other operands", "{name}");
        let mut bad = all.clone();
        bad.contract.body[RANKS as usize].args.swap(3, 5);
        assert_eq!(why(&bad), "another join", "{name}");
        let mut bad = all.clone();
        bad.contract.outputs.pop();
        let left = if name.contains("kept on a chip") {
            0
        } else {
            7
        };
        assert_eq!(why(&bad), format!("{left} ranks get the token"), "{name}");
        let mut bad = all.clone();
        bad.contract.body[RANKS as usize + 1].args.swap(1, 2);
        assert_eq!(why(&bad), "another choice", "{name}");
        // The sampler's own words, one of them another; a fact that is not asked; and a wider range
        // of the token.
        let sample = all.contract.body[RANKS as usize + 1].op as usize;
        assert_eq!(all.ops[sample].0, "coral/sample");
        let mut bad = all.clone();
        bad.ops[sample].1[0] = Some(7);
        assert_eq!(why(&bad), "another choice", "{name}");
        let mut bad = all.clone();
        bad.contract.events[0].int_pre.pop().expect("a fact");
        assert!(why(&bad).starts_with("other facts"), "{name}");
        let mut bad = all.clone();
        let last = bad.contract.events[0].int_post.last_mut().expect("a range");
        let AssertWire::AllHold { conclusion, .. } = last else {
            panic!("{last:?}")
        };
        conclusion.linear.constant += 1;
        assert!(why(&bad).starts_with("other facts"), "{name}");
        // The settings are one table of the host's, without a rank.
        let once = |n: &str| all.buffers.iter().filter(|b| whose(b.name).0 == n).count();
        assert_eq!([once("words"), once("pos")], [1, 1], "{name}");
    }
}
