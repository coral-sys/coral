//! **The contracts over all ranks of a layer of width 2,048, of Qwen3.6 and of DeepSeek-V2-Lite,
//! say what those of one rank say, joined where the plan joins them.** The contract that is wanted
//! is made from the texts of one rank: each rank's ports, nodes, reads, writes, facts and arguments
//! under its own buffers, rank after rank up to each join, and one node for each join. The text
//! over all ranks is held against it whole.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../ranks_alike/renamed.rs"]
mod renamed;
mod share_texts;

use renamed::renamed;
use coral_one_chip_kernels::contracts::choose;
use coral_kernel_tpu::contracts::ranks::experts::{all_experts, all_experts_shared, all_routes};
use coral_kernel_tpu::contracts::ranks::recurrent::all_head_norms;
use coral_plan_schema::data::*;
use coral_plan_schema::declared::{DeclaredWire, DeclaredWords};
use coral_plan_schema::ids::BufferIxWire;

const RANKS: u64 = 8;

/// A node by its words, its length and what it takes.
type Node = (DeclaredWords, AffineWire, Vec<OperandWire>);

/// What a contract says, with its operators by their words.
#[derive(Clone, Default)]
struct Said {
    ports: Vec<PortWire>,
    nodes: Vec<Node>,
    results: Vec<OutputWire>,
    reads: Vec<ViewWire>,
    writes: Vec<ViewWire>,
    before: Vec<AssertWire>,
    after: Vec<AssertWire>,
    args: Vec<ArgWire>,
}

fn nodes_of(d: &DeclaredWire, body: &[BodyNodeWire]) -> Vec<Node> {
    let of = |n: &BodyNodeWire| (d.ops[n.op as usize].clone(), n.len.clone(), n.args.clone());
    body.iter().map(of).collect()
}

impl Said {
    fn of(d: &DeclaredWire) -> Said {
        let c = &d.contract;
        let [e] = &c.events[..] else {
            panic!("{} events", c.events.len());
        };
        let [l] = &e.launches[..] else {
            panic!("{} launches", e.launches.len());
        };
        Said {
            ports: c.inputs.clone(),
            nodes: nodes_of(d, &c.body),
            results: c.outputs.clone(),
            reads: e.reads.clone(),
            writes: e.writes.clone(),
            before: e.int_pre.clone(),
            after: e.int_post.clone(),
            args: l.args.clone(),
        }
    }

    /// Adds what `own` says beside its ports, nodes and results.
    fn beside(&mut self, own: Said) {
        // A table that all ranks have is read once.
        for v in own.reads {
            if !self.reads.contains(&v) {
                self.reads.push(v);
            }
        }
        self.writes.extend(own.writes);
        // A fact without a rank's buffer, and a table that all have, are said once.
        for (all, more) in [(&mut self.before, own.before), (&mut self.after, own.after)] {
            for f in more
                .into_iter()
                .filter(|f| !all.contains(f))
                .collect::<Vec<_>>()
            {
                all.push(f);
            }
        }
        for a in own.args {
            if !self.args.contains(&a) {
                self.args.push(a);
            }
        }
    }
}

/// `one` as rank `r` has it: its buffers under the numbers that `all` has for their names with the
/// rank behind them, or without a rank for a table that all have once.
fn of_rank(all: &DeclaredWire, one: &DeclaredWire, r: u64) -> Said {
    let mut own = one.clone();
    renamed(&mut own.contract, &|b| {
        let name = one.buffers[b.0 as usize].name;
        let at = |name: &str| all.buffers.iter().position(|o| o.name == name);
        let at = at(&format!("{name}{r}")).or_else(|| at(name));
        BufferIxWire(at.map_or(u64::MAX, |at| at as u64))
    });
    Said::of(&own)
}

/// A node that joins the ranks' parts of the value of one node.
struct Join {
    /// The node of one rank.
    after: usize,
    /// The words of the join.
    words: DeclaredWords,
    /// Its length: that of a part, so many times.
    times: i64,
}

/// `one` on every rank, with `joins`: a rank's nodes up to a join, rank after rank, the join, and
/// what stands behind takes its value. The nodes `once` rank 0 makes for all, and what they alone
/// read is asked of rank 0 alone.
fn on_all(all: &DeclaredWire, one: &DeclaredWire, joins: &[Join], once: &[usize]) -> Said {
    let mut ranks: Vec<Said> = (0..RANKS).map(|r| of_rank(all, one, r)).collect();
    let made = |r: usize, n: usize| r == 0 || !once.contains(&n);
    let reads = |n: usize, i: usize| {
        let is = |a: &OperandWire| match a {
            OperandWire::Input(p) => *p as usize == i,
            OperandWire::Body(_) => false,
            OperandWire::Carry { init, .. } | OperandWire::Extended { init, .. } => {
                *init as usize == i
            }
        };
        ranks[0].nodes[n].2.iter().any(is)
    };
    // The ports of all ranks, in their order.
    let ports: Vec<(usize, usize)> = (0..ranks.len())
        .flat_map(|r| (0..ranks[0].ports.len()).map(move |i| (r, i)))
        .filter(|(r, i)| (0..ranks[0].nodes.len()).any(|n| made(*r, n) && reads(n, *i)))
        .collect();
    // What rank 0 alone is asked of has no buffer of another rank.
    let nobodys = |v: &ViewWire| v.cells.iter().any(|c| c.buffer.0 == u64::MAX);
    for own in ranks.iter_mut().skip(1).filter(|_| !once.is_empty()) {
        own.reads.retain(|v| !nobodys(v));
        own.args
            .retain(|a| !matches!(a, ArgWire::Ptr { buffer, .. } if buffer.0 == u64::MAX));
    }
    // Where each rank's node stands, and each join behind its parts.
    let mut order: Vec<Result<(usize, usize), &Join>> = vec![];
    let mut from = 0;
    for join in joins.iter().map(Some).chain([None]) {
        let to = join.map_or(ranks[0].nodes.len(), |j| j.after + 1);
        let own = (0..ranks.len()).flat_map(|r| (from..to).map(move |n| (r, n)));
        order.extend(own.filter(|(r, n)| made(*r, *n)).map(Ok));
        order.extend(join.map(Err));
        from = to;
    }
    let own = |r: usize, n: usize| {
        let r = if made(r, n) { r } else { 0 };
        let at = order
            .iter()
            .position(|o| matches!(o, Ok(o) if *o == (r, n)));
        at.expect("a node") as u64
    };
    let value = |r: usize, n: u64| {
        let join = |o: &Result<_, &Join>| matches!(o, Err(j) if j.after as u64 == n);
        let joined = order.iter().position(join);
        joined.map_or_else(|| own(r, n as usize), |at| at as u64)
    };
    let port = |r: usize, i: u64| {
        let at = ports.iter().position(|p| *p == (r, i as usize));
        at.expect("a port of the rank") as u64
    };
    let of = |r: usize, a: &OperandWire| match a {
        OperandWire::Input(i) => OperandWire::Input(port(r, *i)),
        OperandWire::Body(b) => OperandWire::Body(value(r, *b)),
        OperandWire::Carry { init, body, cont } => OperandWire::Carry {
            init: port(r, *init),
            body: value(r, *body),
            cont: cont.clone(),
        },
        OperandWire::Extended {
            init,
            body,
            count,
            own,
        } => OperandWire::Extended {
            init: port(r, *init),
            body: value(r, *body),
            count: count.clone(),
            own: own.clone(),
        },
    };
    let mut said = Said::default();
    said.nodes.extend(order.iter().map(|o| match o {
        Ok((r, n)) => {
            let (words, len, args) = &ranks[*r].nodes[*n];
            let args = args.iter().map(|a| of(*r, a)).collect();
            (words.clone(), len.clone(), args)
        }
        Err(j) => {
            let mut len = ranks[0].nodes[j.after].1.clone();
            len.linear.constant *= j.times;
            let parts = (0..ranks.len()).map(|r| OperandWire::Body(own(r, j.after)));
            (j.words.clone(), len, parts.collect())
        }
    }));
    for (r, own) in ranks.into_iter().enumerate() {
        let there = ports.iter().filter(|p| p.0 == r);
        said.ports.extend(there.map(|p| own.ports[p.1].clone()));
        said.results.extend(own.results.iter().map(|o| OutputWire {
            source: of(r, &o.source),
            ..o.clone()
        }));
        said.beside(own);
    }
    said
}

fn in_order<T: std::fmt::Debug>(all: &[T]) -> Vec<String> {
    let mut all: Vec<String> = all.iter().map(|x| format!("{x:?}")).collect();
    all.sort_unstable();
    all
}

/// The first thing in which `all` is not what is wanted.
fn differs(all: &DeclaredWire, want: &Said) -> Option<String> {
    let is = Said::of(all);
    let first = |is: &[String], want: &[String]| {
        let at = (0..is.len().max(want.len())).find(|i| is.get(*i) != want.get(*i));
        at.map(|i| format!("{i}: {:?} and not {:?}", is.get(i), want.get(i)))
    };
    let plain = |a: &[Node]| a.iter().map(|n| format!("{n:?}")).collect::<Vec<_>>();
    let ports = |a: &[PortWire]| a.iter().map(|n| format!("{n:?}")).collect::<Vec<_>>();
    [
        ("port", first(&ports(&is.ports), &ports(&want.ports))),
        ("node", first(&plain(&is.nodes), &plain(&want.nodes))),
        (
            "result",
            first(&in_order(&is.results), &in_order(&want.results)),
        ),
        ("read", first(&in_order(&is.reads), &in_order(&want.reads))),
        (
            "write",
            first(&in_order(&is.writes), &in_order(&want.writes)),
        ),
        (
            "fact before",
            first(&in_order(&is.before), &in_order(&want.before)),
        ),
        (
            "fact after",
            first(&in_order(&is.after), &in_order(&want.after)),
        ),
        (
            "argument",
            first(&in_order(&is.args), &in_order(&want.args)),
        ),
    ]
    .into_iter()
    .find_map(|(what, why)| Some(format!("{what} {}", why?)))
}

fn made(of: Result<DeclaredWire, coral_plan_contract_builders::WhyNot>) -> DeclaredWire {
    of.unwrap_or_else(|e| panic!("no contract at these sizes: {e:?}"))
}

/// The buffers of all ranks are those of one, each of the same size and use; those of `once` are
/// there once, under these names.
fn same_buffers(all: &DeclaredWire, of: &[&DeclaredWire], inside: &[&str], once: &[&str]) {
    let one = of.iter().flat_map(|d| &d.buffers);
    let one: Vec<_> = one.filter(|b| !inside.contains(&b.name)).collect();
    let each = one.len() - once.len();
    assert_eq!(all.buffers.len(), RANKS as usize * each + once.len());
    for name in once {
        assert!(all.buffers.iter().any(|b| b.name == *name), "{name}");
    }
    for b in &all.buffers {
        let name = b.name.trim_end_matches(|c: char| c.is_ascii_digit());
        let rank = &b.name[name.len()..];
        assert!(
            once.contains(&b.name) || rank.parse::<u64>().is_ok_and(|r| r < RANKS),
            "{}",
            b.name
        );
        let own = one.iter().find(|o| o.name == name);
        let own = own.unwrap_or_else(|| panic!("no rank has {}", b.name));
        assert_eq!(
            (own.bytes, own.requests, own.usage),
            (b.bytes, b.requests, b.usage),
            "{}",
            b.name
        );
    }
}

fn words(id: &'static str, of: &[u64]) -> DeclaredWords {
    (id, of.iter().copied().map(Some).collect())
}

/// The experts over all ranks and what they have to be: the parts of the routed experts' results
/// are added up before a row's shares are put on them, those of the shared expert before its gate;
/// and what stands behind a sum rank 0 makes for all, with the first of the gate's numbers that the
/// ranks make.
fn experts(rows: i64) -> (DeclaredWire, Said) {
    let (all, one) = (
        made(all_experts::said(0, &[rows])),
        made(share_texts::experts::said(0, &[rows])),
    );
    let ids: Vec<&str> = nodes_of(&one, &one.contract.body)
        .iter()
        .map(|n| n.0 .0)
        .collect();
    let routed = ids.iter().position(|id| *id == "coral/expert-sum");
    let shared = ids.iter().position(|id| *id == "coral/gated-sigmoid");
    // Before the gate stands the product that gives its one number.
    let joins = [
        (routed.expect("a sum") - 1, 8 * 2048),
        (shared.expect("a gate") - 2, 2048),
    ];
    let [routed_parts, shared_parts] = joins.map(|(after, n)| Join {
        after,
        words: words("coral/add", &[n, RANKS, 0]),
        times: 1,
    });
    let gate = shared.expect("a gate");
    let numbers = Join {
        after: gate - 1,
        words: words("coral/concat", &[1; 1 + RANKS as usize]),
        times: RANKS as i64,
    };
    let once = [routed.expect("a sum"), gate, gate + 1];
    assert_eq!(once[2] + 1, ids.len(), "the row is the last node");
    same_buffers(&all, &[&one], &[], &["weights0"]);
    let mut want = on_all(&all, &one, &[routed_parts, shared_parts, numbers], &once);
    // The gate takes the first number out of the row of all.
    let row = want.nodes.len() - 3;
    let behind = |a: &mut OperandWire| match a {
        OperandWire::Body(b) if *b as usize >= row => *b += 1,
        _ => {}
    };
    let one_number = want.nodes[row - 1].1.clone();
    for node in &mut want.nodes[row + 1..] {
        node.2.iter_mut().for_each(behind);
    }
    want.results.iter_mut().for_each(|o| behind(&mut o.source));
    let first = words("coral/slice", &[1, RANKS, 0, 1]);
    let first = (first, one_number, vec![OperandWire::Body(row as u64)]);
    want.nodes.insert(row + 1, first);
    (all, want)
}

/// The experts with a shared block that has no gate: the parts of the routed experts' results are
/// added up before a row's shares are put on them, those of the block before it is added.
fn experts_shared(rows: i64) -> (DeclaredWire, Said) {
    let (all, one) = (
        made(all_experts_shared::said(0, &[rows])),
        made(share_texts::experts_shared::said(0, &[rows])),
    );
    let ids: Vec<&str> = nodes_of(&one, &one.contract.body)
        .iter()
        .map(|n| n.0 .0)
        .collect();
    let of = |id| ids.iter().position(|at| *at == id).expect("such a node");
    let joins = [
        (of("coral/expert-sum") - 1, 6 * 2048),
        (of("coral/add") - 1, 2048),
    ];
    let joins = joins.map(|(after, n)| Join {
        after,
        words: words("coral/add", &[n, RANKS, 0]),
        times: 1,
    });
    same_buffers(&all, &[&one], &[], &[]);
    let want = on_all(&all, &one, &joins, &[]);
    (all, want)
}

/// Qwen's router.
fn routes(rows: i64) -> (DeclaredWire, Said) {
    let product = made(share_texts::product::said(0, &[rows]));
    routes_of(0, rows, product, 32)
}

/// That of DeepSeek-V2-Lite: its scores are f32, and the shares are not divided by their sum.
fn wide_routes(rows: i64) -> (DeclaredWire, Said) {
    let product = made(share_texts::wide_product::said(0, &[rows]));
    routes_of(1, rows, product, 8)
}

/// A router over all ranks, row `row` of its contract, and what it has to be: the products, `each`
/// scores a rank, side by side, and behind them the one choice of the mesh's own contract, whose
/// two results each rank gets.
fn routes_of(row: u64, rows: i64, mut product: DeclaredWire, each: u64) -> (DeclaredWire, Said) {
    let all = made(all_routes::said(row, &[rows]));
    let choice = made(choose::said(row, &[rows]));
    let result = product.buffers.iter_mut().find(|b| b.name == "d");
    result.expect("a result").name = "scores";
    let join = Join {
        after: 0,
        words: words(
            "coral/concat",
            &[1, each, each, each, each, each, each, each, each],
        ),
        times: RANKS as i64,
    };
    same_buffers(&all, &[&product, &choice], &["scores", "logits"], &[]);
    let mut want = on_all(&all, &product, &[join], &[]);
    // The scores lie nowhere.
    want.results.clear();
    want.writes.clear();
    let own = |a: &ArgWire| !matches!(a, ArgWire::Ptr { buffer, .. } if buffer.0 == u64::MAX);
    want.args.retain(own);
    let row = want.nodes.len() as u64 - 1;
    let behind = |a: &OperandWire| match a {
        OperandWire::Input(0) => OperandWire::Body(row),
        OperandWire::Body(b) => OperandWire::Body(row + 1 + b),
        other => panic!("the choice takes {other:?}"),
    };
    for (words, len, args) in Said::of(&choice).nodes {
        want.nodes
            .push((words, len, args.iter().map(behind).collect()));
    }
    for r in 0..RANKS {
        let mut given = of_rank(&all, &choice, r);
        given.reads.clear();
        given.args.retain(own);
        want.results
            .extend(given.results.iter().map(|o| OutputWire {
                source: behind(&o.source),
                ..o.clone()
            }));
        want.beside(given);
    }
    (all, want)
}

fn head_norms(rows: i64) -> (DeclaredWire, Said) {
    let (all, one) = (
        made(all_head_norms::said(0, &[rows])),
        made(share_texts::head_norm::said(0, &[rows])),
    );
    same_buffers(&all, &[&one], &[], &[]);
    let want = on_all(&all, &one, &[], &[]);
    (all, want)
}

fn cases() -> Vec<(String, DeclaredWire, Said)> {
    let mut all = vec![];
    for rows in [32, 512] {
        for (name, (is, want)) in [
            ("experts", experts(rows)),
            ("router", routes(rows)),
            ("shared block", experts_shared(rows)),
            ("f32 router", wide_routes(rows)),
            ("head norm", head_norms(rows)),
        ] {
            all.push((format!("{name} of {rows} rows"), is, want));
        }
    }
    all
}

#[test]
fn each_is_what_one_rank_has_joined_where_the_plan_joins_it() {
    let all = cases();
    assert_eq!(all.len(), 10);
    for (name, is, want) in &all {
        println!(
            "{name}: {} ports, {} nodes",
            want.ports.len(),
            want.nodes.len()
        );
        assert_eq!(differs(is, want), None, "{name}");
    }
}

/// A change of a contract.
type Fault = fn(&mut DeclaredWire);

/// The buffers `a` and `b` for each other, but in the launch.
fn exchanged(d: &mut DeclaredWire, a: &str, b: &str) {
    let of = |n: &str| d.buffers.iter().position(|o| o.name == n);
    let [a, b] = [a, b].map(|n| BufferIxWire(of(n).unwrap_or_else(|| panic!("no {n}")) as u64));
    let args = d.contract.events[0].launches[0].args.clone();
    renamed(&mut d.contract, &|x| match x {
        x if x == a => b,
        x if x == b => a,
        x => x,
    });
    d.contract.events[0].launches[0].args = args;
}

/// The last node of an operator.
fn last(d: &DeclaredWire, id: &str) -> usize {
    let is = |n: &BodyNodeWire| d.ops[n.op as usize].0 == id;
    d.contract.body.iter().rposition(is).expect("such a node")
}

/// The node of an operator that stands as number `n` of its kind.
fn nth(d: &DeclaredWire, id: &str, n: usize) -> usize {
    let all = d.contract.body.iter().enumerate();
    let mut own = all.filter(|(_, b)| d.ops[b.op as usize].0 == id);
    own.nth(n).expect("such a node").0
}

/// **Each wrong text is seen**, and by the part that is wrong.
#[test]
fn a_wrong_text_is_seen() {
    let faults: [(&str, &str, &str, Fault); 23] = [
        ("shared block", "two ranks' experts", "port", |d| {
            exchanged(d, "down3", "down5")
        }),
        (
            "shared block",
            "two ranks' rows of the block",
            "port",
            |d| exchanged(d, "shared_up3", "shared_up5"),
        ),
        ("shared block", "the block's gate for its up", "port", |d| {
            exchanged(d, "shared_gate3", "shared_up3")
        }),
        ("shared block", "the choice of another row", "port", |d| {
            let ids = d.buffers.iter().position(|b| b.name == "ids3");
            let ids = BufferIxWire(ids.expect("ids") as u64);
            let mut ports = d.contract.inputs.iter_mut();
            let port = ports.find(|p| p.view.cells[0].buffer == ids);
            port.expect("a port").view.cells[0].offset.linear.constant += 6 * 4;
        }),
        (
            "shared block",
            "two parts of the experts' sum",
            "node",
            |d| {
                let at = nth(d, "coral/add", 0);
                d.contract.body[at].args.swap(3, 5);
            },
        ),
        (
            "shared block",
            "two parts of the block's sum",
            "node",
            |d| {
                let at = nth(d, "coral/add", 1);
                d.contract.body[at].args.swap(3, 5);
            },
        ),
        ("shared block", "a rank's part for the sum", "node", |d| {
            let part = d.contract.body[nth(d, "coral/add", 1)].args[4].clone();
            let at = nth(d, "coral/add", 2 + 4);
            d.contract.body[at].args[1] = part;
        }),
        (
            "shared block",
            "a choice that nobody asks for",
            "fact before",
            |d| {
                d.contract.events[0].int_pre.pop();
            },
        ),
        ("f32 router", "scores of 16 bits", "node", |d| {
            let at = nth(d, "coral/matmul", 3);
            let op = d.contract.body[at].op as usize;
            d.ops[op].1[3] = Some(0);
        }),
        ("f32 router", "shares divided by their sum", "node", |d| {
            let at = last(d, "coral/expert-weights");
            let op = d.contract.body[at].op as usize;
            d.ops[op].1[3] = Some(1);
        }),
        ("f32 router", "two parts of the row", "node", |d| {
            let at = last(d, "coral/concat");
            d.contract.body[at].args.swap(3, 5);
        }),
        ("experts", "two ranks' experts", "port", |d| {
            exchanged(d, "down3", "down5")
        }),
        ("experts", "another rank's choice", "port", |d| {
            exchanged(d, "ids0", "ids7")
        }),
        ("experts", "a rank's part left out of a sum", "node", |d| {
            // Behind that sum the eight numbers of the gate, their row and the first of it.
            let at = last(d, "coral/gated-sigmoid") - 11;
            let part = d.contract.body[at].args[0].clone();
            d.contract.body[at].args[7] = part;
        }),
        (
            "experts",
            "a rank without the shared expert",
            "result",
            |d| {
                let routed = last(d, "coral/expert-sum") as u64;
                d.contract.outputs[7].source = OperandWire::Body(routed);
            },
        ),
        // Nothing says that the ranks' copies of a row are equal, so this gate may be another one.
        ("experts", "a rank with a gate of its own", "node", |d| {
            let gate = last(d, "coral/gated-sigmoid");
            let mut own = [gate, gate + 1].map(|n| d.contract.body[n].clone());
            let at = d.contract.body.len() as u64;
            own[0].args[0] = OperandWire::Body(gate as u64 - 10 + 3);
            own[1].args[1] = OperandWire::Body(at);
            d.contract.body.extend(own);
            d.contract.outputs[3].source = OperandWire::Body(at + 1);
        }),
        ("experts", "the number of the second rank", "node", |d| {
            let at = last(d, "coral/gated-sigmoid") - 1;
            let op = d.contract.body[at].op as usize;
            d.ops[op].1[2] = Some(1);
        }),
        ("router", "two ranks' scores", "port", |d| {
            exchanged(d, "w3", "w5")
        }),
        ("router", "two parts of the row", "node", |d| {
            let at = last(d, "coral/concat");
            d.contract.body[at].args.swap(3, 5);
        }),
        ("router", "shares for numbers", "result", |d| {
            let shares = d.contract.outputs[0].source.clone();
            d.contract.outputs[8].source = shares;
        }),
        ("router", "a rank with shares of its own", "node", |d| {
            let own = d.contract.body[last(d, "coral/expert-weights")].clone();
            d.contract.body.push(own);
            let at = d.contract.body.len() as u64 - 1;
            d.contract.outputs[3].source = OperandWire::Body(at);
        }),
        ("router", "a choice that nobody bounds", "fact after", |d| {
            d.contract.events[0].int_post.pop();
        }),
        ("head norm", "another rank's gate", "port", |d| {
            exchanged(d, "gate3", "gate5")
        }),
    ];
    let cases = cases();
    for (of, what, by, change) in faults {
        let mut seen = 0;
        for (name, is, want) in cases.iter().filter(|c| c.0.starts_with(of)) {
            let mut bad = is.clone();
            change(&mut bad);
            let why = differs(&bad, want).unwrap_or_else(|| panic!("{name}, {what}: not seen"));
            assert!(why.starts_with(by), "{name}, {what}: {why}");
            seen += 1;
        }
        assert_eq!(seen, 2, "{of}");
    }
}
