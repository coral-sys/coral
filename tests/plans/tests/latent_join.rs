//! **A store of latents and an attention over the same pool as one unit**
//! (`coral_plan_devices::declared::is_joined`), on the kernels' own contract parts `latent_in` and
//! `attend_latent`: a position of the pool is 640 numbers, a latent of 512, the turned key of 64
//! and 64 that nobody writes, on a rank with two of DeepSeek-V2-Lite's sixteen heads. The attention
//! reads the positions from before the step in the pool, and the step's own as values of the unit.
//! Nothing runs, and no server has these two contracts (`coral_cpu_kernels::unsent::latents`).
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_cpu_kernels::unsent::latents::{attends, stores};
use coral_plan_contract_builders::Variant;
use coral_kernel_tpu::contracts::ranks::latent::{all_attend_latent, all_latent_in};
use coral_kernel_tpu::pools::LATENTS_2;
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_plan_devices::declared::{is_joined, other_ports, reads_written};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::ids::ParamIxWire;
use coral_test_plans::contracts::contract_of;
use coral_test_plans::moved::renamed;
use std::collections::BTreeMap;

/// The buffers of the plan, by the names that a contract gives them: a rank's own have its number
/// behind the name, and the two weights have two names.
#[derive(Default)]
struct Names(BTreeMap<String, u64>);

impl Names {
    fn at(&mut self, name: String) -> u64 {
        let next = self.0.len() as u64;
        *self.0.entry(name).or_insert(next)
    }

    /// The contract of `row` on the plan's buffers, a buffer `x` of it under the name `to(x)`.
    fn placed<R: Copy + 'static>(
        &mut self,
        row: &Variant<R>,
        to: &dyn Fn(&str) -> String,
    ) -> ContractData {
        let of: BTreeMap<u64, u64> = row
            .buffers()
            .expect("buffers")
            .into_iter()
            .map(|(b, role, _, _)| (b.0, self.at(to(role))))
            .collect();
        let c = contract_of(row.contract().expect("a contract"));
        renamed(&c, &|b| BufferIx(of[&b.0]))
    }
}

/// A store, an attention, and how many buffers their plan has.
struct Pair {
    store: ContractData,
    attention: ContractData,
    buffers: u64,
}

/// The steps of 32 and of 512 rows, for 32 requests.
const STEPS: [usize; 2] = [32, 512];

/// The store and the attention of row `row` of each contract of one rank, for steps of `rows` rows.
/// The parameters: live rows, live requests, pages, requests that the table has room for.
fn pair(row: usize, rows: usize) -> Pair {
    let n = ParamIxWire;
    let a = stores::variant(row, n(0), rows, n(1), 32, n(2), 2_048, n(3)).expect("a row");
    let k = attends::variant(row, n(0), rows, n(1), 32, n(2), 2_048, n(3)).expect("a row");
    let mut names = Names::default();
    let store = names.placed(&a, &str::to_string);
    let weight = |x: &str| if x == "w" { "weight" } else { x }.to_string();
    let attention = names.placed(&k, &weight);
    Pair {
        store,
        attention,
        buffers: names.0.len() as u64,
    }
}

/// The same of the mesh's own contracts, over eight ranks: the turned queries `out` of the store
/// are the attention's `q`.
fn pair_of_the_mesh(rows: usize) -> Pair {
    let n = ParamIxWire;
    let most = LATENTS_2.MAX_PAGES;
    let a = all_latent_in::variant(0, n(0), rows, n(1), 32, n(2), most, n(3)).expect("a row");
    let k = all_attend_latent::variant(0, n(0), rows, n(1), 32, n(2), most, n(3)).expect("a row");
    let mut names = Names::default();
    let store = names.placed(&a, &str::to_string);
    let later = |x: &str| {
        let (name, rank) = x.split_at(x.len() - 1);
        match name {
            "q" => format!("out{rank}"),
            "w" => format!("weight{rank}"),
            "out" => format!("result{rank}"),
            _ => x.to_string(),
        }
    };
    let attention = names.placed(&k, &later);
    Pair {
        store,
        attention,
        buffers: names.0.len() as u64,
    }
}

fn first_buffer(v: &ViewData) -> u64 {
    v.cells[0].buffer.0
}

/// The byte at which the first cell of `v` begins: in a pool, that of a position.
fn byte(v: &ViewData) -> i64 {
    v.cells[0].offset.linear.constant
}

/// Whether `o` is stored in a row of a pool, and not in a row of the step.
fn in_a_pool(o: &OutputData) -> bool {
    !o.live.is_empty()
}

/// `k` behind `a` as one contract, made by the words of the rule (`joined.rs`): a port that reads
/// what `a` stored for each row of the step is that value, and one over a pool in which `a` stores
/// ends before the step and goes on with the value that lies at the same byte of a position.
fn unit(p: &Pair) -> ContractData {
    let (a, k) = (&p.store, &p.attention);
    let handed: Vec<u64> = a
        .outputs
        .iter()
        .filter(|o| !in_a_pool(o))
        .map(|o| first_buffer(&o.view))
        .collect();
    let mut one = a.clone();
    let (event, then) = (&mut one.events[0], &k.events[0]);
    for x in &then.launches[0].args {
        let ArgData::Ptr { buffer, .. } = x else {
            panic!("a program takes pointers alone");
        };
        let named = |y: &ArgData| matches!(y, ArgData::Ptr { buffer: b, .. } if b == buffer);
        if !event.launches[0].args.iter().any(named) {
            event.launches[0].args.push(x.clone());
        }
    }
    let kept = then
        .reads
        .iter()
        .filter(|v| !handed.contains(&first_buffer(v)));
    event.reads.extend(kept.cloned());
    event.writes.extend(then.writes.iter().cloned());
    // What both ask for stands once, and what the store leaves is not asked for.
    let first = &a.events[0];
    let said = first.int_pre.iter().chain(&first.int_post);
    let alone = |f: &AssertData| {
        let mut c = a.clone();
        (c.events[0].int_pre, c.events[0].int_post) = (vec![f.clone()], vec![]);
        c
    };
    let new = |f: &&AssertData| !said.clone().any(|g| same_contract(&alone(f), &alone(g)));
    let asked: Vec<AssertData> = then.int_pre.iter().filter(new).cloned().collect();
    event.int_pre.extend(asked);
    let mut taken = vec![];
    for port in &k.inputs {
        let b = first_buffer(&port.view);
        let mut there = a.outputs.iter().filter(|o| first_buffer(&o.view) == b);
        if handed.contains(&b) {
            taken.push(there.next().expect("a value").source.clone());
            continue;
        }
        let init = one.inputs.len() as u64;
        let stored = there.find(|o| byte(&o.view) == byte(&port.view));
        let Some(stored) = stored else {
            one.inputs.push(port.clone());
            taken.push(OperandData::Input(init));
            continue;
        };
        let OperandData::Body(body) = stored.source else {
            panic!("the store passes on a port");
        };
        taken.push(OperandData::Extended {
            init,
            body,
            count: port.members.clone(),
            own: OwnItemsData::up_to_reader(),
        });
        // `len[r] - T[r + 1] + T[r]` positions are from before the step.
        let mut old = port.clone();
        let first = &port.pin.as_ref().expect("a request").guards[0].words[0].1;
        let mut words = port.members.words.clone();
        words.push((1, first.clone()));
        old.members.linear.constant = 0;
        old.members.linear.terms.clear();
        old.members.words.clone_from(&words);
        let ends = &mut old.view.guards[2];
        ends.linear.constant = -1;
        ends.linear.terms = vec![(-1, VarData::Dim(1))];
        ends.words = words;
        one.inputs.push(old);
    }
    let nodes = a.body.len() as u64;
    let operand = |x: &OperandData| match x {
        OperandData::Input(p) => taken[*p as usize].clone(),
        OperandData::Body(b) => OperandData::Body(nodes + b),
        _ => panic!("a part has neither"),
    };
    one.body.extend(k.body.iter().map(|b| BodyNodeData {
        args: b.args.iter().map(operand).collect(),
        ..b.clone()
    }));
    one.outputs.extend(k.outputs.iter().map(|o| OutputData {
        source: operand(&o.source),
        ..o.clone()
    }));
    one
}

type Said = Result<(), (usize, &'static str)>;

fn says(p: &Pair, one: &ContractData) -> Said {
    is_joined(&vec![&p.store, &p.attention], p.buffers, one)
}

/// The bytes of a position at which the values lie that `p` stores in the first pool.
fn stored_at(p: &Pair) -> Vec<i64> {
    let mut all = p.store.outputs.iter().filter(|o| in_a_pool(o)).peekable();
    let pool = first_buffer(&all.peek().expect("a pool").view);
    all.filter(|o| first_buffer(&o.view) == pool)
        .map(|o| byte(&o.view))
        .collect()
}

/// **The store and the attention are one contract**: with the padding and without it, for requests
/// of 64 pages and of 1,024, and as the mesh has them, over eight ranks.
#[test]
fn a_store_of_latents_goes_on_into_its_attention() {
    let mut all = vec![];
    for rows in STEPS {
        for (row, name) in [
            "640 numbers, 64 pages",
            "640 numbers, 1,024 pages",
            "576 numbers, 64 pages",
        ]
        .iter()
        .enumerate()
        {
            all.push((
                format!("a rank, {name} a request, {rows} rows"),
                pair(row, rows),
            ));
        }
        all.push((
            format!("the mesh's eight ranks, {rows} rows"),
            pair_of_the_mesh(rows),
        ));
    }
    let mut wrong = vec![];
    for (name, p) in &all {
        assert_eq!(stored_at(p), [0, 1_024], "{name}");
        let one = unit(p);
        let args = one.body.iter().flat_map(|b| &b.args);
        let on = args
            .filter(|x| matches!(x, OperandData::Extended { .. }))
            .count();
        let said = says(p, &one);
        println!("JOIN {name}: {on} ports go on, {said:?}");
        if said.is_err()
            || on
                != p.attention
                    .body
                    .iter()
                    .filter(|b| b.args.len() == 5)
                    .count()
                    * 2
        {
            wrong.push((name, on, said));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// The attention of the unit has an operand of a latent and one of a key; each its body node.
fn going_on(one: &mut ContractData) -> Vec<&mut u64> {
    let args = one.body.iter_mut().flat_map(|b| &mut b.args);
    args.filter_map(|x| match x {
        OperandData::Extended { body, .. } => Some(body),
        _ => None,
    })
    .collect()
}

/// `c` with the cells at byte `from` of a position moved to byte `to`, in its reads or its writes.
fn with_key_at(c: &ContractData, to: i64) -> ContractData {
    let mut c = c.clone();
    let events = c.events.iter_mut();
    let views = events.flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
    let ports = c.inputs.iter_mut().map(|i| &mut i.view);
    let outs = c.outputs.iter_mut().map(|o| &mut o.view);
    for v in views.chain(ports).chain(outs) {
        for x in v.cells.iter_mut().chain(&mut v.write_units) {
            if x.offset.linear.constant == 1_024 {
                x.offset.linear.constant = to;
            }
        }
    }
    c
}

/// A store and an attention that do not mean the same cells have no joined contract, each for want
/// of a rule for what the attention reads.
#[test]
fn a_store_elsewhere_does_not_go_on() {
    let honest = pair(0, 32);
    let one = unit(&honest);
    assert_eq!(says(&honest, &one), Ok(()), "the honest pair");
    let changed = |store: Option<ContractData>, attention: Option<ContractData>| Pair {
        store: store.unwrap_or_else(|| honest.store.clone()),
        attention: attention.unwrap_or_else(|| honest.attention.clone()),
        buffers: honest.buffers,
    };
    let (a, k) = (&honest.store, &honest.attention);
    let faults = [
        // Numbers 576 to 640 of a position, which nobody writes.
        (
            "the key is read out of the padding",
            changed(None, Some(with_key_at(k, 1_152))),
        ),
        (
            "the key is stored over the latent",
            changed(Some(with_key_at(a, 896)), None),
        ),
        (
            "the key ends in the next position",
            changed(Some(with_key_at(a, 1_216)), None),
        ),
        (
            "a position of 576 is stored and one of 640 read",
            changed(Some(pair(2, 32).store), None),
        ),
        (
            "a request of 64 pages is stored and one of 1,024 read",
            changed(None, Some(pair(1, 32).attention)),
        ),
    ];
    for (what, p) in &faults {
        let said = says(p, &one);
        println!("PLANTED {what}: {said:?}");
        assert_eq!(said, Err((1, reads_written())), "{what}");
    }
}

/// The unit of eight ranks, whose attention takes another value than what lies where it reads.
#[test]
fn a_unit_of_other_values_is_no_join() {
    let p = pair_of_the_mesh(32);
    let honest = unit(&p);
    assert_eq!(says(&p, &honest), Ok(()));
    // Rank 0's latent and its key; rank 0's latent and rank 1's; rank 0's key and rank 1's.
    for (what, x, y) in [
        ("latent and key of one rank exchanged", 0, 1),
        ("the latents of two ranks exchanged", 0, 2),
        ("the turned keys of two ranks exchanged", 1, 3),
    ] {
        let mut one = honest.clone();
        let mut all = going_on(&mut one);
        assert_eq!(all.len(), 16);
        let (a, b) = (*all[x], *all[y]);
        assert_ne!(a, b);
        (*all[x], *all[y]) = (b, a);
        let said = says(&p, &one).map_err(|e| e.1);
        println!("PLANTED {what}: {said:?}");
        assert_eq!(said, Err(other_ports()), "{what}");
    }
}
