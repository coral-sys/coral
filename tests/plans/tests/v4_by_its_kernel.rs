//! **What stands between DeepSeek-V4's programs and a yes of the proved check: one kernel, and
//! nothing else.** The experts of a layer are computed by a pinned kernel, a text for each step
//! size. What is written of it is believed of no text yet, since no chip has run one. So the check
//! refuses both steps by that kernel's name. Three things are held here:
//! 1. as if the two texts were on the list of believed kernels, the check takes every node and has
//!    nothing else against a program either (`tests/emitter-as-listed` is the lowering built so);
//! 2. as the list is, it refuses each step by that kernel alone, and takes the head;
//! 3. a text of that kernel is on the list only if the trust page names it and a chip's log of it.
//!
//! The programs are those of the target's own plans, with one layer of each kind, both step sizes
//! and the head. `all_43_layers` asks 1 and 2 of the whole model, by hand. **Nothing here says that
//! the kernel computes what is written of it**, and neither step of V4 passes the check.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_plan_schema::data::{ContractWire, DeploymentWire, OperandWire};
use coral_tcb::digest::sha256;
use coral_test_plans::v4_slice::{cut, SliceForm};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

#[allow(dead_code, reason = "the walk asks more of it")]
#[path = "support/v4_arrays.rs"]
mod v4_arrays;
#[path = "support/v4_programs.rs"]
mod v4_programs;
use v4_programs::{own_programs, OwnPrograms, ProgramUnit};

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");
/// The page that says of which texts the written statement of a pinned kernel is believed.
const PAGE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../trust/assumptions/xla-program-contract.md"
);
/// The operator that the kernel computes, and how the check refuses a kernel that is not listed.
const EXPERTS: &str = "coral/rounded-experts-and-product";
const NOT_LISTED: &str = "a pinned kernel that is not listed";

/// One layer of each kind, as it is stored.
static SMALL: LazyLock<OwnPrograms> =
    LazyLock::new(|| own_programs(&cut(SliceForm::AsStored).expect("the published file")));

/// What the check says against a program.
#[derive(Default, PartialEq, Eq, Debug)]
struct SaidOf {
    /// Against its nodes, each by its number.
    nodes: BTreeMap<usize, BTreeSet<String>>,
    /// The kernels that it calls and that are not listed, by their names.
    kernels: BTreeSet<String>,
    /// Everything else.
    beside: Vec<String>,
}

/// A kernel: the name of its function and the SHA-256 of its text.
type NamedText = (String, String);

/// The questions to one build of the lowering: the lowering itself, or its copy with two kernels
/// more on the list. The two crates have the same types twice, so the code stands here once and is
/// made for each.
macro_rules! asks_of {
    ($lowering:ident, $said:ident, $kernels:ident) => {
        /// Everything that this lowering's check has against the text that it writes for `unit`,
        /// held to `contract`.
        fn $said(d: &DeploymentWire, unit: &ProgramUnit, contract: &ContractWire) -> SaidOf {
            use $lowering::calls::{pinned, Generation};
            use $lowering::checked::unit::text::{check_text, TextRefusal};
            use $lowering::checked::unit::Unchecked;
            use $lowering::layout::{ArrayAt, BufferArrays, MeshShape};
            let arrays = unit.given.iter().map(|a| ArrayAt {
                buffer: a.buffer,
                offset: a.offset,
                array: a.array.clone(),
            });
            let given = BufferArrays {
                arrays: arrays.collect(),
            };
            let (plan, at, mesh) = (unit.plan as u64, unit.unit as u64, MeshShape { chips: 8 });
            let calls = pinned(Generation::V6e);
            let made = $lowering::emit_with_notes(d, plan, at, &given, mesh, &calls);
            let (made, who) = made.unwrap_or_else(|e| panic!("no text: {e:?}"));
            let text = made.module().text();
            let digest: String = sha256(&text).iter().map(|b| format!("{b:02x}")).collect();
            println!("TEXT of {} rows, unit {}: {digest}", unit.rows, unit.unit);
            let calls: Vec<String> = made.module().calls.iter().map(|c| c.name.clone()).collect();
            let (ops, codecs) = (&d.policy.ops, &d.policy.codecs);
            let mut said = SaidOf::default();
            for one in check_text(&text, made, &who, contract, ops, codecs) {
                match one {
                    TextRefusal::Checked(all) => {
                        for u in all {
                            match u {
                                Unchecked::Node(b, why) => {
                                    said.nodes.entry(b).or_default().insert(why.into());
                                }
                                other => said.beside.push(format!("{other:?}")),
                            }
                        }
                    }
                    TextRefusal::Unlisted(k) => {
                        said.kernels.insert(calls[k].clone());
                    }
                    other => said.beside.push(format!("{other:?}")),
                }
            }
            said
        }

        /// The experts' kernels that this lowering's library has, and those of them that are
        /// believed.
        fn $kernels() -> (Vec<NamedText>, Vec<NamedText>) {
            use $lowering::calls::{believed::listed, pinned, CallRole, Generation};
            let calls = pinned(Generation::V6e);
            let (mut all, mut believed) = (vec![], vec![]);
            for c in calls.all() {
                if c.role == CallRole::ExpertsTiled {
                    let digest = c.sha256.iter().map(|b| format!("{b:02x}")).collect();
                    let own: NamedText = (c.name.clone(), digest);
                    if listed(c) {
                        believed.push(own.clone());
                    }
                    all.push(own);
                }
            }
            (all, believed)
        }
    };
}
asks_of!(coral_lowering_stablehlo, said_as_it_is, kernels_as_they_are);
asks_of!(
    coral_emitter_as_listed,
    said_as_if_listed,
    kernels_as_if_listed
);

fn contract<'a>(p: &'a OwnPrograms, unit: &ProgramUnit) -> &'a ContractWire {
    let c = p.deployment.plans[unit.plan].units[unit.unit].contract.0;
    &p.deployment.contracts[c as usize]
}

/// The nodes of operator `id`.
fn nodes(p: &OwnPrograms, c: &ContractWire, id: &str) -> Vec<usize> {
    let ops = &p.deployment.policy.ops;
    let all = c.body.iter().enumerate();
    let own = all.filter(|(_, n)| ops[n.op as usize].id == id);
    own.map(|(b, _)| b).collect()
}

/// `c`, where the first node of operator `id` has operand `a` of the next such node that has
/// another one there; and the number of that node.
fn with_a_neighbours(
    p: &OwnPrograms,
    c: &ContractWire,
    id: &str,
    a: usize,
) -> (ContractWire, usize) {
    let all = nodes(p, c, id);
    let own = &c.body[all[0]].args[a];
    let cells = |o: &OperandWire| match o {
        OperandWire::Input(q) => Some(&c.inputs[*q as usize].view),
        _ => None,
    };
    let other = all[1..].iter().map(|b| &c.body[*b].args[a]);
    let other = other
        .clone()
        .find(|o| *o != own && (cells(o).is_none() || cells(o) != cells(own)));
    let mut wrong = c.clone();
    wrong.body[all[0]].args[a] = other.expect("another operand").clone();
    (wrong, all[0])
}

/// How many nodes each program has: rows of its step, nodes, and how many of them are the experts'.
fn sizes(p: &OwnPrograms) -> Vec<(u64, usize, usize)> {
    let of = |u: &ProgramUnit| {
        let c = contract(p, u);
        (u.rows, c.body.len(), nodes(p, c, EXPERTS).len())
    };
    p.units.iter().map(of).collect()
}

/// What `said` has against the program of `u`, a line for each cause with how often.
fn told(p: &OwnPrograms, u: &ProgramUnit, said: &SaidOf) -> Vec<String> {
    let (c, ops) = (contract(p, u), &p.deployment.policy.ops);
    let mut seen = BTreeMap::<String, usize>::new();
    for (b, all) in &said.nodes {
        for why in all {
            let id = &ops[c.body[*b].op as usize].id;
            *seen.entry(format!("nodes of {id}: {why}")).or_default() += 1;
        }
    }
    let kernels = said
        .kernels
        .iter()
        .map(|k| format!("a call of {k}, which is not listed"));
    for other in kernels.chain(said.beside.iter().cloned()) {
        *seen.entry(other).or_default() += 1;
    }
    let (rows, unit) = (u.rows, u.unit);
    let line = |(why, n)| format!("{rows} rows, unit {unit}: {n} times {why}");
    seen.into_iter().map(line).collect()
}

/// 1: nothing is against any program but the two kernels. All of them are asked before it fails.
fn nothing_else(p: &OwnPrograms) {
    let mut against = vec![];
    for u in &p.units {
        let c = contract(p, u);
        let said = said_as_if_listed(&p.deployment, u, c);
        let taken = c.body.len() - said.nodes.len();
        println!(
            "AS IF LISTED, {} rows, unit {}: {taken} of {} nodes taken",
            u.rows,
            u.unit,
            c.body.len()
        );
        against.extend(told(p, u, &said));
    }
    assert_eq!(against, Vec::<String>::new());
}

/// Whether `said` names one kernel, at each of these nodes and nowhere else, and nothing beside it.
fn is_one_kernel_alone(said: &SaidOf, experts: &[usize]) -> bool {
    let by_name = |why: &BTreeSet<String>| why.iter().eq([NOT_LISTED]);
    said.kernels.len() == 1
        && said.nodes.keys().eq(experts)
        && said.nodes.values().all(by_name)
        && said.beside.is_empty()
}

/// 2: each program with experts is refused by one kernel alone, and each other one is taken.
fn by_one_kernel(p: &OwnPrograms) -> Vec<String> {
    let mut named = vec![];
    for u in &p.units {
        let c = contract(p, u);
        let (experts, said) = (nodes(p, c, EXPERTS), said_as_it_is(&p.deployment, u, c));
        if experts.is_empty() {
            assert_eq!(said, SaidOf::default(), "{} rows, unit {}", u.rows, u.unit);
        } else {
            assert!(
                is_one_kernel_alone(&said, &experts),
                "{:?}",
                told(p, u, &said)
            );
            println!("REFUSED at {} rows by {:?} alone", u.rows, said.kernels);
            named.extend(said.kernels);
        }
    }
    named
}

/// **As if the two texts were listed, every node is taken and nothing else is refused**: 1,927 of
/// 1,927 of the step of 32 rows, 1,917 of 1,917 of that of 1,024, and 10 of 10 of its head.
/// Planted: an expert node that the contract gives another chip's codes is refused, and it alone.
#[test]
fn as_if_listed_every_node_is_taken() {
    let p = &*SMALL;
    assert_eq!(
        sizes(p),
        [(32, 1_927, 24), (1_024, 1_917, 24), (1_024, 10, 0)]
    );
    nothing_else(p);
    for u in p
        .units
        .iter()
        .filter(|u| !nodes(p, contract(p, u), EXPERTS).is_empty())
    {
        // Operand 3: the codes of gate and up.
        let (wrong, at) = with_a_neighbours(p, contract(p, u), EXPERTS, 3);
        let said = said_as_if_listed(&p.deployment, u, &wrong);
        assert!(said.nodes.keys().eq([&at]), "{} rows: {said:?}", u.rows);
    }
}

/// **As the list is, each step is refused by its kernel's name and by nothing else**: two refusals,
/// one a step size. Planted: a second cause, a product with another product's weight, is seen.
#[test]
fn as_it_is_each_step_is_refused_by_one_kernel_alone() {
    let p = &*SMALL;
    let named = by_one_kernel(p);
    let (all, _) = kernels_as_they_are();
    let all: BTreeSet<&String> = all.iter().map(|(name, _)| name).collect();
    assert_eq!(named.len(), 2, "{named:?}");
    assert_eq!(named.iter().collect::<BTreeSet<_>>(), all);
    for u in p
        .units
        .iter()
        .filter(|u| !nodes(p, contract(p, u), EXPERTS).is_empty())
    {
        let c = contract(p, u);
        let (wrong, at) = with_a_neighbours(p, c, "coral/matmul", 1);
        let said = said_as_it_is(&p.deployment, u, &wrong);
        assert!(!is_one_kernel_alone(&said, &nodes(p, c, EXPERTS)));
        assert!(said.nodes.contains_key(&at), "{} rows: {said:?}", u.rows);
    }
}

/// The texts that are believed and of which the page does not name a chip's log: it has to have the
/// text's digest, and behind it, before it has another text's, the name of a log.
fn without_a_log(believed: &[NamedText], page: &str) -> Vec<String> {
    let digest = |w: &str| w.len() == 64 && w.bytes().all(|b| b.is_ascii_hexdigit());
    let has_one = |own: &str| {
        let words = page.split(|c: char| !(c.is_ascii_alphanumeric() || "-_./".contains(c)));
        let behind = words.skip_while(|w| *w != own).skip(1);
        let mut until = behind.take_while(|w| !digest(w));
        until.any(|w| w.trim_end_matches('.').ends_with(".log"))
    };
    let none = believed.iter().filter(|(_, own)| !has_one(own));
    none.map(|(name, _)| name.clone()).collect()
}

/// **A text of the experts' kernel is believed only with a chip's log on the trust page.** Planted:
/// the copy of the lowering believes both, and the page names neither; a page with the digests and
/// one log alone; and one with a log for each, which is taken.
#[test]
fn no_text_of_the_kernel_is_listed_without_a_chips_log() {
    let (all, believed) = kernels_as_they_are();
    assert_eq!(all.len(), 2, "a text for each step size");
    let page = std::fs::read_to_string(PAGE).expect("the page");
    assert_eq!(without_a_log(&believed, &page), Vec::<String>::new());

    let (same, planted) = kernels_as_if_listed();
    assert_eq!((&same, &planted), (&all, &all));
    let names: Vec<String> = all.iter().map(|(name, _)| name.clone()).collect();
    assert_eq!(without_a_log(&planted, &page), names);
    let (a, b) = (&all[0].1, &all[1].1);
    let one = format!("`{a}`, seen on a chip (`experts-1.log`); `{b}`, by reading.");
    assert_eq!(without_a_log(&planted, &one), names[1..]);
    let both = format!("{one} Seen too: `{b}` (`experts-2.log`).");
    assert_eq!(
        without_a_log(&planted, &both),
        names[1..],
        "its first place has no log"
    );
    let both = format!("`{a}` (`experts-1.log`), `{b}` (`experts-2.log`).");
    assert_eq!(without_a_log(&planted, &both), Vec::<String>::new());
}

/// 1 and 2 of all 43 layers, which a start asks for: 29,868 and 29,858 nodes and the head's 10.
#[test]
#[ignore = "all 43 layers: some minutes and 24 GB in a debug build, by hand"]
fn all_43_layers() {
    let p = own_programs(FLASH);
    let nodes: Vec<(u64, usize)> = sizes(&p).iter().map(|s| (s.0, s.1)).collect();
    assert_eq!(nodes, [(32, 29_868), (1_024, 29_858), (1_024, 10)]);
    nothing_else(&p);
    assert_eq!(by_one_kernel(&p).len(), 2);
}
