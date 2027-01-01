//! The run-time half of a kernel contract: the catalog entry ([`crate::kernel`]) that follows from
//! it. [`covers`] says what a row of a contract serves, [`id`] what its entry is called, and
//! [`built`] gives its answer for a need: the contract with the plan's numbers
//! ([`crate::plan_numbers`]), which graph value each port and output is, and the buffers' roles.
//!
//! Most of it is in the contract already. A node of its body names an operation, so the need says
//! which graph node it is; a port is the input that the operation reads there; and its cell says
//! whether its value belongs to a token, to a position of a request or to neither. What a contract
//! says in words of its own beside its [`ContractWire`] is an [`EntryVariant`].
use crate::binary::{BinaryFormat, BinaryUse};
use crate::data::*;
use crate::declared::{DeclaredOpText, OpModeWire};
use crate::ids::{BufferIxWire, ParamIxWire};
use crate::kernel::*;
use crate::normal::{normal, renumbered};
use crate::once::cut_scratch;
use crate::plan_numbers::{cards, codecs, filled, joint, OWN};
#[cfg(doc)]
use crate::plan_numbers::own_param;
use crate::origin::{OriginPlaceWire, DeclarationOriginWire};

/// The types of an [`EntryPlace`], for the file of a device's places: it needs nothing else of
/// their modules.
pub use crate::data::AxisWire;
pub use crate::kernel::{PartPatternWire, BatchBucketWire};

/// The bytes of a buffer at the sizes a launch is captured at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryBytes {
    /// This many bytes.
    Known(u64),
    /// As many pages as the plan's frame has.
    Pool,
    /// A table with a row for each request the deployment holds at once: it stays on the device
    /// from record to record.
    Table {
        /// The bytes of a row.
        row: u64,
        /// The most rows that the contract allows.
        most: u64,
    },
}

/// A buffer of a contract.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EntryBuffer {
    /// Its number in the contract.
    pub buffer: BufferIxWire,
    /// Its name, the word the plan builder knows it by.
    pub role: &'static str,
    /// What it is for.
    pub usage: BinaryUse,
    /// Its bytes.
    pub bytes: EntryBytes,
    /// The rank that holds it, in a contract of several ranks.
    pub rank: Option<u64>,
}

/// The key of a port whose shape does not say it: an entry of a table kept from an earlier step, an
/// auxiliary input of the request by the unit that keeps it, a step by its request and its
/// position, or, in a pinned port, a position that is not the port's own coordinate.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EntryKey {
    /// The port.
    pub port: usize,
    /// Its group; none in a pinned port, whose group is the pinned coordinate.
    pub group: Option<AffineWire>,
    /// Its index.
    pub index: AffineWire,
}

/// Which variant of which contract it is, and the numbers that it was asked with, each kind in the
/// order in which the contract's text has it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct EntryOrigin {
    /// The contract's name.
    pub name: &'static str,
    /// The variant.
    pub variant: usize,
    /// The plan's parameters: its live counts, and what it names beside them.
    pub params: Vec<ParamIxWire>,
    /// The sizes that it is captured at.
    pub args: Vec<usize>,
}

/// What a variant of a contract says beside its [`ContractWire`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EntryVariant {
    /// The operations, in graph order; a body node names one by its place here.
    pub ops: Vec<DeclaredOpText>,
    /// The buffers, by number.
    pub buffers: Vec<EntryBuffer>,
    /// For each output that stores or gathers a value: the place in `ops` of the operation that
    /// says so. The value is a port's, or one of the body's own. An output that is a port's value
    /// and names none is the value that an operation of the contract reads at that port, in a
    /// second place: nobody asks for it, and the contract shows by it what its operation went by.
    pub copied: Vec<Option<usize>>,
    /// The table of 4-byte words that names the items: item `p` is row `W[p]` of the step.
    pub keyed: Option<BufferIxWire>,
    /// The ports with a key of their own.
    pub keys: Vec<EntryKey>,
    /// The formats of the buffers. Only one that another crate brings is looked up here.
    pub formats: Vec<BinaryFormat>,
    /// The facts that its launches ask for the value alone.
    pub for_value: Vec<AssertWire>,
    /// Which declaration the contract is. `None`: a contract that no declaration has.
    pub origin: Option<EntryOrigin>,
}

/// Where a variant is served.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntryPlace {
    /// The classes of rows.
    pub buckets: &'static [BatchBucketWire],
    /// The part of the operations.
    pub part: PartPatternWire,
}

/// What an entry is called after.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryName<'a> {
    /// The builds of the contract's launches, in their order.
    Builds(&'a [&'a str]),
    /// The list of builds that the variant picks one from by its rows.
    List(&'a str),
}

/// `constant + coordinate dim`, or the constant alone.
fn along(constant: i64, dim: Option<u64>) -> AffineWire {
    let terms = dim.map(|d| (1, VarWire::Dim(d))).into_iter().collect();
    AffineWire {
        linear: LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The entry's id: `owner/`, then the list's name, the first build, or in a contract of several
/// ranks all of them. `picked` is the constant of a contract that can run on the gathered rows and
/// on every token: the library's list is named for the first, a build for the second. A rank's own
/// copy of a whole operation is an entry of its own.
pub fn id(
    owner: &str,
    contract: &ContractWire,
    name: EntryName<'_>,
    picked: Option<bool>,
    part: PartPatternWire,
) -> Result<String, &'static str> {
    let name = match name {
        EntryName::List(list) => format!(
            "{list}{}",
            if picked == Some(true) {
                "_emitting"
            } else {
                ""
            }
        ),
        EntryName::Builds(all) => {
            let mut names: Vec<&str> = vec![];
            for b in &all[..if joint(contract) {
                all.len()
            } else {
                all.len().min(1)
            }] {
                if !names.contains(b) {
                    names.push(b);
                }
            }
            if names.is_empty() {
                return Err("a contract without a launch has no name");
            }
            names.join("+") + if picked == Some(false) { ".rows" } else { "" }
        }
    };
    let copy = match part {
        PartPatternWire::Copy { .. } => ".copy",
        PartPatternWire::Alike { .. } => ".alike",
        PartPatternWire::ByRows { .. } => ".by_rows",
        PartPatternWire::Whole
        | PartPatternWire::Split { .. }
        | PartPatternWire::AllRanks { .. } => "",
    };
    Ok(format!("{owner}/{name}{copy}"))
}

/// What the entry of a variant covers at `place` on the devices of `target`. Items that a pick
/// table names are those of the steps that emit. A gather that finds its rows by words reads the
/// value of every step; one whose every copy goes item by item, with no word in its port, reads a
/// value that only the steps that emit have.
pub fn covers(
    contract: &ContractWire,
    variant: &EntryVariant,
    target: &str,
    place: &EntryPlace,
) -> Result<CoversWire, &'static str> {
    let mut ops = vec![];
    for (i, (mode, family, words, len)) in variant.ops.iter().enumerate() {
        let mode = *mode;
        if mode == OpModeWire::Store(0) {
            return Err("a value is stored once in a block of one row or more");
        }
        // An operation of another kernel is as long as what this one copies of it.
        let copies = || {
            contract
                .outputs
                .iter()
                .zip(&variant.copied)
                .filter(|(_, c)| **c == Some(i))
                .map(|(o, _)| o)
        };
        let width = copies()
            .next()
            .and_then(|o| o.view.bounds.get(2))
            .and_then(|b| u64::try_from(b.constant).ok());
        let by_item = copies().next().is_some() && copies().all(|o| wordless(contract, &o.source));
        let picks = variant.keyed.is_some()
            && (mode == OpModeWire::Compute || mode == OpModeWire::Gather && by_item);
        ops.push(OpPatternWire {
            mode,
            steps: if picks {
                StepsWire::Emitting
            } else {
                StepsWire::All
            },
            op: (*family).into(),
            words: words
                .iter()
                .map(|w| w.map_or(WordRuleWire::Any, WordRuleWire::Is))
                .collect(),
            len: WordRuleWire::Is(
                len.or(width)
                    .ok_or("nothing says how long a covered operation's value is")?,
            ),
        });
    }
    Ok(CoversWire {
        target: target.into(),
        ops,
        buckets: place.buckets.to_vec(),
        items: vec![ItemFormWire::Row],
        parts: vec![place.part],
        followed_by: None,
    })
}

/// Whether `source` is a port with cells, none of which a word places or guards.
fn wordless(contract: &ContractWire, source: &OperandWire) -> bool {
    let port = match source {
        OperandWire::Input(p) => usize::try_from(*p)
            .ok()
            .and_then(|p| contract.inputs.get(p)),
        // One that reads the item before it does not go item by item.
        OperandWire::Body(_) | OperandWire::Carry { .. } => None,
    };
    port.is_some_and(|PortWire { view: v, .. }| {
        !v.cells.is_empty()
            && v.guards
                .iter()
                .chain(v.cells.iter().map(|c| &c.offset))
                .all(|a| a.words.is_empty())
    })
}

/// Which variant of a group that differs in the page stride alone serves the need's pool; `strides`
/// is that of each variant.
pub fn row_of_pool(strides: &[u64], need: &NeedWire<'_>) -> Result<usize, &'static str> {
    let page = need
        .state_layout
        .as_ref()
        .ok_or("the need gives no state layout")?
        .unit_stride_bytes;
    strides
        .iter()
        .position(|s| *s == page)
        .ok_or("no variant of the contract has the page stride of the plan's pool")
}

/// The answer of a variant for `need`: `contract` and `builds` as [`filled`] takes them, and what
/// the variant says beside them, all in the parameters of [`own_param`]. A declared contract comes
/// sorted ([`crate::text_read::TextRead::of`]).
pub fn built(
    mut contract: ContractWire,
    builds: &[&str],
    digest_of: fn(&str) -> Option<[u8; 32]>,
    variant: &EntryVariant,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    let mut variant = variant.clone();
    let for_value = asked_for_value(&contract, &variant);
    let of = |own: u64| {
        need.params
            .get(usize::try_from(own.checked_sub(OWN)?).ok()?)
            .map(|(_, p)| p.0)
    };
    let keys = variant
        .keys
        .iter_mut()
        .flat_map(|k| k.group.iter_mut().chain([&mut k.index]));
    let params = variant.origin.iter_mut().flat_map(|o| &mut o.params);
    renumbered(&mut contract, keys, of)
        .and_then(|()| {
            params
                .map(|p| of(p.0).map(|to| p.0 = to))
                .collect::<Option<()>>()
        })
        .ok_or("a contract is asked by `own_param`, and names a parameter that is none of them")?;
    let variant = &variant;
    let (binding, buffers) = bound(&contract, variant, need)?;
    let origin = variant
        .origin
        .as_ref()
        .map(|o| origin(o, (&contract, for_value), variant, need))
        .transpose()?;
    let contract = filled(contract, builds, digest_of, &variant.formats, need)?;
    Ok(BuiltWire {
        contract,
        run_first: None,
        binding,
        buffers,
        origin,
    })
}

/// **The answer for a contract that stores the weights of a product anew**
/// ([`WeightRelayoutKernelWire`]): no step asks for it, so it has no parameter of a plan and names
/// no value of the graph. Which weights they are the load plan says, so the binding is empty.
pub fn laid(
    contract: ContractWire,
    builds: &[&str],
    digest_of: fn(&str) -> Option<[u8; 32]>,
    variant: &EntryVariant,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    if !variant.ops.is_empty() || !contract.body.is_empty() || !need.params.is_empty() {
        return Err(
            "a contract that stores weights computes nothing, and asks for no number of a plan",
        );
    }
    let contract = if variant.origin.is_some() {
        normal(contract)?
    } else {
        contract
    };
    let buffers = variant
        .buffers
        .iter()
        .map(|b| role(b, need))
        .collect::<Result<Vec<_>, _>>()?;
    let origin = variant
        .origin
        .as_ref()
        .map(|o| {
            origin(
                o,
                (&contract, asked_for_value(&contract, variant)),
                variant,
                need,
            )
        })
        .transpose()?;
    let contract = filled(contract, builds, digest_of, &variant.formats, need)?;
    let nothing = || along(0, None);
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: nothing(),
        item_index: nothing(),
        inputs: vec![],
        outputs: vec![],
    };
    Ok(BuiltWire {
        contract,
        run_first: None,
        binding,
        buffers,
        origin,
    })
}

/// The facts `asks`, each by its event and its place there, once the first `n` events are gone. A
/// cut puts what it adds to an event behind what the event asks, so each place stays.
///
/// # Errors
/// One of the first `n` events asks such a fact: they say no value.
pub(crate) fn behind(asks: &[(u64, u64)], n: u64) -> Result<Vec<(u64, u64)>, &'static str> {
    asks.iter()
        .map(|(event, place)| Some((event.checked_sub(n)?, *place)))
        .collect::<Option<_>>()
        .ok_or("a launch that runs once a step asks a fact for the value alone")
}

/// `built` with its first `n` launches in `run_first` and out of `contract` ([`cut_scratch`]).
///
/// # Errors
/// As [`cut_scratch`], and a fact that one of the first launches asks for the value alone.
pub fn apart(built: BuiltWire, n: usize) -> Result<BuiltWire, &'static str> {
    let BuiltWire {
        contract,
        run_first: before,
        binding,
        mut buffers,
        origin,
    } = built;
    if before.is_some() {
        return Err("the launches that run once a step are out of the contract already");
    }
    let origin = origin
        .map(|o| {
            Ok::<_, &'static str>(DeclarationOriginWire {
                for_value: behind(&o.for_value, n as u64)?,
                ..o
            })
        })
        .transpose()?;
    let (first, contract, made) = cut_scratch(contract, n, |b| {
        buffers.iter().any(|r| r.buffer == b && r.scratch)
    })?;
    buffers
        .iter_mut()
        .filter(|r| made.contains(&r.buffer))
        .for_each(|r| r.scratch = false);
    Ok(BuiltWire {
        contract,
        run_first: Some(first),
        binding,
        buffers,
        origin,
    })
}

/// What `contract` asks for the value alone, as the variant says it: each such fact by its event
/// and its place there. Both are in the numbers of the text.
fn asked_for_value(contract: &ContractWire, variant: &EntryVariant) -> Vec<(u64, u64)> {
    let of = |(event, e): (u64, &EventWire)| {
        let asks = (0..).zip(&e.int_pre);
        asks.filter(|(_, a)| variant.for_value.contains(a))
            .map(|(place, _)| (event, place))
            .collect::<Vec<_>>()
    };
    (0..).zip(&contract.events).flat_map(of).collect()
}

/// The origin of `contract`, which is `of` in its own numbers: those that [`filled`] puts in their
/// place, and each buffer of the declaration where the contract has it. The table of rank 0 that a
/// later rank names its items by ([`bound`]) is none of them: no launch is handed it.
fn origin(
    of: &EntryOrigin,
    (contract, for_value): (&ContractWire, Vec<(u64, u64)>),
    variant: &EntryVariant,
    need: &NeedWire<'_>,
) -> Result<DeclarationOriginWire, &'static str> {
    let size = |n: &usize| i64::try_from(*n).map_err(|_| "a size of the contract does not fit");
    Ok(DeclarationOriginWire {
        name: of.name.into(),
        variant: of.variant as u64,
        sizes: of.args.iter().map(size).collect::<Result<_, _>>()?,
        places: variant.buffers.iter().map(own_place).collect(),
        params: of.params.clone(),
        ops: (0..variant.ops.len() as u64)
            .map(|place| op(need, place).map(|o| o.op))
            .collect::<Result<_, _>>()?,
        codecs: codecs(contract, &variant.formats, need)?,
        rank_devices: cards(contract, need),
        states_values: true,
        for_value,
    })
}

/// The first byte of a buffer of the contract.
fn own_place(b: &EntryBuffer) -> OriginPlaceWire {
    OriginPlaceWire {
        buffer: b.buffer,
        offset: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
    }
}

/// The need's operation at `place`.
fn op<'a>(need: &'a NeedWire<'_>, place: u64) -> Result<&'a NeedOpWire, &'static str> {
    let op = usize::try_from(place).ok().and_then(|i| need.ops.get(i));
    op.ok_or("the need has fewer ops than the entry covers")
}

/// The node of operation `place`, as this rank computes it: its own copy where each rank computes
/// the whole.
fn own(need: &NeedWire<'_>, place: u64) -> Result<NodeIdWire, &'static str> {
    let NodeIdWire { base, sub } = op(need, place)?.node;
    let copy = matches!(need.part, PartNeedWire::Copy { .. }) && sub == 0;
    Ok(NodeIdWire {
        base,
        sub: if copy { 1 } else { sub },
    })
}

/// The graph node of each node of the body. An operation computed twice gives two copies, 1 and 2,
/// in their order.
fn body_nodes(
    contract: &ContractWire,
    need: &NeedWire<'_>,
) -> Result<Vec<NodeIdWire>, &'static str> {
    let of = |op: u64| contract.body.iter().filter(move |n| n.op == op).count() as u64;
    let mut out = vec![];
    for (i, n) in contract.body.iter().enumerate() {
        let before = contract.body[..i].iter().filter(|b| b.op == n.op).count() as u64;
        let own = own(need, n.op)?;
        out.push(NodeIdWire {
            base: own.base,
            sub: if of(n.op) > 1 { before + 1 } else { own.sub },
        });
    }
    Ok(out)
}

/// The graph node of each port: what the operations read there, or the value that an output copies
/// from it.
fn port_nodes(
    contract: &ContractWire,
    variant: &EntryVariant,
    need: &NeedWire<'_>,
) -> Result<Vec<NodeIdWire>, &'static str> {
    let mut out: Vec<Option<NodeIdWire>> = vec![None; contract.inputs.len()];
    let mut reads = |port: u64, node: NodeIdWire| {
        let at = usize::try_from(port)
            .ok()
            .and_then(|p| out.get_mut(p))
            .ok_or("an operand is a port that is not there")?;
        match at.replace(node.clone()) {
            Some(other) if other != node => {
                Err("two operations of the contract read another value at one port")
            }
            _ => Ok(()),
        }
    };
    let follows = |b: u64, node: &NodeIdWire| {
        let from = usize::try_from(b).ok().and_then(|b| contract.body.get(b));
        if op(
            need,
            from.ok_or("an operand is a node that is not there")?.op,
        )?
        .node
        .base
            != node.base
        {
            return Err(
                "an operation of the need does not read the one it follows in the contract",
            );
        }
        Ok(())
    };
    for n in &contract.body {
        let of = op(need, n.op)?;
        for (j, arg) in n.args.iter().enumerate() {
            let node = of
                .inputs
                .get(j)
                .ok_or("a covered op has fewer inputs than its pattern")?;
            match arg {
                OperandWire::Input(p) => reads(*p, node.clone())?,
                OperandWire::Body(b) => follows(*b, node)?,
                // The port and the body node hold values of one node of the graph.
                OperandWire::Carry {
                    init,
                    body,
                    cont: _,
                } => {
                    follows(*body, node)?;
                    reads(*init, node.clone())?;
                }
            }
        }
    }
    for (o, copied) in contract.outputs.iter().zip(&variant.copied) {
        if let (OperandWire::Input(p), Some(place)) = (&o.source, copied) {
            reads(*p, own(need, *place as u64)?)?;
        }
    }
    // A mirror is another card's copy of the value at the port that it names.
    for (p, port) in contract.inputs.iter().enumerate() {
        if let Some(q) = port.mirror {
            let of = usize::try_from(q)
                .ok()
                .and_then(|q| out.get(q))
                .ok_or("a mirror names a port that is not there")?;
            out[p] = of.clone();
        }
    }
    out.into_iter()
        .map(|n| n.ok_or("no operation of the contract reads one of its ports"))
        .collect()
}

/// The token at which the piece of a request starts, for the pinned port `port` from which an
/// operand starts there and goes on from the item before it elsewhere (`OperandWire::Carry`): the
/// word `w` of its term `t - w - 1`, where `t` is the item. `None` when no operand starts from
/// `port` so.
fn piece_start(contract: &ContractWire, port: usize) -> Result<Option<AffineWire>, &'static str> {
    let mut start = None;
    for arg in contract.body.iter().flat_map(|n| &n.args) {
        let OperandWire::Carry {
            init,
            body: _,
            cont: AffineWire { linear, words },
        } = arg
        else {
            continue;
        };
        if usize::try_from(*init) != Ok(port) {
            continue;
        }
        let [(-1, word)] = &words[..] else {
            return Err(NO_START);
        };
        if *linear != along(-1, Some(0)).linear {
            return Err(NO_START);
        }
        let at = AffineWire {
            words: vec![(1, word.clone())],
            ..along(0, None)
        };
        if start.replace(at.clone()).is_some_and(|other| other != at) {
            return Err("two operands start from one pinned port at different rows");
        }
    }
    Ok(start)
}

/// Why a pinned port that an operand starts from gets no key.
const NO_START: &str =
    "an operand that starts from a pinned port does not count its rows from a word";

/// Whether a cell of `view` is another one for another token: it moves with the first coordinate or
/// lies where a word says.
fn by_row(view: &ViewWire) -> bool {
    let moves = |l: &LinearWire| {
        l.terms.iter().any(|t| t.1 == VarWire::Dim(0)) || l.stride_terms.iter().any(|t| t.0 == 0)
    };
    view.cells
        .iter()
        .any(|c| moves(&c.offset.linear) || !c.offset.words.is_empty())
}

/// The row that is the first member of `view`, a port of a contract that computes nothing and has
/// one item, whose members are rows one behind the other: so many rows of its cell's bytes lie
/// before it.
fn first_member(contract: &ContractWire, view: &ViewWire) -> Option<i64> {
    let one = contract.body.is_empty()
        && contract.items.words.is_empty()
        && contract.items.linear == along(1, None).linear;
    let offset = &view.cells.first().filter(|_| one)?.offset;
    let of = |d| {
        offset
            .linear
            .terms
            .iter()
            .filter(|(_, v)| *v == VarWire::Dim(d))
            .map(|(k, _)| *k)
            .sum::<i64>()
    };
    let row = of(1);
    (offset.words.is_empty() && of(0) == 0 && row > 0 && offset.linear.constant % row == 0)
        .then(|| offset.linear.constant / row)
}

/// What each port and output of the contract is in the graph, and the roles of its buffers. A port
/// of a node that the contract makes itself is that node's value of the step before.
fn bound(
    contract: &ContractWire,
    variant: &EntryVariant,
    need: &NeedWire<'_>,
) -> Result<(BindingWire, Vec<BufferRoleWire>), &'static str> {
    if variant.copied.len() != contract.outputs.len() {
        return Err("a contract says of another number of outputs what they copy");
    }
    if variant.keys.iter().any(|k| k.port >= contract.inputs.len()) {
        return Err("a key is for a port that is not there");
    }
    if variant
        .keys
        .iter()
        .any(|k| k.group.is_none() && contract.inputs[k.port].pin.is_none())
    {
        return Err("a key without a group is for a pinned port");
    }
    let mut buffers = variant
        .buffers
        .iter()
        .map(|b| role(b, need))
        .collect::<Result<Vec<_>, _>>()?;
    // The items are named by one table on every rank: that of rank 0. A later rank has it beside
    // its own, for the names alone.
    let mut names = variant.keyed;
    if let Some(own) = variant.keyed {
        let table = buffers
            .iter()
            .find(|b| b.buffer == own)
            .ok_or("the table that names the items is no buffer here")?;
        if table.rank.unwrap_or(need.rank) != 0 {
            let first = BufferRoleWire {
                buffer: BufferIxWire(buffers.len() as u64),
                rank: Some(0),
                ..table.clone()
            };
            names = Some(first.buffer);
            buffers.push(first);
        }
    }
    let item = names.map_or(along(0, Some(0)), |buffer| {
        let index = along(0, Some(0)).linear;
        AffineWire {
            words: vec![(
                1,
                WordWire {
                    buffer,
                    index,
                    kind: WordKindWire::I32,
                },
            )],
            ..along(0, None)
        }
    });
    let key = |node, group, index| TargetWire {
        node,
        group,
        index,
        element: along(0, Some(2)),
        pin: None,
    };
    let body_nodes = body_nodes(contract, need)?;
    let mut inputs = vec![];
    let ports = port_nodes(contract, variant, need)?;
    for (i, (port, node)) in contract
        .inputs
        .iter()
        .zip(ports.iter().cloned())
        .enumerate()
    {
        let own = if port.pin.is_some() {
            // Where the rows of a request are one piece, the port has the state that the step
            // before the piece's first token left, for each of them.
            let (group, index) = match piece_start(contract, i)? {
                Some(start) => (along(-3, None), start),
                None => (along(0, Some(3)), along(0, Some(1))),
            };
            TargetWire {
                pin: port.pin.clone(),
                ..key(node, group, index)
            }
        } else if body_nodes.contains(&node) {
            // What a contract makes and reads again is a value of its body, never a port. So the
            // port has what the step before left: a state. A part of the node is another value: a
            // joint kernel makes a node of its parts.
            key(node, along(-3, None), item.clone())
        } else if by_row(&port.view) {
            key(node, along(-2, None), item.clone())
        } else if let Some(first) = first_member(contract, &port.view) {
            let row = AffineWire {
                linear: LinearWire {
                    constant: first,
                    ..along(0, Some(1)).linear
                },
                words: vec![],
            };
            key(node, along(-2, None), row)
        } else {
            key(node, along(-1, None), along(0, None))
        };
        inputs.push(match variant.keys.iter().find(|k| k.port == i) {
            None => own,
            Some(EntryKey {
                group: None, index, ..
            }) => TargetWire {
                index: index.clone(),
                ..own
            },
            Some(EntryKey {
                group: Some(group),
                index,
                ..
            }) => key(own.node, group.clone(), index.clone()),
        });
    }
    let mut outputs = vec![];
    for (o, copied) in contract.outputs.iter().zip(&variant.copied) {
        let node = match (&o.source, copied) {
            (OperandWire::Body(n), None) => usize::try_from(*n)
                .ok()
                .and_then(|n| body_nodes.get(n))
                .cloned(),
            (OperandWire::Input(_), Some(place)) => Some(own(need, *place as u64)?),
            (OperandWire::Input(p), None) => {
                usize::try_from(*p).ok().and_then(|p| ports.get(p)).cloned()
            }
            // The copy of a value that the contract makes: a step of the plan of its own, of that
            // very value.
            (OperandWire::Body(n), Some(place)) => {
                let made = usize::try_from(*n)
                    .ok()
                    .and_then(|n| body_nodes.get(n))
                    .cloned();
                let of = own(need, *place as u64)?;
                made.filter(|made| *made == of)
            }
            _ => None,
        };
        let node = node.ok_or("an output copies a port or a node, and says which")?;
        // A copy of a port whose members are rows has the port's.
        let members = match &o.source {
            OperandWire::Input(p) if !by_row(&o.view) => {
                usize::try_from(*p).ok().and_then(|p| inputs.get(p))
            }
            _ => None,
        };
        let index = members.map_or_else(|| item.clone(), |of| of.index.clone());
        outputs.push(TargetWire {
            pin: o.pin.clone(),
            ..key(node, along(-2, None), index)
        });
    }
    Ok((
        BindingWire {
            body_nodes,
            item_group: along(-2, None),
            item_index: item,
            inputs,
            outputs,
        },
        buffers,
    ))
}

/// The role of buffer `b` for `need`.
fn role(b: &EntryBuffer, need: &NeedWire<'_>) -> Result<BufferRoleWire, &'static str> {
    let bytes = match b.bytes {
        EntryBytes::Known(n) => Some(n),
        EntryBytes::Pool => None,
        EntryBytes::Table { row, most } => {
            let slots = need
                .state_layout
                .as_ref()
                .ok_or("the need gives no state layout")?
                .max_requests;
            if need.bucket.requests > slots {
                return Err("the class has more requests than the block table has rows");
            }
            if slots > most {
                return Err("the block table has more rows than the largest one tested");
            }
            Some(
                slots
                    .checked_mul(row)
                    .ok_or("the block table's bytes do not fit")?,
            )
        }
    };
    Ok(BufferRoleWire {
        buffer: b.buffer,
        role: b.role.into(),
        bytes,
        scratch: b.usage == BinaryUse::Scratch,
        rank: b.rank,
        persistent: matches!(b.bytes, EntryBytes::Table { .. }),
    })
}
