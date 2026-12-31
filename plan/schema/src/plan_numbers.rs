//! **The plan's numbers put into a contract** ([`filled`]). A proposal: a start holds the contract
//! that comes out, whole, against the one that its card declares, and refuses another. No
//! declaration is made here, and rule `declaration-asks-no-proposer` keeps it so.
//!
//! The code written for a contract gives a [`ContractWire`] with numbers of its own: a body node
//! names its operation by the place among those the contract covers, a view its codec by the number
//! of its format ([`crate::binary::codec_place`]), a launch no digest, device 0 and its place among
//! the contract's ranks. [`filled`] puts the numbers of a [`NeedWire`] in their place. It changes
//! no order, joins nothing and drops nothing. The live counts and the parameters are arguments of
//! that code; [`live`] and [`param`] find them.
//!
//! A name the plan does not have is refused by that name: there is no default.
use crate::binary::{codec_place, scaled_at, BinaryFormat, FORMATS};
use crate::contract_form::{digested, put_on};
use crate::data::*;
use crate::declared::{check_formats_distinct, said};
use crate::ids::ParamIxWire;
use crate::kernel::NeedWire;
use std::collections::BTreeSet;

/// The plan's parameters by role, each with its refusal.
const PARAMS: [(&str, &str); 11] = [
    ("pages", "the plan has no 'pages' parameter"),
    ("pages_2", "the need names no second store of pages"),
    ("c0", "the need names no rank whose own rows this counts"),
    ("c1", "the need names no rank whose own rows this counts"),
    ("c2", "the need names no rank whose own rows this counts"),
    ("c3", "the need names no rank whose own rows this counts"),
    ("rows", "the plan has no 'rows' parameter"),
    ("requests", "the plan has no 'requests' parameter"),
    ("picks", "the plan has no 'picks' parameter"),
    ("slots", "the plan has no 'slots' parameter"),
    ("prev", "the plan has no 'prev' parameter"),
];

/// The first of the numbers that a contract has of its own for the parameters of a need. No plan
/// has so many, so a variant that was asked with the plan's numbers is refused by
/// [`crate::contract_entry::built`], and not taken for another.
pub(crate) const OWN: u64 = 1 << 40;

/// Why the plan has no parameter `role`.
fn missing(role: &str) -> &'static str {
    let known = PARAMS.iter().find(|(r, _)| *r == role);
    known.map_or(
        "a contract names a parameter that is no role of a plan",
        |(_, why)| *why,
    )
}

/// The plan's number of the parameter `role`.
pub fn param(need: &NeedWire<'_>, role: &str) -> Result<ParamIxWire, &'static str> {
    let known = PARAMS.iter().any(|(r, _)| *r == role);
    need.param(role)
        .filter(|_| known)
        .ok_or_else(|| missing(role))
}

/// The contract's own number of the parameter `role`: `1 << 40` and its place among the need's. **A
/// variant is asked with these, and [`crate::contract_entry::built`] puts the plan's in their
/// place**: a plan may count two roles by one parameter, as a pass in which every token gives a
/// word does, and a contract that was told one number for both would be sorted otherwise than its
/// declaration, which has two.
///
/// # Errors
///
/// As [`param`].
pub fn own_param(need: &NeedWire<'_>, role: &str) -> Result<ParamIxWire, &'static str> {
    param(need, role)?;
    (OWN..)
        .zip(&need.params)
        .find(|(_, (r, _))| r == role)
        .map(|(own, _)| ParamIxWire(own))
        .ok_or_else(|| missing(role))
}

/// The plan's number of the live count that a contract captures at `size`, and that size: `ROWS` is
/// the class's steps, `REQS` its requests, and `PICKS` the most rows that give an output, as the
/// plan says it: a kernel captured for fewer has no room for a record's words.
pub fn live(need: &NeedWire<'_>, size: &str) -> Result<(ParamIxWire, usize), &'static str> {
    let (role, most) = count(need, size)?;
    Ok((param(need, role)?, most))
}

/// [`live`] with the contract's own number ([`own_param`]).
///
/// # Errors
///
/// As [`live`].
pub fn own_live(need: &NeedWire<'_>, size: &str) -> Result<(ParamIxWire, usize), &'static str> {
    let (role, most) = count(need, size)?;
    Ok((own_param(need, role)?, most))
}

/// The role of the live count that a contract captures at `size`, and that size.
fn count(need: &NeedWire<'_>, size: &str) -> Result<(&'static str, usize), &'static str> {
    let (role, most) = match size {
        "ROWS" => ("rows", need.bucket.tokens),
        "REQS" => ("requests", need.bucket.requests),
        "PICKS" => ("picks", need.max_picked_tokens),
        _ => return Err("a class of rows gives the sizes ROWS, REQS and PICKS, and no other"),
    };
    let most = usize::try_from(most).map_err(|_| "a size of the class does not fit")?;
    Ok((role, most))
}

/// The plan's number of the codec numbered `place`: that of codes with their scales, or that of a
/// format, one of the list or one of the contract's own, `formats`.
fn codec(need: &NeedWire<'_>, formats: &[BinaryFormat], place: u64) -> Result<u64, &'static str> {
    let ask = |id: &str, words: &[u64]| {
        need.codec(id, words)
            .ok_or_else(|| said(format!("the plan has no {id} codec")))
    };
    if let Some(scaled) = scaled_at(place) {
        return ask(scaled.codec, scaled.words);
    }
    let listed = usize::try_from(place).ok().and_then(|p| FORMATS.get(p));
    let format = listed.or_else(|| formats.iter().find(|f| codec_place(**f) == place));
    let format = format.ok_or(
        "a view names a format that is neither in the list of formats nor the contract's own",
    )?;
    let id = format
        .codec()
        .ok_or_else(|| said(format!("no codec is registered for {}", format.name())))?;
    ask(id, format.words())
}

/// The number of each format that a view of `contract` names, and the plan's, in the order of the
/// first.
pub(crate) fn codecs(
    contract: &ContractWire,
    formats: &[BinaryFormat],
    need: &NeedWire<'_>,
) -> Result<Vec<(u64, u64)>, &'static str> {
    let events = contract
        .events
        .iter()
        .flat_map(|e| e.reads.iter().chain(&e.writes));
    let ports = contract
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(contract.outputs.iter().map(|o| &o.view));
    let named: BTreeSet<u64> = events.chain(ports).map(|v| v.codec).collect();
    named
        .into_iter()
        .map(|place| Ok((place, codec(need, formats, place)?)))
        .collect()
}

/// For each rank of `contract` the plan's rank and its device: all of the plan's for one of several
/// ranks, else the need's own.
pub(crate) fn cards(contract: &ContractWire, need: &NeedWire<'_>) -> Vec<(u64, u64)> {
    if joint(contract) {
        (0..).zip(need.ranks.iter().copied()).collect()
    } else {
        vec![(need.rank, need.device)]
    }
}

/// Whether `contract` launches on several ranks: it numbers them from 0, and one of one rank has
/// rank 0 alone.
pub(crate) fn joint(contract: &ContractWire) -> bool {
    contract
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .any(|l| l.rank != 0)
}

/// `contract` with the numbers of `need` in place of its own. `builds` names the build of each
/// launch, in the order of the events and of the launches in each; `digest_of` is the launch digest
/// of a build by its name; `formats` has the formats of its buffers, for those that another crate
/// brings.
///
/// A contract of one rank launches on the need's rank. One of several ranks launches on every rank
/// of the plan: launch `rank` on the device of that rank. There a call and the word after it,
/// `.then(..)`, are one launch a rank that names two builds, and it is refused.
pub fn filled(
    contract: ContractWire,
    builds: &[&str],
    digest_of: fn(&str) -> Option<[u8; 32]>,
    formats: &[BinaryFormat],
    need: &NeedWire<'_>,
) -> Result<ContractWire, &'static str> {
    check_formats_distinct(formats)?;
    let launches = || contract.events.iter().flat_map(|e| &e.launches);
    let joint = joint(&contract);
    if joint && builds.len() > launches().count() {
        return Err(
            "a launch of a library call and the word after it, `.then(..)`, has no launch digest of its own yet",
        );
    }
    if builds.len() != launches().count() {
        return Err("a contract names another number of builds than it has launches");
    }
    if joint && launches().map(|l| l.rank).max() != (need.ranks.len() as u64).checked_sub(1) {
        return Err("a joint contract needs a plan of as many ranks as it has");
    }
    let cards = cards(&contract, need);
    let mut contract = digested(contract, builds, digest_of)
        .ok_or("a build of the contract has no launch digest")?;
    for event in &mut contract.events {
        for launch in &mut event.launches {
            let card = |r| usize::try_from(r).ok().and_then(|r| cards.get(r)).copied();
            put_on(launch, card)
                .ok_or("a joint contract needs a plan of as many ranks as it has")?;
        }
        for view in event.reads.iter_mut().chain(&mut event.writes) {
            view.codec = codec(need, formats, view.codec)?;
        }
        if event
            .int_pre
            .iter()
            .chain(&event.int_post)
            .any(|f| matches!(f, AssertWire::Stores { .. }))
        {
            return Err(
                "a fact of a contract is about index words, not about a value of the graph",
            );
        }
    }
    let ports = contract.inputs.iter_mut().map(|p| &mut p.view);
    for view in ports.chain(contract.outputs.iter_mut().map(|o| &mut o.view)) {
        view.codec = codec(need, formats, view.codec)?;
    }
    for node in &mut contract.body {
        let op = usize::try_from(node.op).ok().and_then(|i| need.ops.get(i));
        node.op = op.ok_or("the need has fewer ops than the entry covers")?.op;
    }
    Ok(contract)
}
