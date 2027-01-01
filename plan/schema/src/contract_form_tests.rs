//! What `contract_form.rs` and `plan_numbers.rs` refuse, each by the name that is missing, and that
//! it changes numbers alone. The kernels that are served are held against the catalog in
//! `tests/plans`, where both are in reach.
use crate::declared::OpModeWire;
use crate::binary::{codec_place, formats, scaled_with, BinaryFormat, BinaryTensorElem, FORMATS};
use crate::contract_form::{as_one_launch, at_the_first_place, digested, with_digest};
use crate::plan_numbers::{filled, live, param};
use crate::data::*;
use crate::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use crate::kernel::*;

const IDS: [&str; 7] = [
    "coral/i64",
    "coral/u32",
    "coral/i32",
    "coral/f32",
    "coral/bf16",
    "coral/fp8-e4m3",
    "coral/u8",
];
const ROLES: [&str; 6] = ["prev", "slots", "picks", "requests", "rows", "pages"];

fn sum(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn number(constant: i64) -> AffineWire {
    AffineWire {
        linear: sum(constant),
        words: vec![],
    }
}

/// A view of buffer `buffer` whose cells have the format of place `codec`.
fn view(buffer: u64, codec: u64) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(buffer),
        offset: number(0),
        width: 2,
    };
    ViewWire {
        rank: 1,
        bounds: vec![sum(1)],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec,
        lane: sum(0),
    }
}

fn launch(rank: u64) -> LaunchWire {
    LaunchWire {
        kernel: 0,
        rank,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

/// One event a list of ranks, a launch each; the reads and the port in the formats `codecs`; a node
/// an operation of `ops`.
fn contract(events: &[&[u64]], codecs: &[u64], ops: &[u64]) -> ContractWire {
    let event = |ranks: &&[u64]| EventWire {
        launches: ranks.iter().map(|&r| launch(r)).collect(),
        preds: vec![],
        reads: codecs.iter().map(|&c| view(0, c)).collect(),
        writes: codecs.iter().rev().map(|&c| view(1, c)).collect(),
        int_pre: vec![],
        int_post: vec![],
    };
    let port = |&c: &u64| PortWire {
        view: view(0, c),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |&c: &u64| OutputWire {
        view: view(1, c),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    ContractWire {
        events: events.iter().map(event).collect(),
        items: number(1),
        inputs: codecs.iter().map(port).collect(),
        body: ops
            .iter()
            .map(|&op| BodyNodeWire {
                op,
                args: vec![],
                len: number(1),
            })
            .collect(),
        outputs: codecs.iter().map(output).collect(),
    }
}

fn policy(ids: &[&str]) -> PolicyWire {
    let row = |id: &&str| RegisteredSpecWire {
        id: (*id).into(),
        attributes: vec![],
    };
    PolicyWire {
        ops: vec![],
        codecs: ids.iter().map(row).collect(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    }
}

/// A need of rank 1 of two, with two operations, 40 and 41, at 32 requests and 256 steps.
fn need<'a>(policy: &'a PolicyWire, roles: &[&str]) -> NeedWire<'a> {
    let node = NodeIdWire {
        base: NodeIxWire(0),
        sub: 0,
    };
    let op = |op| NeedOpWire {
        node: node.clone(),
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs: vec![],
        op,
        len: 1,
    };
    NeedWire {
        policy,
        leaves: &[],
        target: "t".into(),
        ops: vec![op(40), op(41)],
        bucket: BatchBucketWire {
            requests: 32,
            tokens: 256,
        },
        max_picked_tokens: 32,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: (10..)
            .zip(roles)
            .map(|(i, r)| ((*r).into(), ParamIxWire(i)))
            .collect(),
        rank: 1,
        device: 6,
        ranks: vec![5, 6],
    }
}

/// The digest of the builds `a` and `b`.
fn digest_of(build: &str) -> Option<[u8; 32]> {
    match build {
        "a" => Some([1; 32]),
        "b" => Some([2; 32]),
        _ => None,
    }
}

#[test]
fn a_name_the_plan_does_not_have_is_refused_by_that_name() {
    let formats = [
        ("bf16", 0),
        ("f32", 1),
        ("fp8-e4m3", 2),
        ("i32", 5),
        ("u32", 6),
        ("i64", 7),
        ("u8", 8),
    ];
    for (name, place) in formats {
        let id = format!("coral/{name}");
        let without: Vec<&str> = IDS.into_iter().filter(|i| *i != id).collect();
        let (some, all) = (policy(&without), policy(&IDS));
        // In an event, in a port and in an output: each place where a view stands.
        let whole = contract(&[&[0]], &[place], &[]);
        let bare = ContractWire {
            events: vec![],
            ..whole.clone()
        };
        let output = ContractWire {
            inputs: vec![],
            ..bare.clone()
        };
        for (c, builds) in [(whole, &["a"][..]), (bare, &[]), (output, &[])] {
            let said = filled(c.clone(), builds, digest_of, &[], &need(&some, &ROLES)).err();
            assert_eq!(said, Some(format!("the plan has no {id} codec").as_str()));
            assert!(filled(c, builds, digest_of, &[], &need(&all, &ROLES)).is_ok());
        }
    }
    let p = policy(&IDS);
    for role in ROLES {
        let without: Vec<&str> = ROLES.into_iter().filter(|r| *r != role).collect();
        let missing = format!("the plan has no '{role}' parameter");
        assert_eq!(
            param(&need(&p, &without), role).err(),
            Some(missing.as_str())
        );
        let size = [("rows", "ROWS"), ("requests", "REQS"), ("picks", "PICKS")]
            .into_iter()
            .find(|(r, _)| *r == role);
        if let Some((_, size)) = size {
            assert_eq!(
                live(&need(&p, &without), size).err(),
                Some(missing.as_str())
            );
        }
    }
}

/// A plan without codecs is refused by the format's own name at each place of the list, and the
/// place after the last is no format.
#[test]
fn every_format_has_its_codec_or_says_that_it_has_none() {
    let none = policy(&[]);
    for (place, f) in (0..).zip(FORMATS) {
        let id = format!("coral/{}", f.name().replace('_', "-"));
        let said =
            if IDS.contains(&id.as_str()) || ["coral/ue8m0", "coral/u8"].contains(&id.as_str()) {
                format!("the plan has no {id} codec")
            } else {
                format!("no codec is registered for {}", f.name())
            };
        let got = filled(
            contract(&[&[0]], &[place], &[]),
            &["a"],
            digest_of,
            &[],
            &need(&none, &ROLES),
        )
        .err();
        assert_eq!(got, Some(said.as_str()));
    }
    let past = filled(
        contract(&[&[0]], &[FORMATS.len() as u64], &[]),
        &["a"],
        digest_of,
        &[],
        &need(&none, &ROLES),
    );
    assert_eq!(
        past.err(),
        Some("a view names a format that is neither in the list of formats nor the contract's own")
    );
}

/// Codes with their scales have the plan's codec of that id and of those words: one of the codes
/// alone, or of another kind of scale, is not taken for it.
#[test]
fn codes_with_a_scale_are_asked_as_one_format() {
    let (_, place) = scaled_with(formats::fp8_e4m3).expect("a pair");
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let ask = |codecs: Vec<RegisteredSpecWire>| {
        let plan = PolicyWire {
            ops: vec![],
            codecs,
            decode: vec![],
            laws: vec![],
            parts: vec![],
        };
        let got = filled(
            contract(&[&[0]], &[place, 2], &[]),
            &["a"],
            digest_of,
            &[],
            &need(&plan, &ROLES),
        )?;
        Ok(got.inputs.iter().map(|p| p.view.codec).collect::<Vec<_>>())
    };
    let (codes, power, pair) = (
        row("coral/fp8-e4m3", &[]),
        row("coral/fp8-e4m3-blk", &[1]),
        row("coral/fp8-e4m3-blk", &[0]),
    );
    assert_eq!(
        ask(vec![codes.clone(), power.clone(), pair]),
        Ok(vec![2, 0])
    );
    assert_eq!(
        ask(vec![codes, power]),
        Err("the plan has no coral/fp8-e4m3-blk codec")
    );
}

/// A format of another crate.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q16: BinaryFormat = BinaryFormat::new(
    "q16",
    16,
    Some(BinaryTensorElem::Bf16),
    Some("acme/q16"),
    None,
);
/// One that no plan can ask for.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const unread: BinaryFormat = BinaryFormat::new("unread", 16, None, None, None);

mod others {
    use crate::binary::{BinaryFormat, BinaryTensorElem};
    /// The name of another crate's format, for another thing.
    #[allow(
        non_upper_case_globals,
        reason = "a contract names a format in small letters"
    )]
    pub const q16: BinaryFormat = BinaryFormat::new(
        "q16",
        32,
        Some(BinaryTensorElem::F32),
        Some("acme/q32"),
        None,
    );
}

/// A format of another crate: its codec is the plan's, by its id, and each fault is refused by its
/// name.
#[test]
fn a_format_of_another_crate_is_asked_by_its_name() -> Result<(), &'static str> {
    let (with, without) = (policy(&["coral/bf16", "acme/q16"]), policy(&IDS));
    let ask = |used: BinaryFormat, given: &[BinaryFormat], p: &PolicyWire| {
        let place = codec_place(used);
        let got = filled(
            contract(&[&[0]], &[0, place], &[]),
            &["a"],
            digest_of,
            given,
            &need(p, &ROLES),
        )?;
        Ok(got.inputs.iter().map(|p| p.view.codec).collect::<Vec<_>>())
    };
    assert_eq!(ask(q16, &[formats::bf16, q16, q16], &with)?, [0, 1]);
    assert_eq!(
        ask(q16, &[q16], &without),
        Err("the plan has no acme/q16 codec")
    );
    assert_eq!(
        ask(unread, &[unread], &with),
        Err("no codec is registered for unread")
    );
    let own = "a view names a format that is neither in the list of formats nor the contract's own";
    assert_eq!(ask(q16, &[unread], &with), Err(own));
    // One name, one codec or one number for two things among those of other crates.
    let q8 =
        |codec, word| BinaryFormat::new("q8", 8, Some(BinaryTensorElem::U8), Some(codec), word);
    let q9 =
        |codec, word| BinaryFormat::new("q9", 8, Some(BinaryTensorElem::U8), Some(codec), word);
    let two = |a: &str, b: &str| {
        format!("two formats of the contract share a name, a codec or a number: `{a}` and `{b}`")
    };
    let own = q8("acme/q8", Some(9));
    assert_eq!(
        ask(q16, &[q16, others::q16], &with),
        Err(two("q16", "q16").as_str())
    );
    assert_eq!(
        ask(q16, &[q16, q8("acme/q16", None)], &with),
        Err(two("q16", "q8").as_str())
    );
    assert_eq!(
        ask(q16, &[q16, own, q9("acme/q9", Some(9))], &with),
        Err(two("q8", "q9").as_str())
    );
    assert_eq!(
        ask(q16, &[q16, own, own, q9("acme/q9", None)], &with)?,
        [0, 1]
    );
    Ok(())
}

#[test]
fn what_no_plan_could_have_is_refused() {
    let p = policy(&IDS);
    let n = need(&p, &ROLES);
    let made = |c: ContractWire, builds: &[&str]| filled(c, builds, digest_of, &[], &n).err();
    let past =
        "a view names a format that is neither in the list of formats nor the contract's own";
    assert_eq!(
        made(contract(&[&[0]], &[FORMATS.len() as u64], &[]), &["a"]),
        Some(past)
    );
    let fewer = "the need has fewer ops than the entry covers";
    assert_eq!(made(contract(&[&[0]], &[], &[2]), &["a"]), Some(fewer));
    let digest = "a build of the contract has no launch digest";
    assert_eq!(
        made(contract(&[&[0], &[0]], &[], &[]), &["a", "c"]),
        Some(digest)
    );
    let count = "a contract names another number of builds than it has launches";
    assert_eq!(made(contract(&[&[0], &[0]], &[], &[]), &["a"]), Some(count));
    assert_eq!(made(contract(&[&[0]], &[], &[]), &["a", "b"]), Some(count));
    // A call with the word after it: one launch a rank, and both builds of each. One build too few
    // is still a wrong count.
    let then = "a launch of a library call and the word after it, `.then(..)`, has no launch digest of its own yet";
    assert_eq!(
        made(contract(&[&[0, 1]], &[], &[]), &["a", "b", "a", "b"]),
        Some(then)
    );
    assert_eq!(made(contract(&[&[0, 1]], &[], &[]), &["a"]), Some(count));
    let ranks = "a joint contract needs a plan of as many ranks as it has";
    assert_eq!(
        made(contract(&[&[0, 1, 2]], &[], &[]), &["a"; 3]),
        Some(ranks)
    );
    let mut value = contract(&[&[0]], &[], &[]);
    let node = NodeIdWire {
        base: NodeIxWire(0),
        sub: 0,
    };
    let target = TargetWire {
        node,
        group: number(0),
        index: number(0),
        element: number(0),
        pin: None,
    };
    value.events[0].int_post.push(AssertWire::Stores {
        view: view(0, 0),
        target,
    });
    let fact = "a fact of a contract is about index words, not about a value of the graph";
    assert_eq!(made(value, &["a"]), Some(fact));
    assert_eq!(
        param(&n, "row").err(),
        Some("a contract names a parameter that is no role of a plan")
    );
    let size = "a class of rows gives the sizes ROWS, REQS and PICKS, and no other";
    assert_eq!(live(&n, "PAGES").err(), Some(size));
}

#[test]
fn only_numbers_change() -> Result<(), &'static str> {
    let p = policy(&IDS);
    let n = need(&p, &ROLES);
    assert_eq!(
        (live(&n, "ROWS")?, live(&n, "REQS")?),
        ((ParamIxWire(14), 256), (ParamIxWire(13), 32))
    );
    assert_eq!(
        (live(&n, "PICKS")?, param(&n, "pages")?),
        ((ParamIxWire(12), 32), ParamIxWire(15))
    );
    // Four words a request: the picks go up, and nothing else does.
    let four = NeedWire {
        max_picked_tokens: 128,
        ..n.clone()
    };
    assert_eq!(
        (
            live(&four, "PICKS")?,
            live(&four, "REQS")?.1,
            live(&four, "ROWS")?.1
        ),
        ((ParamIxWire(12), 128), 32, 256)
    );
    // Two reads that are alike, and nodes in an order that is not the operations': all of them
    // stay, where they stand.
    let text = contract(&[&[0], &[0]], &[7, 0, 7, 1], &[1, 0, 1]);
    let got = filled(text.clone(), &["b", "a"], digest_of, &[], &n)?;
    let codecs = |c: &ContractWire| -> Vec<Vec<u64>> {
        let of = |v: &[ViewWire]| v.iter().map(|v| v.codec).collect();
        let mut out: Vec<Vec<u64>> = c
            .events
            .iter()
            .flat_map(|e| [of(&e.reads), of(&e.writes)])
            .collect();
        out.push(c.inputs.iter().map(|p| p.view.codec).collect());
        out.push(c.outputs.iter().map(|o| o.view.codec).collect());
        out
    };
    let (there, back) = (vec![0, 4, 0, 3], vec![3, 0, 4, 0]);
    assert_eq!(
        codecs(&got),
        [&there, &back, &there, &back, &there, &there].map(Clone::clone)
    );
    assert_eq!(
        got.body.iter().map(|b| b.op).collect::<Vec<_>>(),
        [41, 40, 41]
    );
    let launched: Vec<_> = got.events.iter().flat_map(|e| &e.launches).collect();
    assert_eq!(
        launched
            .iter()
            .map(|l| (l.rank, l.device, l.digest[0]))
            .collect::<Vec<_>>(),
        [(1, 6, 2), (1, 6, 1)]
    );
    // With the numbers put back, nothing else differs.
    let mut again = got;
    for (e, of) in again.events.iter_mut().zip(&text.events) {
        e.launches.clone_from(&of.launches);
        e.reads
            .iter_mut()
            .zip(&of.reads)
            .for_each(|(v, of)| v.codec = of.codec);
        e.writes
            .iter_mut()
            .zip(&of.writes)
            .for_each(|(v, of)| v.codec = of.codec);
    }
    again
        .inputs
        .iter_mut()
        .zip(&text.inputs)
        .for_each(|(p, of)| p.view.codec = of.view.codec);
    again
        .outputs
        .iter_mut()
        .zip(&text.outputs)
        .for_each(|(o, of)| o.view.codec = of.view.codec);
    again
        .body
        .iter_mut()
        .zip(&text.body)
        .for_each(|(b, of)| b.op = of.op);
    assert_eq!(again, text);
    Ok(())
}

#[test]
fn a_joint_contract_launches_on_the_device_of_each_rank() -> Result<(), &'static str> {
    let p = policy(&IDS);
    let got = filled(
        contract(&[&[0, 1], &[1], &[0]], &[], &[]),
        &["a", "a", "b", "b"],
        digest_of,
        &[],
        &need(&p, &ROLES),
    )?;
    let launched: Vec<_> = got
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .map(|l| (l.rank, l.device, l.digest[0]))
        .collect();
    assert_eq!(launched, [(0, 5, 1), (1, 6, 1), (1, 6, 2), (0, 5, 2)]);
    Ok(())
}

#[test]
fn the_digests_of_the_builds_are_all_that_changes() {
    let given = contract(&[&[0, 0], &[0]], &[0, 5], &[1]);
    let mut want = given.clone();
    (
        want.events[0].launches[0].digest,
        want.events[0].launches[1].digest,
    ) = (vec![1; 32], vec![2; 32]);
    want.events[1].launches[0].digest = vec![1; 32];
    assert_eq!(
        digested(given.clone(), &["a", "b", "a"], digest_of),
        Some(want)
    );
    // A build without a digest, one build too few and one too many.
    for builds in [&["a", "c", "a"][..], &["a", "b"], &["a", "b", "a", "b"]] {
        assert_eq!(
            digested(given.clone(), builds, digest_of),
            None,
            "{builds:?}"
        );
    }
}

/// **The launches of the parts of a merged unit become one**: the arguments of all in their order,
/// each pointer once, where it stands first, and none into a buffer inside. The same buffer from
/// another byte is another pointer, and a number stays, however often it stands there. All else is
/// the first one's, and there is no digest.
#[test]
fn the_launches_of_parts_become_one() {
    let to = |buffer: u64, offset: i64| ArgWire::Ptr {
        buffer: BufferIxWire(buffer),
        offset: number(offset),
    };
    let part = |rank: u64, args: &[ArgWire]| LaunchWire {
        digest: vec![9; 32],
        grid: vec![number(rank as i64 + 1)],
        args: args.to_vec(),
        ..launch(rank)
    };
    let word = ArgWire::Scalar {
        value: number(7),
        width: 4,
    };
    let parts = [
        part(0, &[to(0, 0), word.clone(), ArgWire::Null, to(5, 0)]),
        part(
            1,
            &[to(5, 0), word.clone(), ArgWire::Null, to(0, 256), to(0, 0)],
        ),
    ];
    let inside = [BufferIxWire(5)].into();
    let null = ArgWire::Null;
    let args = vec![to(0, 0), word.clone(), null.clone(), word, null, to(0, 256)];
    assert_eq!(
        as_one_launch(&parts, &inside),
        Some(LaunchWire {
            digest: vec![],
            args,
            ..parts[0].clone()
        })
    );
    // Nothing lies inside: of nine arguments two pointers stand there a second time.
    let all = as_one_launch(&parts, &[].into()).map(|l| l.args.len());
    assert_eq!(all, Some(7));
    assert_eq!(as_one_launch(&[], &inside), None);
}

/// **The digest of a merged unit's program goes to its launch**, and nothing else changes.
#[test]
fn a_digest_changes_the_digest_alone() {
    let was = contract(&[&[0]], &[0], &[0]);
    let mut now = was.clone();
    with_digest(&mut now, &[3; 32]);
    assert_eq!(now.events[0].launches[0].digest, vec![3; 32]);
    now.events[0].launches[0].digest = vec![];
    assert_eq!(now, was);
}

/// A pointer that goes by a parameter begins where it does with that at 0, one that does not stays,
/// and nothing else of the contract changes.
#[test]
fn a_pointer_begins_at_the_first_place() {
    let points = |terms: Vec<(i64, VarWire)>| ArgWire::Ptr {
        buffer: BufferIxWire(2),
        offset: AffineWire {
            linear: LinearWire {
                terms,
                ..sum(4_096)
            },
            words: vec![],
        },
    };
    let place = VarWire::Param(ParamIxWire(3));
    let with = |terms| {
        let mut c = contract(&[&[0]], &[0], &[0]);
        c.events[0].launches[0].args = vec![points(vec![]), points(terms)];
        c
    };
    let mut now = with(vec![(512, place.clone())]);
    assert_eq!(at_the_first_place(&mut now), [place].into());
    assert_eq!(now, with(vec![]));
    assert!(at_the_first_place(&mut now).is_empty());
    assert_eq!(now, with(vec![]));
}
