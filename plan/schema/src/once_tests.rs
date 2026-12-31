//! What [`crate::contract_entry::apart`] makes of a contract of three launches, and each form that
//! it refuses.
use crate::data::*;
use crate::ids::{BufferIxWire, NodeIxWire};
use crate::kernel::{BufferRoleWire, BuiltWire};
use crate::contract_entry::apart;

const X: u64 = 0;
const Y: u64 = 1;
const TABLE: u64 = 2;
const COUNT: u64 = 3;

fn linear(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}
fn number(constant: i64) -> AffineWire {
    AffineWire {
        linear: linear(constant),
        words: vec![],
    }
}

fn view(b: u64) -> ViewWire {
    ViewWire {
        rank: 1,
        bounds: vec![linear(1)],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(b),
            offset: number(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0),
    }
}

/// `least <=` the first word of each of `of`, added.
fn says(of: &[u64], least: i64) -> AssertWire {
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: sum_of(of, least),
    }
}

fn sum_of(of: &[u64], least: i64) -> AffineWire {
    let word = |b: &u64| {
        (
            1,
            WordWire {
                buffer: BufferIxWire(*b),
                index: linear(0),
                kind: WordKindWire::I32,
            },
        )
    };
    AffineWire {
        linear: linear(-least),
        words: of.iter().map(word).collect(),
    }
}

fn target() -> TargetWire {
    TargetWire {
        node: NodeIdWire {
            base: NodeIxWire(0),
            sub: 0,
        },
        group: number(0),
        index: number(0),
        element: number(0),
        pin: None,
    }
}

fn event(preds: &[u64], reads: &[u64], writes: &[u64]) -> EventWire {
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    EventWire {
        launches: vec![launch],
        preds: preds.to_vec(),
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

/// The first launch writes the table and the counter from x; the second reads them, counts, and
/// writes y; the third reads the table and sets the counter back.
fn three() -> BuiltWire {
    let mut events = vec![
        event(&[], &[X], &[TABLE, COUNT]),
        event(&[0], &[X, TABLE, COUNT], &[Y, COUNT]),
        event(&[0, 1], &[TABLE], &[COUNT]),
    ];
    events[0].int_pre = vec![says(&[X], 0), says(&[Y], 9)];
    events[0].int_post = vec![says(&[TABLE], 1), says(&[COUNT], 2), says(&[TABLE, X], 3)];
    let port = PortWire {
        view: view(X),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = OutputWire {
        view: view(Y),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    let role = |b| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: format!("b{b}"),
        bytes: Some(4),
        scratch: b >= TABLE,
        rank: None,
        persistent: false,
    };
    BuiltWire {
        origin: None,
        contract: ContractWire {
            events,
            items: number(1),
            inputs: vec![port],
            body: vec![],
            outputs: vec![output],
        },
        run_first: None,
        binding: BindingWire {
            body_nodes: vec![],
            item_group: number(0),
            item_index: number(0),
            inputs: vec![target()],
            outputs: vec![target()],
        },
        buffers: (0..4).map(role).collect(),
    }
}

/// The first word of `b` is none of the first words of x.
fn apart_from_x(b: u64) -> AssertWire {
    let family = |b: u64| {
        let word = WordWire {
            buffer: BufferIxWire(b),
            index: linear(0),
            kind: WordKindWire::I32,
        };
        let value = AffineWire {
            linear: linear(0),
            words: vec![(1, word)],
        };
        FamilyWire {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            value,
        }
    };
    AssertWire::Apart {
        left: family(b),
        right: family(X),
    }
}

/// Buffer `b` holds a value of the graph.
fn stores(b: u64) -> AssertWire {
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
    AssertWire::Stores {
        view: view(b),
        target,
    }
}

/// What the first launch asks for a later one alone goes to the rest, of any form.
#[test]
fn a_fact_of_another_form_about_a_later_launch_is_the_rests() -> Result<(), &'static str> {
    let AssertWire::Apart { left, right: _ } = apart_from_x(Y) else {
        return Err("two lists");
    };
    let of_y = AssertWire::Apart {
        right: left.clone(),
        left,
    };
    let mut whole = three();
    whole.contract.events[0].int_pre = vec![says(&[X], 0), of_y.clone(), stores(Y)];
    let got = apart(whole, 1)?;
    assert_eq!(
        got.run_first.ok_or("nothing before")?.events[0].int_pre,
        [says(&[X], 0)]
    );
    assert_eq!(
        got.contract.events[0].int_pre[..3],
        [says(&[X], 0), of_y, stores(Y)]
    );
    Ok(())
}

#[test]
fn the_first_launch_goes_and_its_facts_stay() -> Result<(), &'static str> {
    let whole = three();
    let got = apart(whole.clone(), 1)?;
    let before = got.run_first.ok_or("nothing before")?;
    // It keeps what it asks of its own buffers; what it asks of y, which it is not given, is the
    // rest's alone.
    let mut alone = whole.contract.events[0].clone();
    alone.int_pre.truncate(1);
    assert_eq!(before.events, [alone]);
    assert_eq!(before.items, whole.contract.items);
    assert!(before.inputs.is_empty() && before.body.is_empty() && before.outputs.is_empty());
    let [forward, join] = &got.contract.events[..] else {
        return Err("two launches are left");
    };
    assert_eq!(
        (forward.preds.clone(), join.preds.clone()),
        (vec![], vec![0])
    );
    let (table, count, both) = (says(&[TABLE], 1), says(&[COUNT], 2), says(&[TABLE, X], 3));
    // The table is read by both, the counter is written before the join, and x is not the join's.
    assert_eq!(
        forward.int_pre,
        [
            says(&[X], 0),
            says(&[Y], 9),
            table.clone(),
            count.clone(),
            both
        ]
    );
    assert_eq!(join.int_pre, [table]);
    // Nobody writes the table; behind the join the counter is as it was.
    assert_eq!(
        (forward.int_post.len(), &join.int_post[..]),
        (0, &[count][..])
    );
    let scratch: Vec<bool> = got.buffers.iter().map(|b| b.scratch).collect();
    assert_eq!(scratch, [false; 4]);
    assert_eq!(
        (got.contract.inputs, got.contract.outputs),
        (whole.contract.inputs, whole.contract.outputs)
    );
    Ok(())
}

/// Two launches in front: the second makes the counter from the table, which the first one made.
/// What it asks of the table is no question to the rest beyond what the first leaves, and a fact
/// that it alone asks for needs no later reader.
#[test]
fn two_first_launches_go_together() -> Result<(), &'static str> {
    let mut whole = three();
    whole.contract.events = vec![
        event(&[], &[X], &[TABLE]),
        event(&[0], &[TABLE], &[COUNT]),
        event(&[1], &[X, COUNT], &[Y]),
    ];
    let [first, second, _] = &mut whole.contract.events[..] else {
        return Err("three launches");
    };
    first.int_post = vec![says(&[TABLE], 1)];
    second.int_pre = vec![says(&[TABLE], 1), says(&[X], 5)];
    second.int_post = vec![says(&[COUNT], 2)];
    let got = apart(whole.clone(), 2)?;
    let before = got.run_first.ok_or("nothing before")?;
    let mut alone = whole.contract.events[..2].to_vec();
    // What the second asks of x stays, though the first one alone is given it.
    // The last of them leaves the first one's fact again: a plan carries what a unit's last launch
    // leaves.
    alone[1].int_post.push(says(&[TABLE], 1));
    assert_eq!(before.events, alone);
    // It asks for it too, where the text did not; and what it writes over itself it does not say.
    let mut silent = whole.clone();
    silent.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(7),
        role: "b7".into(),
        ..silent.buffers[TABLE as usize].clone()
    });
    silent.contract.events[0]
        .writes
        .extend([view(7), view(COUNT)]);
    silent.contract.events[0]
        .int_post
        .extend([says(&[7], 4), says(&[COUNT], 6)]);
    silent.contract.events[2].reads.push(view(7));
    let got_silent = apart(silent, 2)?;
    // What the second writes over is between the two alone: it stands where the first said it, and
    // the rest is told what the second left.
    let rest = &got_silent.contract.events[0].int_pre;
    assert!(
        !rest.contains(&says(&[COUNT], 6))
            && rest.contains(&says(&[COUNT], 2))
            && rest.contains(&says(&[7], 4))
    );
    let mut two = got_silent.run_first.ok_or("nothing before")?.events;
    let last = two.pop().ok_or("no launch")?;
    assert!(two[0].int_post.contains(&says(&[COUNT], 6)));
    assert!(last.int_pre.contains(&says(&[7], 4)) && last.int_post.contains(&says(&[7], 4)));
    assert!(
        !last.int_pre.contains(&says(&[COUNT], 6)) && !last.int_post.contains(&says(&[COUNT], 6))
    );
    let [rest] = &got.contract.events[..] else {
        return Err("one launch is left");
    };
    assert_eq!(rest.preds, Vec::<u64>::new());
    assert_eq!(rest.int_pre, [says(&[X], 5), says(&[COUNT], 2)]);
    // A fact that speaks of x too, which the last launch is not given here, is asked by it all the
    // same: it is given the counter. The second one, which says it, is given x.
    let mut apart_from_x = whole.clone();
    apart_from_x.contract.events[1].reads.push(view(X));
    apart_from_x.contract.events[2] = event(&[1], &[COUNT], &[Y]);
    apart_from_x.contract.events[1].int_post = vec![says(&[COUNT, X], 2)];
    let got = apart(apart_from_x, 2)?;
    assert!(got.contract.events[0]
        .int_pre
        .contains(&says(&[COUNT, X], 2)));
    // What the second asks of the first one's table has to stay with it: a stored value, a fact of
    // two sides, and a sum with a word that it is not given are refused.
    let side = |b: u64| FamilyWire {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        value: sum_of(&[b], 0),
    };
    let stored = |b: u64| AssertWire::Stores {
        view: view(b),
        target: target(),
    };
    let apart_of = |a: u64, b: u64| AssertWire::Apart {
        left: side(a),
        right: side(b),
    };
    for lost in [
        stored(TABLE),
        apart_of(TABLE, X),
        apart_of(X, TABLE),
        says(&[TABLE, X], 7),
    ] {
        let mut asks = whole.clone();
        asks.contract.events[1].int_pre.push(lost);
        let why = apart(asks, 2).expect_err("refused");
        assert!(
            why.contains("asks of a buffer that a first launch writes"),
            "{why}"
        );
    }
    // About a buffer that no first launch is given each of these goes to the rest alone.
    for kept in [stored(Y), apart_of(Y, Y)] {
        let mut asks = whole.clone();
        asks.contract.events[1].int_pre.push(kept.clone());
        let got = apart(asks, 2)?;
        assert!(got.contract.events[0].int_pre.contains(&kept));
        assert!(got
            .run_first
            .ok_or("nothing before")?
            .events
            .iter()
            .all(|e| !e.int_pre.contains(&kept)));
    }
    // About x, which the first one is given, both halves ask that two lists differ. A stored value
    // the first one would lose: refused.
    for both in [apart_of(X, X), apart_of(Y, X)] {
        let mut asks = whole.clone();
        asks.contract.events[1].int_pre.push(both.clone());
        let got = apart(asks, 2)?;
        assert!(got.contract.events[0].int_pre.contains(&both));
        assert!(got.run_first.ok_or("nothing before")?.events[1]
            .int_pre
            .contains(&both));
    }
    let mut asks = whole.clone();
    asks.contract.events[1].int_pre.push(stored(X));
    assert!(apart(asks, 2)
        .expect_err("refused")
        .contains("asks for no stored value"));
    // A stored value is nothing that a first launch leaves.
    let mut leaves = whole.clone();
    leaves.contract.events[0].int_post.push(stored(TABLE));
    assert!(apart(leaves, 2)
        .expect_err("refused")
        .contains("about a word that its launch writes"));
    // The second asks what the first left of the table, and no later launch is given it; without
    // that question nobody asks, and that is refused.
    let mut unasked = whole.clone();
    unasked.contract.events[1].int_pre.clear();
    assert!(apart(unasked, 2)
        .expect_err("refused")
        .contains("no later launch is given every buffer"));
    // One too few: the second would run in every unit.
    assert!(apart(whole.clone(), 1)
        .expect_err("refused")
        .contains("it is one of them"));
    // All three cannot go, and a launch in front that says nothing is refused.
    assert!(apart(whole.clone(), 3)
        .expect_err("refused")
        .contains("in front of a later launch"));
    whole.contract.events[1].int_post.clear();
    assert!(apart(whole, 2)
        .expect_err("refused")
        .contains("leaves a fact"));
    Ok(())
}

#[test]
fn each_form_that_cannot_run_once_is_refused() {
    let said = |change: &dyn Fn(&mut BuiltWire)| {
        let mut b = three();
        change(&mut b);
        apart(b, 1).expect_err("refused")
    };
    type Change = fn(&mut BuiltWire);
    let all: [(Change, &str); 12] = [
        (
            |b| b.contract.events.truncate(1),
            "stands in front of a later launch",
        ),
        (
            |b| b.contract.events[1].launches[0].rank = 1,
            "of several ranks",
        ),
        (
            |b| b.contract.inputs[0].view = view(TABLE),
            "writes no value of the graph",
        ),
        (
            |b| b.contract.outputs[0].view = view(TABLE),
            "writes no value of the graph",
        ),
        (
            |b| b.contract.outputs[0].view.write_units = view(TABLE).cells,
            "writes no value of the graph",
        ),
        // Nobody left it what it asks of the table that it writes.
        (
            |b| b.contract.events[0].int_pre.push(apart_from_x(TABLE)),
            "what none before it left",
        ),
        // It has no value of the graph.
        (
            |b| b.contract.events[0].int_pre.push(stores(X)),
            "asks for no stored value",
        ),
        (
            |b| b.buffers[2].scratch = false,
            "writes scratch of its contract alone",
        ),
        (|b| b.contract.events[0].int_post.clear(), "leaves a fact"),
        // Then nothing would ask of the counter whether a unit in between wrote over it.
        (
            |b| drop(b.contract.events[0].int_post.remove(1)),
            "says nothing of it",
        ),
        (
            |b| b.contract.events[0].int_post[0] = says(&[X], 1),
            "about a word that its launch writes",
        ),
        (
            |b| {
                b.contract.events[0].writes.push(view(7));
                b.contract.events[0].int_post[0] = says(&[TABLE, 7], 1);
            },
            "no later launch is given every buffer",
        ),
    ];
    for (change, why) in all {
        let got = said(&change);
        assert!(got.contains(why), "{got}, not {why}");
    }
}

/// **A first launch may ask that two lists of words have no number in common**, given one of them
/// or both, and the rest asks it too: neither half loses what the text states.
#[test]
fn a_first_launch_asks_that_two_lists_differ() -> Result<(), &'static str> {
    let mut b = three();
    b.contract.events[0].int_pre.push(apart_from_x(Y));
    let got = apart(b, 1)?;
    assert!(got.run_first.ok_or("nothing before")?.events[0]
        .int_pre
        .contains(&apart_from_x(Y)));
    assert!(got.contract.events[0].int_pre.contains(&apart_from_x(Y)));
    Ok(())
}

/// **One fact about two lists, of which each goes to a launch of its own**: both launches ask for
/// the whole of it, so for each the plan check finds who left it and that nobody wrote over either
/// list, or over the buffer that they were made from. With one list given to nobody the fact is
/// refused, and so is it where a launch writes over a list before the other one asks.
#[test]
fn two_launches_ask_one_fact_together() -> Result<(), &'static str> {
    let made_of = || says(&[TABLE, COUNT, PAGES], 1);
    let two = |second: EventWire| {
        let mut b = three();
        b.contract.events = vec![
            event(&[], &[PAGES], &[TABLE, COUNT]),
            event(&[0], &[X, TABLE], &[Y]),
            second,
        ];
        b.contract.events[0].int_post = vec![made_of()];
        b
    };
    let got = apart(two(event(&[1], &[Y, COUNT], &[Y])), 1)?;
    assert!(got.contract.events.iter().all(|e| e.int_pre == [made_of()]));
    let why = apart(two(event(&[1], &[Y], &[Y])), 1).expect_err("refused");
    assert!(
        why.contains("no later launch is given every buffer"),
        "{why}"
    );
    let mut over = two(event(&[1], &[Y, COUNT], &[Y]));
    over.contract.events[1].writes.push(view(TABLE));
    let why = apart(over, 1).expect_err("refused");
    assert!(why.contains("that no later launch asks for"), "{why}");
    Ok(())
}

/// **A first launch says nothing of a buffer that it never saw**: `counted` is given the table that
/// `listed` made from x, and not x. That its counter fits x it may say only if it asked what the
/// table has to do with x; to ask about another buffer is no help, and what it asks somebody has to
/// have left.
#[test]
fn a_first_launch_asks_about_what_it_was_not_given() -> Result<(), &'static str> {
    let with = |asks: &[&[u64]], listed: &[&[u64]]| {
        let mut b = two_in_front();
        b.contract.events[0]
            .int_post
            .extend(listed.iter().map(|of| says(of, 3)));
        b.contract.events[1]
            .int_pre
            .extend(asks.iter().map(|of| says(of, 3)));
        b.contract.events[1].int_post.push(says(&[COUNT, X], 4));
        apart(b, 2)
    };
    let unseen = "names a buffer that its launch is not given, and asks nothing that ties it to one that it is";
    assert!(with(&[], &[]).expect_err("refused").contains(unseen));
    assert!(with(&[&[TABLE]], &[&[TABLE]])
        .expect_err("refused")
        .contains(unseen));
    // That the words of x are in range ties x to nothing.
    assert!(with(&[&[X]], &[]).expect_err("refused").contains(unseen));
    assert!(with(&[&[TABLE, X]], &[])
        .expect_err("refused")
        .contains("what none before it left"));
    with(&[&[TABLE, X]], &[&[TABLE, X]]).map(drop)
}

/// Four launches, two of them in front: `listed` makes the table from x, `counted` makes the
/// counter from the table and from a buffer of the plan, `PAGES`, that `listed` is not given;
/// `forward` reads all of it, and `join` sets the counter back.
fn two_in_front() -> BuiltWire {
    let mut b = three();
    let mut events = vec![
        event(&[], &[X], &[TABLE]),
        event(&[0], &[TABLE, PAGES], &[COUNT]),
        event(&[1], &[X, TABLE, COUNT], &[Y]),
        event(&[2], &[COUNT], &[COUNT]),
    ];
    events[0].int_post = vec![says(&[TABLE], 1)];
    events[1].int_pre = vec![says(&[TABLE], 1)];
    events[1].int_post = vec![says(&[COUNT], 2)];
    b.contract.events = events;
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(PAGES),
        role: "pages".into(),
        scratch: false,
        ..b.buffers[0].clone()
    });
    b
}

const PAGES: u64 = 4;

/// **A condition stays with the launches that need it, wherever the text states it.** A text states
/// before its first launch what a later one alone needs: here the range of the pages, which the
/// second of two first launches reads by. Left out of the half, it would be declared right for any
/// pages.
#[test]
fn what_a_later_first_launch_needs_stays_in_the_half() -> Result<(), &'static str> {
    let of = |facts: &[AssertWire]| {
        let mut whole = two_in_front();
        whole.contract.events[0].int_pre = facts.to_vec();
        let got = apart(whole, 2)?;
        let half: Vec<_> = got
            .run_first
            .ok_or("nothing before")?
            .events
            .into_iter()
            .flat_map(|e| e.int_pre)
            .collect();
        Ok::<_, &'static str>((half, got.contract.events[0].int_pre.clone()))
    };
    // Of the pages alone; of the pages and of y, which none of the two is given; and of no buffer
    // at all.
    let kept = [says(&[PAGES], 3), says(&[PAGES, Y], 4), says(&[], -5)];
    let (half, rest) = of(&kept)?;
    assert!(
        kept.iter().all(|f| half.contains(f) && rest.contains(f)),
        "{half:?}"
    );
    // Of y alone: no question to the two, and the rest asks it.
    let (half, rest) = of(&[says(&[Y], 6)])?;
    assert!(!half.contains(&says(&[Y], 6)) && rest.contains(&says(&[Y], 6)));
    Ok(())
}

/// A fact belongs to the launch that writes a word of it, or that asked for it and says it again.
#[test]
fn a_fact_is_of_the_launch_that_says_it() -> Result<(), &'static str> {
    let mut early = two_in_front();
    early.contract.events[0].int_post.push(says(&[COUNT], 2));
    assert!(apart(early, 2)
        .expect_err("refused")
        .contains("about a word that its launch writes"));
    // The second says again what it asked for: the rest hears it once.
    let mut again = two_in_front();
    again.contract.events[1].int_post.push(says(&[TABLE], 1));
    let rest = apart(again, 2)?.contract.events[0].int_pre.clone();
    assert_eq!(rest.iter().filter(|f| **f == says(&[TABLE], 1)).count(), 1);
    // The second writes the table over and does not say what stands there now: the rest, which
    // reads it, is told nothing, and that is refused.
    let mut over = two_in_front();
    over.contract.events[1].writes.push(view(TABLE));
    assert!(apart(over, 2)
        .expect_err("refused")
        .contains("says nothing of it"));
    Ok(())
}

/// The order is what each launch waits for, and not its place in the list.
#[test]
fn launches_beside_each_other_are_no_order() -> Result<(), &'static str> {
    let mut first = two_in_front();
    first.contract.events[1].preds.clear();
    assert!(apart(first, 2)
        .expect_err("refused")
        .contains("wait for each other"));
    // The join writes the counter that the launch in front of it reads, and does not wait for it.
    let mut later = two_in_front();
    later.contract.events[3].preds = vec![1];
    assert!(apart(later, 2)
        .expect_err("refused")
        .contains("neither waits for the other"));
    // Two that only read it may stand beside each other, and one may wait for the other through a
    // third.
    let mut reads = two_in_front();
    reads.contract.events[3] = event(&[1], &[COUNT], &[]);
    apart(reads, 2)?;
    let mut through = two_in_front();
    through.contract.events.insert(3, event(&[2], &[X], &[]));
    through.contract.events[4].preds = vec![3];
    apart(through, 2)?;
    Ok(())
}

/// **That a first launch asks for a fact is no answer for the rest.** The first one leaves a fact
/// of the table and of a second buffer, and the second one asks for it. A later launch that is
/// given the table alone cannot ask it: nothing would say whether a unit in between wrote over the
/// table.
#[test]
fn what_the_second_first_launch_asks_is_not_asked_by_the_rest() {
    const BESIDE: u64 = 5;
    let of = |forward: EventWire| {
        let mut b = two_in_front();
        b.buffers.push(BufferRoleWire {
            buffer: BufferIxWire(BESIDE),
            role: "beside".into(),
            ..b.buffers[TABLE as usize].clone()
        });
        b.contract.events[0].writes.push(view(BESIDE));
        b.contract.events[0].int_post = vec![says(&[TABLE, BESIDE], 1)];
        b.contract.events[1].reads.push(view(BESIDE));
        b.contract.events[1].int_pre = vec![says(&[TABLE, BESIDE], 1)];
        b.contract.events[2] = forward;
        apart(b, 2)
    };
    let reads = event(&[1], &[X, TABLE, COUNT], &[Y]);
    assert!(of(reads)
        .expect_err("refused")
        .contains("says nothing of it"));
    let writes = event(&[1], &[X, COUNT], &[Y, TABLE]);
    assert!(of(writes)
        .expect_err("refused")
        .contains("that no later launch asks for"));
    // Given both it asks; given neither it has nothing to ask.
    let both = of(event(&[1], &[X, TABLE, BESIDE, COUNT], &[Y])).expect("two halves");
    assert!(both.contract.events[0]
        .int_pre
        .contains(&says(&[TABLE, BESIDE], 1)));
    assert!(of(event(&[1], &[X, COUNT], &[Y])).is_ok());
}

/// `three` on two ranks that are alike: the launches stand launch by launch, and each rank has its
/// own buffers, those of rank 1 from number `NEXT` on.
fn on_two_ranks() -> BuiltWire {
    const RANKS: u64 = 2;
    let mut b = three();
    let one = b.contract.events.clone();
    b.contract.events = one
        .iter()
        .flat_map(|e| (0..RANKS).map(|rank| on_rank(e, rank)))
        .collect();
    for e in &mut b.contract.events {
        let rank = e.launches[0].rank;
        e.preds.iter_mut().for_each(|p| *p = *p * RANKS + rank);
    }
    b.buffers = (0..RANKS)
        .flat_map(|rank| {
            three().buffers.into_iter().map(move |r| BufferRoleWire {
                buffer: BufferIxWire(r.buffer.0 + rank * NEXT),
                rank: Some(rank),
                ..r
            })
        })
        .collect();
    let (port, output) = (&b.contract.inputs[0], &b.contract.outputs[0]);
    let (port, output) = (
        PortWire {
            view: view(X + NEXT),
            ..port.clone()
        },
        OutputWire {
            view: view(Y + NEXT),
            ..output.clone()
        },
    );
    b.contract.inputs.push(port);
    b.contract.outputs.push(output);
    b
}

/// How far the buffers of rank 1 lie behind those of rank 0.
const NEXT: u64 = 4;

/// Event `e` on rank `rank`, over that rank's buffers.
fn on_rank(e: &EventWire, rank: u64) -> EventWire {
    let own = |b: &mut BufferIxWire| b.0 += rank * NEXT;
    let mut e = e.clone();
    e.launches[0].rank = rank;
    for v in e.reads.iter_mut().chain(&mut e.writes) {
        v.cells.iter_mut().for_each(|c| own(&mut c.buffer));
    }
    for f in e.int_pre.iter_mut().chain(&mut e.int_post) {
        if let AssertWire::AllHold { conclusion, .. } = f {
            conclusion
                .words
                .iter_mut()
                .for_each(|(_, w)| own(&mut w.buffer));
        }
    }
    e
}

/// **Of ranks that are alike the first launch of each goes**, and what is left and asked is said of
/// each rank as of a contract of its own.
#[test]
fn alike_ranks_are_cut_each_as_one() -> Result<(), &'static str> {
    let (one, two) = (apart(three(), 1)?, apart(on_two_ranks(), 2)?);
    let (before, alone) = (
        two.run_first.ok_or("nothing before")?,
        one.run_first.ok_or("nothing before")?,
    );
    assert_eq!((before.events.len(), two.contract.events.len()), (2, 4));
    assert!(before.inputs.is_empty() && before.body.is_empty() && before.outputs.is_empty());
    for (all, own) in [(&before, &alone), (&two.contract, &one.contract)] {
        for (at, e) in all.events.iter().enumerate() {
            let (launch, rank) = (at / 2, at as u64 % 2);
            let mut of_one = on_rank(&own.events[launch], rank);
            of_one.preds.iter_mut().for_each(|p| *p = *p * 2 + rank);
            assert_eq!(e, &of_one, "launch {launch} on rank {rank}");
        }
    }
    let whole = on_two_ranks().contract;
    assert_eq!(
        (two.contract.inputs, two.contract.outputs),
        (whole.inputs, whole.outputs)
    );
    assert!(two.buffers.iter().all(|b| !b.scratch));
    Ok(())
}

/// Planted: ranks that are not alike, and a launch that has to do with another rank's buffers.
#[test]
fn ranks_that_are_not_alike_have_nothing_once() {
    type Change = fn(&mut BuiltWire);
    let (other, theirs) = (
        "only if its ranks are alike",
        "its own rank's buffers alone",
    );
    let changes: [(&str, Change, &str); 8] = [
        (
            "a rank has a launch less",
            |b| drop(b.contract.events.pop()),
            other,
        ),
        (
            "the ranks stand in another order",
            |b| b.contract.events.swap(2, 3),
            other,
        ),
        (
            "one rank behind the other",
            |b| b.contract.events.sort_by_key(|e| e.launches[0].rank),
            other,
        ),
        (
            "a launch on both ranks",
            |b| {
                let mut launch = b.contract.events[0].launches[0].clone();
                launch.rank = 1;
                b.contract.events[0].launches.push(launch);
            },
            other,
        ),
        (
            "a launch that waits for the other rank",
            |b| b.contract.events[2].preds.push(1),
            other,
        ),
        (
            "a first launch that reads the other rank's buffer",
            |b| b.contract.events[0].reads.push(view(X + NEXT)),
            theirs,
        ),
        (
            "a fact over buffers of two ranks",
            |b| {
                b.contract.events[0]
                    .int_post
                    .push(says(&[TABLE, TABLE + NEXT], 1));
            },
            theirs,
        ),
        (
            "a question about the other rank's buffer",
            |b| b.contract.events[1].int_pre.push(says(&[X], 0)),
            theirs,
        ),
    ];
    for (what, change, why) in changes {
        let mut b = on_two_ranks();
        change(&mut b);
        let said = apart(b, 2).expect_err(what);
        assert!(said.contains(why), "{what}: {said}");
    }
    // The launch of one rank alone, which would leave the other's behind.
    assert!(apart(on_two_ranks(), 1)
        .expect_err("refused")
        .contains("as many launches"));
    // A rank whose first launch leaves nothing: what is asked of one rank is asked of each.
    let mut silent = on_two_ranks();
    silent.contract.events[1].int_post.clear();
    assert!(apart(silent, 2)
        .expect_err("refused")
        .contains("leaves a fact"));
}
