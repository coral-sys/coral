//! **The first launches of a contract taken out of it, to run once a step** ([`cut`]). A contract
//! whose `once![at L: ..]` name its first launches is answered as two: one with those launches
//! alone, which has no input, no operation and no output and leaves integer facts, and the rest,
//! which asks for those facts. The plan builder puts the first in front of the first unit that asks
//! for it, and the other units of the step rest on it too.
//!
//! What the rest writes over, it says again behind its last write, so the next unit finds the facts
//! as this one did.
//!
//! The plan verifier asks where each fact of a unit comes from, and that nothing wrote its words in
//! between. **What is given here is a proposal**: a card makes the halves of the text's own
//! launches, and holds the facts against the text (`coral_plan_contract_builders::halves`).
use crate::contract_data::*;
use crate::ids::BufferIxWire;

fn words<'a>(sums: impl IntoIterator<Item = &'a AffineWire>) -> Vec<BufferIxWire> {
    sums.into_iter()
        .flat_map(|a| &a.words)
        .map(|(_, w)| w.buffer)
        .collect()
}

/// The buffers whose words a fact reads, where it is a sum of words or says that such sums differ;
/// none for a fact of another form.
fn words_of(fact: &AssertWire) -> Option<Vec<BufferIxWire>> {
    match fact {
        AssertWire::AllHold {
            rank: _,
            bounds: _,
            guards,
            conclusion: last,
        }
        | AssertWire::Distinct {
            rank: _,
            bounds: _,
            guards,
            value: last,
        } => Some(words(guards.iter().chain([last]))),
        AssertWire::Stores { .. } | AssertWire::Apart { .. } => None,
    }
}

/// Every buffer that a fact of any form is about.
fn buffers_of(fact: &AssertWire) -> Vec<BufferIxWire> {
    match fact {
        AssertWire::AllHold { .. } | AssertWire::Distinct { .. } => {
            words_of(fact).unwrap_or_default()
        }
        AssertWire::Apart { left, right } => words(
            [left, right]
                .into_iter()
                .flat_map(|f| f.guards.iter().chain([&f.value])),
        ),
        AssertWire::Stores { view, target } => {
            let TargetWire {
                node: _,
                group,
                index,
                element,
                pin,
            } = target;
            let sums = view.guards.iter().chain(
                view.cells
                    .iter()
                    .chain(&view.write_units)
                    .map(|c| &c.offset),
            );
            let pinned = pin.iter().flat_map(|p| &p.guards);
            let mut all = words(sums.chain([group, index, element]).chain(pinned));
            all.extend(cells(std::slice::from_ref(view)));
            all
        }
    }
}

/// Whether a fact is a sum of words. No other form goes from a first launch to a later one.
fn sum(fact: &AssertWire) -> bool {
    words_of(fact).is_some()
}

fn cells(views: &[ViewWire]) -> impl Iterator<Item = BufferIxWire> + '_ {
    views
        .iter()
        .flat_map(|v| v.cells.iter().chain(&v.write_units))
        .map(|c| c.buffer)
}

/// Whether event `e` writes one of `words`.
fn writes(e: &EventWire, words: &[BufferIxWire]) -> bool {
    cells(&e.writes).any(|b| words.contains(&b))
}

/// The buffers that event `e` is given.
fn given_to(e: &EventWire) -> impl Iterator<Item = BufferIxWire> + '_ {
    cells(&e.reads).chain(cells(&e.writes))
}

/// Whether event `e` is given every one of `words`.
fn given(e: &EventWire, words: &[BufferIxWire]) -> bool {
    let all: Vec<BufferIxWire> = given_to(e).collect();
    words.iter().all(|b| all.contains(b))
}

/// Whether event `e` is given one of `words`.
fn touches(e: &EventWire, words: &[BufferIxWire]) -> bool {
    given_to(e).any(|b| words.contains(&b))
}

/// Which of the launches in front of launch `n` of `events` have run before it: the ones that it
/// waits for, and the ones that those waited for. The place in the list alone says nothing of it.
fn ran_before(events: &[EventWire], n: usize) -> Vec<bool> {
    let mut ran = vec![false; n];
    for at in (0..=n).rev() {
        if at == n || ran[at] {
            for p in events[at]
                .preds
                .iter()
                .filter_map(|p| usize::try_from(*p).ok())
                .filter(|p| *p < at)
            {
                ran[p] = true;
            }
        }
    }
    ran
}

/// How many ranks `events` have. Of several, all are alike: the events stand launch by launch, and
/// of each launch one event a rank, in one order of the ranks. An event waits for events of its own
/// rank alone, and it is given and speaks of no buffer that is given to another.
fn ranks(events: &[EventWire]) -> Result<usize, &'static str> {
    const NONE: &str = "a contract of several ranks has a launch that runs once a step only if its ranks are alike";
    let first = |e: &EventWire| e.launches.first().map(|l| l.rank);
    let mut all = events.iter().flat_map(|e| &e.launches).map(|l| l.rank);
    if all.next().is_some_and(|one| all.all(|r| r == one)) {
        return Ok(1);
    }
    let of: Vec<u64> = events
        .iter()
        .map(|e| first(e).filter(|r| e.launches.iter().all(|l| l.rank == *r)))
        .collect::<Option<_>>()
        .ok_or(NONE)?;
    let many = (1..of.len()).find(|i| of[*i] == of[0]).unwrap_or(of.len());
    if many < 2 {
        return Err(NONE);
    }
    let own = |i: usize, p: &u64| usize::try_from(*p).is_ok_and(|p| p % many == i % many);
    if !of.len().is_multiple_of(many)
        || (0..many).any(|i| of[..i].contains(&of[i]))
        || of.iter().enumerate().any(|(i, r)| *r != of[i % many])
        || events
            .iter()
            .enumerate()
            .any(|(i, e)| !e.preds.iter().all(|p| own(i, p)))
    {
        return Err(NONE);
    }
    let theirs = |not: usize| {
        let all = events.iter().enumerate();
        all.filter(move |(i, _)| i % many != not)
            .flat_map(|(_, e)| given_to(e))
    };
    for rank in 0..many {
        let theirs: Vec<BufferIxWire> = theirs(rank).collect();
        let mut own = events.iter().skip(rank).step_by(many);
        if own.any(|e| {
            let said = e.int_pre.iter().chain(&e.int_post).flat_map(buffers_of);
            given_to(e).chain(said).any(|b| theirs.contains(&b))
        }) {
            return Err("of ranks that are alike, each launch is given and speaks of its own rank's buffers alone");
        }
    }
    Ok(many)
}

/// The events of one of `many` ranks ([`ranks`]), which wait for each other by their places in this
/// list.
fn of_rank(events: &[EventWire], rank: usize, many: usize) -> Vec<EventWire> {
    let mut own: Vec<EventWire> = events.iter().skip(rank).step_by(many).cloned().collect();
    for p in own.iter_mut().flat_map(|e| &mut e.preds) {
        *p /= many as u64;
    }
    own
}

/// The events of all ranks as they stood, launch by launch, from those of each ([`of_rank`]).
fn by_launch(each: impl ExactSizeIterator<Item = Vec<EventWire>>) -> Vec<EventWire> {
    let many = each.len();
    let mut all: Vec<(usize, EventWire)> = vec![];
    for (rank, own) in each.enumerate() {
        for (at, mut e) in own.into_iter().enumerate() {
            e.preds
                .iter_mut()
                .for_each(|p| *p = *p * many as u64 + rank as u64);
            all.push((at * many + rank, e));
        }
    }
    all.sort_by_key(|(at, _)| *at);
    all.into_iter().map(|(_, e)| e).collect()
}

/// `contract` cut behind its first `n` launches: those alone, and the rest. Both count the same
/// items.
///
/// **No condition is left out without a word.** Each fact that the text states stands in one of the
/// halves at the least, and in the first one wherever a launch of it is given one of the fact's
/// buffers:
/// - What a first launch asks about buffers that no first launch writes, the rest asks too. The
///   first half asks it at the launch where the text has it, if a launch of the half is given one
///   of its buffers or if it names no buffer. No first launch writes one of these buffers, so it
///   holds at each of them as it holds there. A fact with buffers of which none is given to them is
///   no question to them.
/// - What a first launch asks about a buffer that a first launch writes has to be left by one in
///   front of it.
/// - What a first launch leaves is about a word that it writes, or is what it asked for itself.
///   Each other buffer of the fact it was given, or it asked for a fact that ties that buffer to
///   one that it was given.
/// - The rest gets such a fact if no first launch behind it writes over one of its buffers. Each
///   later launch asks for it that is given all of the fact's buffers. Where no later launch is
///   given all, those ask that are given all that the first ones made; where none is given all of
///   that either, those that are given a part of it. No launch asks that stands behind one that
///   writes a buffer of the fact. Behind the last launch that writes one the fact holds again.
/// - Of several first launches the last says again what the others left.
///
/// Whether a launch ran before another goes by what each launch waits for.
///
/// **Of several ranks that are alike** (`ranks`) the first `n` launches are as many of each, and
/// all this is asked and said of each rank by itself: it has its own buffers and waits for nobody
/// else. So each rank's last first launch leaves that rank's facts, and the last of them all leaves
/// its own rank's alone: a launch of a later unit may ask for any of them, a read in pieces only
/// for those of the last.
///
/// # Errors
/// The form of a contract of which this cannot be said.
pub fn cut(contract: ContractWire, n: usize) -> Result<(ContractWire, ContractWire), &'static str> {
    let many = ranks(&contract.events)?;
    if !n.is_multiple_of(many) {
        return Err("ranks that are alike have as many launches that run once a step each");
    }
    let (mut first, mut rest) = (vec![], vec![]);
    for rank in 0..many {
        let one = ContractWire {
            events: of_rank(&contract.events, rank, many),
            ..contract.clone()
        };
        let (a, b) = cut_one(one, n / many)?;
        first.push(a);
        rest.push(b);
    }
    let joined = |all: Vec<ContractWire>, of: ContractWire| ContractWire {
        events: by_launch(all.into_iter().map(|k| k.events)),
        ..of
    };
    let alone = ContractWire {
        inputs: vec![],
        body: vec![],
        outputs: vec![],
        ..contract.clone()
    };
    Ok((joined(first, alone), joined(rest, contract)))
}

/// [`cut`] of a contract of one rank.
fn cut_one(
    mut contract: ContractWire,
    n: usize,
) -> Result<(ContractWire, ContractWire), &'static str> {
    if n == 0 || contract.events.len() <= n {
        return Err(
            "a launch that runs once a step stands in front of a later launch of its contract",
        );
    }
    let mut first: Vec<EventWire> = contract.events.drain(..n).collect();
    let made: Vec<BufferIxWire> = first.iter().flat_map(|e| cells(&e.writes)).collect();
    let of_made = |f: &AssertWire| buffers_of(f).iter().any(|b| made.contains(b));
    let views = contract
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(contract.outputs.iter().map(|o| &o.view));
    let values: Vec<BufferIxWire> = views.flat_map(|v| cells(std::slice::from_ref(v))).collect();
    if values.iter().any(|b| made.contains(b)) {
        return Err("a launch that runs once a step writes no value of the graph");
    }
    // What one leaves and the next writes over goes by their order, and so does what all of them
    // leave.
    if (1..n).any(|n| ran_before(&first, n).contains(&false)) {
        return Err(
            "the launches that run once a step wait for each other, each for all in front of it",
        );
    }
    // One of the first that is not counted would run again in every unit.
    let next = &contract.events[0];
    if !touches(next, &values) {
        return Err("the launch behind those that run once a step touches no value of the graph: it is one of them");
    }
    for e in &mut contract.events {
        e.preds.retain(|p| *p >= n as u64);
        e.preds.iter_mut().for_each(|p| *p -= n as u64);
    }
    for fact in first
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(|f| !of_made(f))
    {
        let asked = &mut contract.events[0].int_pre;
        if !asked.contains(fact) {
            asked.push(fact.clone());
        }
    }
    // Whether what launch `m` of the first ones left still holds where launch `n` begins.
    let holds = |first: &[EventWire], fact: &AssertWire, m: usize, n: usize| {
        !first[m + 1..n].iter().any(|e| writes(e, &buffers_of(fact)))
    };
    for (n, e) in first.iter().enumerate() {
        for fact in e.int_pre.iter().filter(|f| of_made(f)) {
            if !(0..n).any(|m| first[m].int_post.contains(fact) && holds(&first, fact, m, n)) {
                return Err("a first launch asks of a buffer that a first launch writes what none before it left");
            }
        }
    }
    // A contract says before its first launch what a later one alone needs too: that is no question
    // to the first ones.
    let theirs: Vec<BufferIxWire> = first.iter().flat_map(given_to).collect();
    for e in &mut first {
        e.int_pre.retain(|f| {
            let of = buffers_of(f);
            of.is_empty() || of.iter().any(|b| theirs.contains(b))
        });
        // That two lists of words have no number in common may stay: the plan verifier asks it of
        // this half as of any unit. A stored value may not: the half has no value of the graph.
        if e.int_pre
            .iter()
            .any(|f| matches!(f, AssertWire::Stores { .. }))
        {
            return Err("a launch that runs once a step asks for no stored value");
        }
    }
    if first.iter().any(|e| e.int_post.is_empty()) {
        return Err("a launch that runs once a step leaves a fact: nothing else of it is known to the units behind it");
    }
    for e in &first {
        for fact in &e.int_post {
            if !sum(fact)
                || !of_made(fact)
                || !writes(e, &buffers_of(fact)) && !e.int_pre.contains(fact)
            {
                return Err("a fact of `once!` is about a word that its launch writes");
            }
            // Of a buffer that it was not given a launch knows what it asked, and nothing else:
            // else a fact could be said that no launch made true. What it asked has to tie that
            // buffer to one that it is given: that the buffer's words are in range says nothing of
            // its own work.
            let mine: Vec<_> = given_to(e).collect();
            let tied = |of: &Vec<BufferIxWire>| of.iter().any(|b| mine.contains(b));
            let known: Vec<_> = mine
                .iter()
                .copied()
                .chain(e.int_pre.iter().map(buffers_of).filter(tied).flatten())
                .collect();
            if buffers_of(fact).iter().any(|b| !known.contains(b)) {
                return Err("a fact of `once!` names a buffer that its launch is not given, and asks nothing that ties it to one that it is");
            }
        }
    }
    // A fact that a first launch behind writes over is between those two alone, and stays where it
    // was said.
    let mut left: Vec<AssertWire> = vec![];
    for (m, e) in first.iter().enumerate() {
        for fact in &e.int_post {
            if holds(&first, fact, m, first.len()) && !left.contains(fact) {
                left.push(fact.clone());
            }
        }
    }
    // The buffers of which the rest asks something.
    let mut said: Vec<BufferIxWire> = vec![];
    for fact in &left {
        let words = buffers_of(fact);
        for (n, e) in contract
            .events
            .iter()
            .enumerate()
            .filter(|(_, e)| touches(e, &words))
        {
            let mut beside = contract.events[..n]
                .iter()
                .zip(ran_before(&contract.events, n))
                .filter(|(_, ran)| !ran);
            if beside.any(|(b, _)| touches(b, &words) && (writes(b, &words) || writes(e, &words))) {
                return Err("a later launch writes over a fact of `once!` beside one that reads it, and neither waits for the other");
            }
        }
        // Who asks for the fact: the launches that are given all of its buffers. A list's fact may
        // name the tables that it was made from, which no later launch is given: then those that
        // are given all that was made. Two lists may each go to a launch of its own: then each
        // launch that is given a part, and together they have to be given all.
        let whole = contract.events.iter().any(|e| given(e, &words));
        let asks: Vec<_> = words
            .iter()
            .copied()
            .filter(|b| whole || made.contains(b))
            .collect();
        let by_one = contract.events.iter().any(|e| given(e, &asks));
        let first_writer = contract.events.iter().position(|e| writes(e, &words));
        let last = contract.events.iter().rposition(|e| writes(e, &words));
        let before = first_writer.map_or(contract.events.len(), |n| n + 1);
        let askers: Vec<usize> = (0..before)
            .filter(|n| {
                let e = &contract.events[*n];
                if by_one {
                    given(e, &asks)
                } else {
                    touches(e, &asks)
                }
            })
            .collect();
        let has: Vec<_> = askers
            .iter()
            .flat_map(|n| given_to(&contract.events[*n]))
            .collect();
        let asked = !askers.is_empty() && asks.iter().all(|b| has.contains(b));
        for n in askers.into_iter().filter(|_| asked) {
            let e = &mut contract.events[n];
            if !e.int_pre.contains(fact) {
                e.int_pre.push(fact.clone());
            }
        }
        if asked {
            said.extend(&words);
        } else if last.is_some() {
            return Err(
                "a later launch writes over a fact of `once!` that no later launch asks for",
            );
        } else if !first.iter().any(|e| e.int_pre.contains(fact)) {
            // One of the first launches may ask what another left, and no later one.
            return Err(
                "no later launch is given every buffer that a fact of `once!` is about and a first launch made",
            );
        }
        if let Some(e) = last
            .and_then(|n| contract.events.get_mut(n))
            .filter(|e| !e.int_post.contains(fact))
        {
            e.int_post.push(fact.clone());
        }
    }
    // Else nothing would ask of such a buffer whether a unit in between wrote over it. That one of
    // the first launches asked is no answer: it does not run again.
    if made
        .iter()
        .any(|b| !said.contains(b) && contract.events.iter().any(|e| given(e, &[*b])))
    {
        return Err("a later launch is given a buffer that the first one writes, and `once!` says nothing of it");
    }
    // A plan carries to a later unit what the last launch of a unit leaves, so of several first
    // ones the last asks for what the others left, and leaves it again: none after them wrote over
    // it.
    if let Some(end) = first.last_mut() {
        for fact in left {
            // Its own it says already, and it cannot ask for them.
            if end.int_post.contains(&fact) {
                continue;
            }
            if !end.int_pre.contains(&fact) {
                end.int_pre.push(fact.clone());
            }
            end.int_post.push(fact);
        }
    }
    // The items are the rows of the step in both: a kernel test asks a contract at the fewest and
    // at the most of them.
    let items = contract.items.clone();
    Ok((
        ContractWire {
            events: first,
            items,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        },
        contract,
    ))
}

/// [`cut`], where the first `n` launches write scratch of their contract alone, as `scratch` says
/// of a buffer; and the buffers that they write. They are scratch no more: they hold something from
/// one unit to the next.
///
/// # Errors
/// As [`cut`], and a first launch that writes something else than scratch.
pub fn cut_scratch(
    contract: ContractWire,
    n: usize,
    scratch: impl Fn(BufferIxWire) -> bool,
) -> Result<(ContractWire, ContractWire, Vec<BufferIxWire>), &'static str> {
    let (first, rest) = cut(contract, n)?;
    let made: Vec<BufferIxWire> = first.events.iter().flat_map(|e| cells(&e.writes)).collect();
    if made.iter().any(|b| !scratch(*b)) {
        return Err("a launch that runs once a step writes scratch of its contract alone");
    }
    Ok((first, rest, made))
}
