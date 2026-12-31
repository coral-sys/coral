//! **The numbers that a plan's facts ask of a batch**, read once at verified startup
//! ([`read_plan_asks`]). No proof depends on a good choice: a number that is too high leaves the
//! fact without a law, which refuses the plan, and one that is too low asks more of the batch.
use super::*;

verus! {

/// A number that is meant to be below every number in a plan's facts.
const LOW: i64 = -0x4000_0000_0000_0000;

/// The smaller of the two numbers, or `b` if there is no other.
fn less(a: Option<i64>, b: i64) -> (r: Option<i64>) {
    match a {
        Some(a) if a <= b => Some(a),
        _ => Some(b),
    }
}

/// The constant in a fact's inequality.
fn number_of(a: &AssertData) -> (r: i64) {
    match a {
        AssertData::AllHold { conclusion, .. } => conclusion.linear.constant,
        _ => 0,
    }
}

/// The least number among the facts that have the form of `l`; `None`: no fact has it.
pub(super) fn asked(u: &BlockUploads<'_>, l: Option<&IndexedLaw>, g: Option<&GuardedLaw>) -> (r:
    Option<i64>)
    requires
        u.wf(),
{
    let mut least: Option<i64> = None;
    let mut x: usize = 0;
    while x < u.list.len()
        invariant
            u.wf(),
        decreases u.list@.len() - x,
    {
        let up = &u.list[x];
        if up.like.is_none() {
            proof {
                reveal(uploads_ordered);
                reveal(super::super::super::record_uploads::upload_fits);
                assert(super::super::super::record_uploads::upload_fits(
                    u.contracts@,
                    u.list@[x as int],
                ));
            }
            let facts = &u.contracts[up.contract].events[0].int_post;
            let mut i: usize = 0;
            while i < facts.len()
                decreases facts@.len() - i,
            {
                let f = &facts[i];
                let of_line = match l {
                    Some(l) => is_fact(f, l, up),
                    None => false,
                };
                let of_guarded = match g {
                    Some(g) => is_guarded(f, g, up),
                    None => false,
                };
                if of_line || of_guarded {
                    least = less(least, number_of(f));
                }
                i += 1;
            }
        }
        x += 1;
    }
    least
}

/// A fact's number as a count: 0 if it is not a `u32`, and the largest count if no fact asks one.
fn count_of(c: Option<i64>) -> (r: u32) {
    match c {
        Some(c) if 0 <= c && c <= u32::MAX as i64 => c as u32,
        Some(_) => 0,
        None => u32::MAX,
    }
}

/// What the facts of store `w` ask, and which parameter counts its pages.
fn cell_asks(w: &CellsWritePlan, names: &ParamNames, params: usize, u: &BlockUploads<'_>) -> (k:
    CellPlan)
    requires
        u.wf(),
    ensures
        k.w == *w && k.names == *names && k.params == params,
{
    let mut k = CellPlan {
        w: *w,
        names: *names,
        params,
        pool: u64::MAX,
        most_steps: 0,
        most_len: 0,
        one_step: false,
    };
    let live = names.batched_requests < params as u64;
    let (mut steps, mut len): (Option<i64>, Option<i64>) = (None, None);
    if w.requests < u32::MAX {
        steps = asked(u, Some(&request_law(&k, RequestLaw::Steps, false)), None);
        len = asked(u, Some(&request_law(&k, RequestLaw::Longest, false)), None);
        if live {
            if let Some(c) = asked(u, Some(&request_law(&k, RequestLaw::Steps, true)), None) {
                steps = less(steps, c);
            }
            if let Some(c) = asked(u, Some(&request_law(&k, RequestLaw::Longest, true)), None) {
                len = less(len, c);
            }
        }
    }
    let mut p: u64 = 0;
    while p < params as u64 && names.steps < params as u64
        invariant
            u.wf(),
            k.w == *w && k.names == *names && k.params == params,
            p <= params,
        decreases params - p,
    {
        let of = CellPlan { pool: p, ..k };
        if asked(u, Some(&cell_most_law(&of, false)), None).is_some() {
            k.pool = p;
            break;
        }
        p += 1;
    }
    if names.steps < params as u64 && w.requests < u32::MAX {
        let one = CellPlan { one_step: true, ..k };
        k.one_step = asked(u, Some(&one_law(&one, true)), None).is_some() || asked(
            u,
            Some(&one_law(&one, false)),
            None,
        ).is_some();
    }
    k.most_steps = count_of(steps);
    k.most_len = count_of(len);
    k
}

/// What the facts ask of element `elem` of a leaf; `None`: they ask nothing.
fn value_ask(p: &LeafPlan<'_>, elem: usize, u: &BlockUploads<'_>) -> (r: Option<ElemBound>)
    requires
        u.wf(),
{
    // The bounds of a law that every fact of this form follows from.
    let any = ElemBound { elem, lo: -LOW, hi: LOW };
    let (mut hi, mut low): (Option<i64>, Option<i64>) = (None, None);
    let ls = leaf_laws(p, any);
    if ls.len() == 2 {
        hi = asked(u, Some(&ls[0]), None);
        low = asked(u, Some(&ls[1]), None);
    }
    let gs = leaf_laws_if(p, any);
    if gs.len() == 2 {
        hi = asked(u, None, Some(&gs[0]));
        low = asked(u, None, Some(&gs[1]));
    }
    // What the facts ask of every row that the leaf has room for. The rows that are not in use have
    // 0.

    let ls = class_laws(p, ElemBound { elem, lo: 0, hi: 0 });
    if ls.len() == 2 {
        if let Some(c) = asked(u, Some(&ls[0]), None) {
            hi = less(hi, c);
        }
        if let Some(c) = asked(u, Some(&ls[1]), None) {
            low = less(low, c);
        }
    }
    if hi.is_none() && low.is_none() {
        return None;
    }
    let lo = match low {
        Some(c) => 0i64.checked_sub(c).unwrap_or(i64::MAX),
        None => i64::MIN,
    };
    let hi = hi.unwrap_or(i64::MAX);
    Some(ElemBound { elem, lo, hi })
}

/// What the facts ask of the values of leaf `i`.
fn leaf_asks(
    w: &PlanBlockWriter,
    i: usize,
    names: &ParamNames,
    params: usize,
    u: &BlockUploads<'_>,
) -> (r: Vec<ValueAsk>)
    requires
        u.wf() && i < w.leaves_plan@.len(),
    ensures
        forall|j: int| 0 <= j < r@.len() ==> (#[trigger] r@[j]).leaf == i,
{
    let s = &w.leaves_plan[i];
    let mut r: Vec<ValueAsk> = Vec::new();
    // A value with more elements than `FEW` can have millions, so no law is looked for. A fact
    // about such a value is evaluated on each block, like any other that no law gives.
    if s.elem_count > FEW {
        return r;
    }
    let mut elem: usize = 0;
    while elem < s.elem_count
        invariant
            u.wf() && i < w.leaves_plan@.len(),
            *s == w.leaves_plan@[i as int],
            forall|j: int| 0 <= j < r@.len() ==> (#[trigger] r@[j]).leaf == i,
        decreases s.elem_count - elem,
    {
        if let Some(at) = value_ask(&LeafPlan { s, names: *names, params, feed: None }, elem, u) {
            r.push(ValueAsk { leaf: i, fed: false, at });
        }
        if w.feed_plan.is_some() && !s.picked_only {
            if let Some(at) = value_ask(
                &LeafPlan { s, names: *names, params, feed: w.feed_plan },
                elem,
                u,
            ) {
                r.push(ValueAsk { leaf: i, fed: true, at });
            }
        }
        elem += 1;
    }
    r
}

/// The most outputs that the GPU keeps, by the facts of the feed table.
fn kept_asked(f: &FeedPlan, u: &BlockUploads<'_>) -> (kept: u32)
    requires
        u.wf(),
{
    let gs = feed_laws_if(&FeedPlan { kept: 0, ..*f });
    if gs.len() < 2 {
        return u32::MAX;
    }
    // The second law is `kept - 1` less the entry.

    match asked(u, None, Some(&gs[1])) {
        Some(c) => match c.checked_add(1) {
            Some(n) => count_of(Some(n)),
            None => u32::MAX,
        },
        None => u32::MAX,
    }
}

/// What the facts ask of the store of units that `w` writes; `None` if no parameter counts its
/// batched requests.
fn unit_ask(w: &StateWritePlan, t: &InvocationPlaces, params: usize, u: &BlockUploads<'_>) -> (r:
    Option<StatePlan>)
    requires
        u.wf(),
    ensures
        r matches Some(k) ==> k.w == *w,
{
    if w.store >= t.recurrent_states.len() {
        return None;
    }
    let Some(at) = &t.recurrent_states[w.store] else { return None };
    if at.live >= params as u64 {
        return None;
    }
    let mut k = StatePlan {
        w: *w,
        params,
        live: at.live,
        most: 0,
        had: w.keeps != 1,
        still: false,
    };
    let ls = state_laws(&k);
    // The second law bounds the units that are read from above, the fourth the ones that are
    // written.
    let mut most: Option<i64> = None;
    if ls.len() > 3 {
        most = asked(u, Some(&ls[1]), None);
        if let Some(c) = asked(u, Some(&ls[3]), None) {
            most = less(most, c);
        }
    }
    k.most = count_of(most);
    if w.keeps == 1 {
        // The facts of a plan for steps of running requests alone, in place, ask for both. The law
        // of the first is `has - 1`. A fact that asks less is only the bound of the whole table.
        let of = StatePlan { had: true, still: true, ..k };
        proof {
            lemma_mul_basics(w.requests as int);
        }
        k.had = match had_law(&of) {
            Some(l) => matches!(asked(u, Some(&l), None), Some(c) if c < 0),
            None => false,
        };
        // One table for the unit that is read and the one that is written already says that the two
        // are one.
        k.still = w.in_one_table() || asked(u, Some(&still_law(&of, true)), None).is_some()
            || asked(u, Some(&still_law(&of, false)), None).is_some();
    }
    Some(k)
}

/// Whether a fact asks that each batched request runs a step.
fn runs_asked(w: &PlanBlockWriter, names: &ParamNames, params: usize, u: &BlockUploads<'_>) -> (r:
    bool)
    requires
        u.wf(),
{
    if names.steps >= params as u64 || names.batched_requests >= params as u64 {
        return false;
    }
    let mut i: usize = 0;
    while i < w.states_plan.len()
        invariant
            u.wf() && names.steps < params && names.batched_requests < params,
        decreases w.states_plan@.len() - i,
    {
        let c = &w.states_plan[i];
        if let (Some((at, kind)), true) = (c.starts_at, c.requests < u32::MAX) {
            let k = StartsPlan {
                at: StartsAt { at, kind, requests: c.requests },
                names: *names,
                params,
                all_run: true,
                short: None,
            };
            if asked(u, Some(&start_law(&k, StartLaw::Runs, true)), None).is_some() {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// What the facts ask of a store that is read through a window. `None`: the store lists all its
/// pages, or no parameter counts the record. Its facts are then no laws.
fn window_ask(w: &WindowWritePlan, cells: &[CellPlan], u: &BlockUploads<'_>) -> (r: Option<
    WindowPlan,
>)
    requires
        u.wf(),
    ensures
        r matches Some(p) ==> p.w == *w && plan_ok(p) && w.store < cells@.len() && p.k
            == cells@[w.store as int],
{
    if w.store >= cells.len() {
        return None;
    }
    let k = cells[w.store];
    let first = k.w.first_at?;
    if k.w.requests == u32::MAX || k.names.steps >= k.params as u64 || k.names.batched_requests
        >= k.params as u64 {
        return None;
    }
    let p = WindowPlan { k, first, w: *w, most_first: 0, most_listed: 0, most_low: 0 };
    let most_first = count_of(
        asked(u, None, Some(&request_window_law(&p, WindowRequestLaw::FirstMost))),
    );
    let mut listed = asked(u, None, Some(&request_window_law(&p, WindowRequestLaw::Room)));
    if let Some(c) = asked(u, None, Some(&listed_law(&p, true))) {
        listed = less(listed, c);
    }
    let most_listed = count_of(listed);
    let most_low = count_of(asked(u, None, Some(&low_law(&p, true))));
    Some(WindowPlan { most_first, most_listed, most_low, ..p })
}

/// What verified startup knows of store of units `i`, in which a batched request may leave a
/// mid-prompt state. `of`: what it knows of the units. `None`: the numbers are too large, or the
/// store has no table of cuts or no starts of its own.
fn way_ask(w: &PlanBlockWriter, i: usize, of: StatePlan, steps: u64) -> (r: Option<
    IntermediateStateAsk,
>)
    requires
        i < w.states_plan@.len() && of.w == w.states_plan@[i as int],
    ensures
        r matches Some(x) ==> way_asked(*w, x),
{
    let c = &w.states_plan[i];
    let (cut, (at, kind)) = (c.cut_at?, c.starts_at?);
    let x = IntermediateStateAsk {
        at: i,
        of: IntermediateStatePlan {
            of,
            starts: StartsAt { at, kind, requests: c.requests },
            cut,
            steps,
        },
    };
    if way_fits(&x.of) {
        Some(x)
    } else {
        None
    }
}

/// A copy of the list `a`.
fn copy_nodes(a: &[NodeIx]) -> (r: Vec<NodeIx>)
    ensures
        r@ == a@,
{
    let mut r: Vec<NodeIx> = Vec::with_capacity(a.len());
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() && r@ == a@.take(i as int),
        decreases a@.len() - i,
    {
        r.push(NodeIx(a[i].0));
        i += 1;
        assert(r@ =~= a@.take(i as int));
    }
    assert(a@.take(i as int) =~= a@);
    r
}

/// What the plan's facts ask of the stores of states: of those with one place for each batched
/// request, of those with a place for each step, of those with a mid-prompt state, and how many
/// steps a batched request has at most.
fn state_asks(
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    names: &ParamNames,
    params: usize,
    u: &BlockUploads<'_>,
) -> (r: (Vec<UnitAsk>, Vec<ManyAsk>, Vec<IntermediateStateAsk>, Option<u32>))
    requires
        u.wf(),
    ensures
        forall|j: int|
            0 <= j < r.0@.len() ==> (#[trigger] r.0@[j]).at < w.states_plan@.len() && r.0@[j].of.w
                == w.states_plan@[r.0@[j].at as int],
        forall|j: int|
            0 <= j < r.1@.len() ==> {
                let x = #[trigger] r.1@[j];
                x.at < w.states_plan@.len() && x.of.of.w == w.states_plan@[x.at as int]
                    && states_start(w.states_plan@[x.at as int], x.of.starts)
            },
        forall|j: int| 0 <= j < r.2@.len() ==> #[trigger] way_asked(*w, r.2@[j]),
{
    let mut units: Vec<UnitAsk> = Vec::new();
    let mut many: Vec<ManyAsk> = Vec::new();
    let mut ways: Vec<IntermediateStateAsk> = Vec::new();
    let mut short: Option<u32> = None;
    let mut i: usize = 0;
    while i < w.states_plan.len()
        invariant
            u.wf() && i <= w.states_plan@.len(),
            forall|j: int|
                0 <= j < units@.len() ==> (#[trigger] units@[j]).at < w.states_plan@.len()
                    && units@[j].of.w == w.states_plan@[units@[j].at as int],
            forall|j: int|
                0 <= j < many@.len() ==> {
                    let x = #[trigger] many@[j];
                    x.at < w.states_plan@.len() && x.of.of.w == w.states_plan@[x.at as int]
                        && states_start(w.states_plan@[x.at as int], x.of.starts)
                },
            forall|j: int| 0 <= j < ways@.len() ==> #[trigger] way_asked(*w, ways@[j]),
        decreases w.states_plan@.len() - i,
    {
        let c = &w.states_plan[i];
        if let Some(of) = unit_ask(c, t, params, u) {
            if c.cut_at.is_some() {
                if let Some(x) = way_ask(w, i, of, names.steps) {
                    ways.push(x);
                }
            } else if c.keeps == 1 {
                units.push(UnitAsk { at: i, of });
            } else if let Some((at, kind)) = c.starts_at {
                let mut plan = ManyPlan {
                    of,
                    starts: StartsAt { at, kind, requests: c.requests },
                    pieces: false,
                };
                if let Some(l) = law_of_pieces(&plan) {
                    plan.pieces = asked(u, None, Some(&l)).is_some();
                }
                if plan.pieces {
                    // A new prompt has no state before it, and a piece may have any number of
                    // steps.
                    plan.of.had = false;
                } else {
                    short =
                    Some(
                        match short {
                            Some(m) if m < c.keeps => m,
                            _ => c.keeps,
                        },
                    );
                }
                many.push(ManyAsk { at: i, of: plan });
            }
        }
        i += 1;
    }
    (units, many, ways, short)
}

/// **What the plan's facts ask of a batch**, read once at verified startup. `params`: how many
/// parameters the plan has. `tied`: the leaves that hold positions by the rule's promise.
pub fn read_plan_asks(
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    names: &ParamNames,
    params: usize,
    u: &BlockUploads<'_>,
    tied: &[NodeIx],
) -> (k: PlanAsks)
    requires
        u.wf(),
    ensures
        asks_fit(k, *w) && k.names == *names && k.params == params && k.tied@ == tied@,
{
    let mut cells: Vec<CellPlan> = Vec::new();
    let mut e: usize = 0;
    while e < w.cells_plans.len()
        invariant
            u.wf() && e == cells@.len() <= w.cells_plans@.len(),
            forall|x: int| 0 <= x < e ==> (#[trigger] cells@[x]).w == w.cells_plans@[x],
        decreases w.cells_plans@.len() - e,
    {
        cells.push(cell_asks(&w.cells_plans[e], names, params, u));
        e += 1;
    }
    #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
    let picks = match &w.picks_plan {
        Some(p) => Some(PickPlan { w: *p, names: *names, params }),
        None => None,
    };
    #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
    let feed = match &w.feed_plan {
        Some(f) => {
            let f = FeedPlan { w: *f, names: *names, params, kept: 0 };
            Some(FeedPlan { kept: kept_asked(&f, u), ..f })
        },
        None => None,
    };
    let mut values: Vec<ValueAsk> = Vec::new();
    let mut i: usize = 0;
    while i < w.leaves_plan.len()
        invariant
            u.wf() && i <= w.leaves_plan@.len(),
            forall|j: int|
                0 <= j < values@.len() ==> (#[trigger] values@[j]).leaf < w.leaves_plan@.len(),
        decreases w.leaves_plan@.len() - i,
    {
        let ghost was = values@;
        let mut more = leaf_asks(w, i, names, params, u);
        let ghost added = more@;
        values.append(&mut more);
        assert forall|j: int| 0 <= j < values@.len() implies (#[trigger] values@[j]).leaf
            < w.leaves_plan@.len() by {
            if j < was.len() {
                assert(values@[j] == was[j]);
            } else {
                assert(values@[j] == added[j - was.len()]);
            }
        }
        i += 1;
    }
    let (units, many, ways, short) = state_asks(w, t, names, params, u);
    let mut windows: Vec<WindowAsk> = Vec::new();
    let mut i: usize = 0;
    while i < w.windows_plan.len()
        invariant
            u.wf() && i <= w.windows_plan@.len(),
            forall|j: int|
                0 <= j < windows@.len() ==> {
                    let x = #[trigger] windows@[j];
                    &&& x.at < w.windows_plan@.len() && x.of.w == w.windows_plan@[x.at as int]
                        && plan_ok(x.of)
                    &&& x.of.w.store < cells@.len() && x.of.k == cells@[x.of.w.store as int]
                },
        decreases w.windows_plan@.len() - i,
    {
        if let Some(of) = window_ask(&w.windows_plan[i], cells.as_slice(), u) {
            windows.push(WindowAsk { at: i, of });
        }
        i += 1;
    }
    let places = places_asked(w, cells.as_slice(), u, tied);
    let k = PlanAsks {
        names: *names,
        params,
        cells,
        picks,
        feed,
        values,
        units,
        windows,
        many,
        ways,
        all_run: runs_asked(w, names, params, u),
        short,
        tied: copy_nodes(tied),
        places,
    };
    proof {
        reveal(asks_fit);
        assert forall|i: int| 0 <= i < k.places@.len() implies #[trigger] place_asked(k, *w, i) by {
            assert(place_right(k.places@[i], *w, k.cells@, tied@));
        }
    }
    k
}

} // verus!
