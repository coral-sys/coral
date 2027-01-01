//! A finished contract as the plain data that the catalogs and a start take ([`contract_back`]):
//! proved to change nothing, by the relations of `coral_plan_verifier::from_wire`, whose
//! `contract_of` goes the other way.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_verifier::from_wire::*;
use coral_plan_verifier::model_wire::*;
use coral_spec::model::value::WordKindData;
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// A list, item by item: `one` turns an item into one that `same` relates to it.
fn list_back<A, B, F: Fn(B) -> A>(m: Vec<B>, one: F, same: Ghost<spec_fn(A, B) -> bool>) -> (w: Vec<
    A,
>)
    requires
        forall|b: B| #[trigger] one.requires((b,)),
        forall|a: A, b: B| #[trigger] one.ensures((b,), a) ==> same@(a, b),
    ensures
        same_list(w@, m@, same@),
{
    let mut w: Vec<A> = Vec::with_capacity(m.len());
    for b in it: m
        invariant
            it.seq() == m@,
            forall|b: B| #[trigger] one.requires((b,)),
            forall|a: A, b: B| #[trigger] one.ensures((b,), a) ==> same@(a, b),
            w@.len() == it.index@,
            forall|i: int| 0 <= i < w@.len() ==> same@(#[trigger] w@[i], #[trigger] m@[i]),
    {
        w.push(one(b));
    }
    proof {
        reveal(same_list);
    }
    w
}

fn buffer_ix_back(m: BufferIx) -> (w: BufferIxWire)
    ensures
        same_buffer_ix(w, m),
{
    reveal(same_buffer_ix);
    BufferIxWire(m.0)
}

fn param_ix_back(m: ParamIx) -> (w: ParamIxWire)
    ensures
        same_param_ix(w, m),
{
    reveal(same_param_ix);
    ParamIxWire(m.0)
}

fn var_back(m: VarData) -> (w: VarWire)
    ensures
        same_var(w, m),
{
    reveal(same_var);
    match m {
        VarData::Dim(n) => VarWire::Dim(n),
        VarData::Param(p) => VarWire::Param(param_ix_back(p)),
        VarData::ItemDiv(n) => VarWire::ItemDiv(n),
        VarData::ItemMod(n) => VarWire::ItemMod(n),
    }
}

fn term_back(m: (i64, VarData)) -> (w: (i64, VarWire))
    ensures
        same_term(w, m),
{
    reveal(same_term);
    (m.0, var_back(m.1))
}

fn linear_back(m: LinearData) -> (w: LinearWire)
    ensures
        same_linear(w, m),
{
    reveal(same_linear);
    let LinearData { constant, terms, stride_terms } = m;
    LinearWire {
        constant,
        terms: list_back(
            terms,
            term_back,
            Ghost(|a: (i64, VarWire), b: (i64, VarData)| same_term(a, b)),
        ),
        stride_terms,
    }
}

fn word_kind_back(m: WordKindData) -> (w: WordKindWire)
    ensures
        same_word_kind(w, m),
{
    reveal(same_word_kind);
    match m {
        WordKindData::U8 => WordKindWire::U8,
        WordKindData::U32 => WordKindWire::U32,
        WordKindData::I32 => WordKindWire::I32,
        WordKindData::U64 => WordKindWire::U64,
        WordKindData::I64 => WordKindWire::I64,
    }
}

fn word_back(m: WordData) -> (w: WordWire)
    ensures
        same_word(w, m),
{
    reveal(same_word);
    let WordData { buffer, index, kind } = m;
    WordWire {
        buffer: buffer_ix_back(buffer),
        index: linear_back(index),
        kind: word_kind_back(kind),
    }
}

fn word_term_back(m: (i64, WordData)) -> (w: (i64, WordWire))
    ensures
        same_word_term(w, m),
{
    reveal(same_word_term);
    (m.0, word_back(m.1))
}

/// A sum of the plan as the catalogs have it.
pub fn affine_back(m: AffineData) -> (w: AffineWire)
    ensures
        same_affine(w, m),
{
    reveal(same_affine);
    let AffineData { linear, words } = m;
    AffineWire {
        linear: linear_back(linear),
        words: list_back(
            words,
            word_term_back,
            Ghost(|a: (i64, WordWire), b: (i64, WordData)| same_word_term(a, b)),
        ),
    }
}

fn cell_back(m: CellData) -> (w: CellWire)
    ensures
        same_cell(w, m),
{
    reveal(same_cell);
    let CellData { buffer, offset, width } = m;
    CellWire { buffer: buffer_ix_back(buffer), offset: affine_back(offset), width }
}

/// The same view as plain data.
pub fn view_back(m: ViewData) -> (w: ViewWire)
    ensures
        same_view(w, m),
{
    reveal(same_view);
    let ViewData { rank, bounds, guards, cells, write_units, codec, lane } = m;
    ViewWire {
        rank,
        bounds: list_back(
            bounds,
            linear_back,
            Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
        ),
        guards: list_back(
            guards,
            affine_back,
            Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
        ),
        cells: list_back(cells, cell_back, Ghost(|a: CellWire, b: CellData| same_cell(a, b))),
        write_units: list_back(
            write_units,
            cell_back,
            Ghost(|a: CellWire, b: CellData| same_cell(a, b)),
        ),
        codec,
        lane: linear_back(lane),
    }
}

fn pin_back(m: PinData) -> (w: PinWire)
    ensures
        same_pin(w, m),
{
    reveal(same_pin);
    let PinData { guards, count } = m;
    PinWire {
        guards: list_back(
            guards,
            affine_back,
            Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
        ),
        count: linear_back(count),
    }
}

fn family_back(m: FamilyData) -> (w: FamilyWire)
    ensures
        same_family(w, m),
{
    reveal(same_family);
    let FamilyData { rank, bounds, guards, value } = m;
    FamilyWire {
        rank,
        bounds: list_back(
            bounds,
            linear_back,
            Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
        ),
        guards: list_back(
            guards,
            affine_back,
            Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
        ),
        value: affine_back(value),
    }
}

/// The same optional pin.
fn pin_option_back(m: Option<PinData>) -> (w: Option<PinWire>)
    ensures
        same_option(w, m, |a: PinWire, b: PinData| same_pin(a, b)),
{
    reveal(same_option);
    match m {
        Some(p) => Some(pin_back(p)),
        None => None,
    }
}

fn assert_back(m: AssertData) -> (w: Option<AssertWire>)
    ensures
        w matches Some(w) ==> same_assert(w, m),
{
    reveal(same_assert);
    match m {
        AssertData::Stores { .. } => None,
        AssertData::AllHold { rank, bounds, guards, conclusion } => Some(
            AssertWire::AllHold {
                rank,
                bounds: list_back(
                    bounds,
                    linear_back,
                    Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
                ),
                guards: list_back(
                    guards,
                    affine_back,
                    Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
                ),
                conclusion: affine_back(conclusion),
            },
        ),
        AssertData::Distinct { rank, bounds, guards, value } => Some(
            AssertWire::Distinct {
                rank,
                bounds: list_back(
                    bounds,
                    linear_back,
                    Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
                ),
                guards: list_back(
                    guards,
                    affine_back,
                    Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
                ),
                value: affine_back(value),
            },
        ),
        AssertData::Apart { left, right } => Some(
            AssertWire::Apart { left: family_back(left), right: family_back(right) },
        ),
    }
}

/// The same facts; none where one of them is about a stored value, which no text says.
fn asserts_back(m: Vec<AssertData>) -> (w: Option<Vec<AssertWire>>)
    ensures
        w matches Some(w) ==> same_list(w@, m@, |a: AssertWire, b: AssertData| same_assert(a, b)),
{
    let mut w: Vec<AssertWire> = Vec::with_capacity(m.len());
    for b in it: m
        invariant
            it.seq() == m@,
            w@.len() == it.index@,
            forall|i: int| 0 <= i < w@.len() ==> same_assert(#[trigger] w@[i], #[trigger] m@[i]),
    {
        match assert_back(b) {
            Some(a) => w.push(a),
            None => return None,
        }
    }
    proof {
        reveal(same_list);
    }
    Some(w)
}

fn arg_back(m: ArgData) -> (w: ArgWire)
    ensures
        same_arg(w, m),
{
    reveal(same_arg);
    match m {
        ArgData::Ptr { buffer, offset } => ArgWire::Ptr {
            buffer: buffer_ix_back(buffer),
            offset: affine_back(offset),
        },
        ArgData::Scalar { value, width } => ArgWire::Scalar { value: affine_back(value), width },
        ArgData::Null => ArgWire::Null,
    }
}

fn launch_back(m: LaunchData) -> (w: LaunchWire)
    ensures
        same_launch(w, m),
{
    launch_with(m, None)
}

/// `n` is `m`, but for its digest, which is `d`.
pub closed spec fn with_digest(m: LaunchData, n: LaunchData, d: [u8; 32]) -> bool {
    n == (LaunchData { digest: n.digest, ..m }) && n.digest@ == d@
}

/// The same launch, with the digest `d`.
pub closed spec fn launch_digested(w: LaunchWire, m: LaunchData, d: [u8; 32]) -> bool {
    exists|n: LaunchData| #[trigger] same_launch(w, n) && with_digest(m, n, d)
}

/// `m` with the digest `own`, if one is given, in place of its own.
fn launch_with(m: LaunchData, own: Option<[u8; 32]>) -> (w: LaunchWire)
    ensures
        own is None ==> same_launch(w, m),
        own matches Some(d) ==> launch_digested(w, m, d),
{
    reveal(same_launch);
    let LaunchData { kernel, rank, device, digest, grid, block, peer, args, comm } = m;
    let ghost given = own;
    let digest = match own {
        Some(d) => slice_to_vec(array_as_slice(&d)),
        None => digest,
    };
    let ghost put = digest;
    let w = LaunchWire {
        kernel,
        rank,
        device,
        digest,
        grid: list_back(grid, affine_back, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        block: list_back(
            block,
            affine_back,
            Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
        ),
        peer,
        args: list_back(args, arg_back, Ghost(|a: ArgWire, b: ArgData| same_arg(a, b))),
        comm,
    };
    proof {
        if given is Some {
            let n = LaunchData { digest: put, ..m };
            assert(same_launch(w, n) && with_digest(m, n, given->0));
        }
    }
    w
}

fn own_items_back(m: OwnItemsData) -> (w: OwnItemsWire)
    ensures
        same_own_items(w, m),
{
    reveal(same_own_items);
    let OwnItemsData { last, every } = m;
    OwnItemsWire { last: affine_back(last), every }
}

fn operand_back(m: OperandData) -> (w: OperandWire)
    ensures
        same_operand(w, m),
{
    reveal(same_operand);
    match m {
        OperandData::Input(n) => OperandWire::Input(n),
        OperandData::Body(n) => OperandWire::Body(n),
        OperandData::Carry { init, body, cont } => OperandWire::Carry {
            init,
            body,
            cont: affine_back(cont),
        },
        OperandData::Extended { init, body, count, own } => OperandWire::Extended {
            init,
            body,
            count: affine_back(count),
            own: own_items_back(own),
        },
    }
}

fn port_back(m: PortData) -> (w: PortWire)
    ensures
        same_port(w, m),
{
    reveal(same_port);
    let PortData { view, members, zero, mirror, pin } = m;
    PortWire {
        view: view_back(view),
        members: affine_back(members),
        zero: list_back(zero, affine_back, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        mirror,
        pin: pin_option_back(pin),
    }
}

fn body_node_back(m: BodyNodeData) -> (w: BodyNodeWire)
    ensures
        same_body_node(w, m),
{
    reveal(same_body_node);
    let BodyNodeData { op, args, len } = m;
    BodyNodeWire {
        op,
        args: list_back(
            args,
            operand_back,
            Ghost(|a: OperandWire, b: OperandData| same_operand(a, b)),
        ),
        len: affine_back(len),
    }
}

fn output_back(m: OutputData) -> (w: OutputWire)
    ensures
        same_output(w, m),
{
    reveal(same_output);
    let OutputData { view, source, live, pin } = m;
    OutputWire {
        view: view_back(view),
        source: operand_back(source),
        live: list_back(live, affine_back, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        pin: pin_option_back(pin),
    }
}

fn event_back(m: EventData) -> (w: Option<EventWire>)
    ensures
        w matches Some(w) ==> same_event(w, m),
{
    reveal(same_event);
    let EventData { launches, preds, reads, writes, int_pre, int_post } = m;
    match (asserts_back(int_pre), asserts_back(int_post)) {
        (Some(int_pre), Some(int_post)) => Some(
            EventWire {
                launches: list_back(
                    launches,
                    launch_back,
                    Ghost(|a: LaunchWire, b: LaunchData| same_launch(a, b)),
                ),
                preds,
                reads: list_back(
                    reads,
                    view_back,
                    Ghost(|a: ViewWire, b: ViewData| same_view(a, b)),
                ),
                writes: list_back(
                    writes,
                    view_back,
                    Ghost(|a: ViewWire, b: ViewData| same_view(a, b)),
                ),
                int_pre,
                int_post,
            },
        ),
        _ => None,
    }
}

fn events_back(m: Vec<EventData>) -> (w: Option<Vec<EventWire>>)
    ensures
        w matches Some(w) ==> same_list(w@, m@, |a: EventWire, b: EventData| same_event(a, b)),
{
    let mut w: Vec<EventWire> = Vec::with_capacity(m.len());
    for b in it: m
        invariant
            it.seq() == m@,
            w@.len() == it.index@,
            forall|i: int| 0 <= i < w@.len() ==> same_event(#[trigger] w@[i], #[trigger] m@[i]),
    {
        match event_back(b) {
            Some(a) => w.push(a),
            None => return None,
        }
    }
    proof {
        reveal(same_list);
    }
    Some(w)
}

/// How many launches stand in the first `n` events.
pub closed spec fn launches_before(events: Seq<EventData>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        launches_before(events, n - 1) + events[n - 1].launches@.len()
    }
}

/// One event more has its launches more.
pub proof fn lemma_one_event_more(events: Seq<EventData>, n: int)
    ensures
        launches_before(events, 0) == 0,
        n >= 0 ==> launches_before(events, n + 1) == launches_before(events, n)
            + events[n].launches@.len(),
{
}

/// The same event (`same_event`), but that launch `i` of it has the digest number `from + i` of
/// `all`.
pub closed spec fn event_digested(
    w: EventWire,
    m: EventData,
    all: Seq<[u8; 32]>,
    from: int,
) -> bool {
    &&& w.launches@.len() == m.launches@.len()
    &&& forall|i: int|
        0 <= i < m.launches@.len() ==> launch_digested(
            #[trigger] w.launches@[i],
            m.launches@[i],
            all[from + i],
        )
    &&& w.preds@ == m.preds@
    &&& same_list(w.reads@, m.reads@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(w.writes@, m.writes@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(w.int_pre@, m.int_pre@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& same_list(w.int_post@, m.int_post@, |a: AssertWire, b: AssertData| same_assert(a, b))
}

/// **The same contract** (`same_contract`), but that each launch has the digest of `all` that
/// stands at its place, counted through the events; and there is one for each launch.
pub closed spec fn contract_digested(w: ContractWire, m: ContractData, all: Seq<[u8; 32]>) -> bool {
    &&& all.len() == launches_before(m.events@, m.events@.len() as int)
    &&& w.events@.len() == m.events@.len()
    &&& forall|e: int|
        0 <= e < m.events@.len() ==> event_digested(
            #[trigger] w.events@[e],
            m.events@[e],
            all,
            launches_before(m.events@, e),
        )
    &&& same_affine(w.items, m.items)
    &&& same_list(w.inputs@, m.inputs@, |a: PortWire, b: PortData| same_port(a, b))
    &&& same_list(w.body@, m.body@, |a: BodyNodeWire, b: BodyNodeData| same_body_node(a, b))
    &&& same_list(w.outputs@, m.outputs@, |a: OutputWire, b: OutputData| same_output(a, b))
}

fn event_with(m: EventData, all: &Vec<[u8; 32]>, from: usize) -> (w: Option<EventWire>)
    ensures
        w matches Some(w) ==> from + m.launches@.len() <= all@.len() && event_digested(
            w,
            m,
            all@,
            from as int,
        ),
{
    proof {
        reveal(same_event);
    }
    let EventData { launches, preds, reads, writes, int_pre, int_post } = m;
    let mut own: Vec<LaunchWire> = Vec::with_capacity(launches.len());
    for l in it: launches
        invariant
            it.seq() == launches@,
            own@.len() == it.index@,
            from + own@.len() <= all@.len() || own@.len() == 0,
            forall|i: int|
                0 <= i < own@.len() ==> launch_digested(
                    #[trigger] own@[i],
                    launches@[i],
                    all@[from + i],
                ),
    {
        let n = own.len();
        if from >= all.len() || n >= all.len() - from {
            return None;
        }
        let d = all[from + n];
        own.push(launch_with(l, Some(d)));
    }
    if from > all.len() {
        return None;
    }
    // The rest of the event, by the way back of any.

    let rest = event_back(
        EventData { launches: Vec::new(), preds, reads, writes, int_pre, int_post },
    )?;
    Some(EventWire { launches: own, ..rest })
}

/// **The contract `m` as plain data, with the digests `all`**, one for each launch in the order of
/// the events and of the launches in each (`contract_digested`). None where there is not one for
/// each, or a fact is about a stored value.
pub fn contract_with(m: ContractData, all: &Vec<[u8; 32]>) -> (w: Option<ContractWire>)
    ensures
        w matches Some(w) ==> contract_digested(w, m, all@),
{
    proof {
        reveal(same_contract);
    }
    let ContractData { events, items, inputs, body, outputs } = m;
    let mut own: Vec<EventWire> = Vec::with_capacity(events.len());
    let mut from: usize = 0;
    let most = all.len();
    for e in it: events
        invariant
            most == all@.len(),
            it.seq() == events@,
            own@.len() == it.index@,
            from == launches_before(events@, own@.len() as int) && from <= all@.len(),
            forall|i: int|
                0 <= i < own@.len() ==> event_digested(
                    #[trigger] own@[i],
                    events@[i],
                    all@,
                    launches_before(events@, i),
                ),
    {
        let many = e.launches.len();
        match event_with(e, all, from) {
            Some(w) => own.push(w),
            None => return None,
        }
        from += many;
    }
    if from != all.len() {
        return None;
    }
    let rest = contract_back(ContractData { events: Vec::new(), items, inputs, body, outputs })?;
    Some(ContractWire { events: own, ..rest })
}

/// **The contract `m` as plain data**, with nothing changed; none where a fact is about a stored
/// value.
pub fn contract_back(m: ContractData) -> (w: Option<ContractWire>)
    ensures
        w matches Some(w) ==> same_contract(w, m),
{
    reveal(same_contract);
    let ContractData { events, items, inputs, body, outputs } = m;
    match events_back(events) {
        Some(events) => Some(
            ContractWire {
                events,
                items: affine_back(items),
                inputs: list_back(
                    inputs,
                    port_back,
                    Ghost(|a: PortWire, b: PortData| same_port(a, b)),
                ),
                body: list_back(
                    body,
                    body_node_back,
                    Ghost(|a: BodyNodeWire, b: BodyNodeData| same_body_node(a, b)),
                ),
                outputs: list_back(
                    outputs,
                    output_back,
                    Ghost(|a: OutputWire, b: OutputData| same_output(a, b)),
                ),
            },
        ),
        None => None,
    }
}

} // verus!
