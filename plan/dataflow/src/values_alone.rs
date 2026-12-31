//! **The two names of a row at a unit that reads each row alone, over a graph that reads whole
//! groups.**
//!
//! A model that computes some positions as a group, such as the places of a picture, has plans for
//! records in which every row is alone in its group. Their attention reads up to the row's own
//! position, as where the graph reads each step (`coral-plan-units`' `read_alone`), and no port
//! names a row by its place. So the last member of a row is the last step of its group, and that
//! this is the row's own step is not said by the names rule: a record could name an earlier place
//! of the group at the row.
//!
//! It holds all the same, by the values of the pages. The row's own step is one of the row's
//! members, since a window with the group holds the reader. It stands at none of the positions
//! before:
//!
//! - not at one that an earlier record wrote: there the page's value is an entry fact's, and no
//!   unit of the record computes a value that an entry fact names
//!   (`execution::plan_verifier::entry_fresh`), while the row's own value is computed by this
//!   record, at some unit that has every row for an item (`makes_rows`);
//! - not at one of an earlier row of this record: row by row, the step at that position is that
//!   row's own, and two rows of a unit are two steps.
//!
//! So it is the last member, and the link is the one of a read that ends at the row
//! (`own_name::served_link`). The check asks for the parts of that: the read's form, its older
//! rows' piece from an entry fact, and the unit that computes the value for each row.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::own_name::*;
use crate::place_link::entry_word;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::reach_values::*;
use crate::values_index::*;
use crate::values_pieces::*;
use crate::values_in_window::*;
use crate::values_src::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_proof::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_check::SameStepKvReadData;
use crate::same_step_kv_read_check::{
    affine_one_word_data, affine_three_words_data, check_same_fact, constant_data,
    one_coordinate_data, port_read_view_data,
};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
use coral_plan_units::bind_graph::node_at;
use coral_plan_units::bindings::node_eq;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::*;
use coral_plan_units::window_read_check::find_window_read;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::WindowReadForm;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The window holds the reader's whole group and the steps before the reader that it reaches.
// verus-lint: allow(no-new-open-spec): two equations over a window
pub open spec fn from_own_group(w: DepWindow) -> bool {
    w.lo == 0 && w.pick is Group
}

/// The unit's items are named `(-2, t)`, and argument `at.2` of body node `at.1` reads port `at.0`
/// over such a window.
#[verifier::opaque]
pub open spec fn reads_row_alone(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    at: (int, int, int),
) -> bool {
    let (p, bi, a) = at;
    &&& b.item_group == const_term(-2) && b.item_index == dim_term(0)
    &&& 0 <= p < k.inputs.len() && b.inputs[p].group == dim_term(3)
    &&& 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && k.body[bi].args[a]
        == Operand::Input(p as nat)
    &&& from_own_group(ns[b.body_nodes[bi]].inputs[a].window)
}

/// Unit `at.0` of plan `q` computes node `n` at its body node `at.1`, for the items `items`, each
/// named `(-2, t)`.
#[verifier::opaque]
pub open spec fn makes_rows(
    d: Deployment,
    q: nat,
    at: (int, int),
    n: GraphNodeId,
    items: Affine,
) -> bool {
    let (k, b) = (contract_of(d, q, at.0), plan_unit(d, q, at.0).binding);
    &&& 0 <= at.0 < d.plans[q as int].units.len() && 0 <= at.1 < k.body.len() && b.body_nodes[at.1]
        == n
    &&& b.item_group == const_term(-2) && b.item_index == dim_term(0) && k.items == items
}

/// `len[s] - T[s+1] + T[s] - 1 - j`: position `j` of request `s`, coordinates 1 and 3, was there
/// before the record.
// verus-lint: allow(no-new-open-spec): names one term
pub open spec fn old_places(x: ReadForm) -> Affine {
    Affine {
        linear: dims_lin(-1, seq![(-1, 1)]),
        words: seq![
            (1int, table(x.lens, 0, 3)),
            (-1int, table(x.r.b, 1, 3)),
            (1int, table(x.r.b, 0, 3)),
        ],
    }
}

/// `T[r] >= 0` for the first `n` requests: no row of a request is below 0.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn starts_from_zero(x: ReadForm) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![lin_c(x.r.n)],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(0), words: seq![(1int, table(x.r.b, 0, 0))] },
    }
}

/// **The link holds where each row is read alone, whole.** `at`: the plan and the unit. `y`: the
/// port, and the body node and argument that read it. `by`: the unit and body node that compute the
/// value.
proof fn lemma_alone_whole(
    d: Deployment,
    at: (nat, int),
    x: ReadForm,
    y: (int, int, int),
    by: (int, int),
    kf: (ContractData, FrameData),
)
    requires
        reaching_defs_int_ok(d),
        0 <= at.1 < d.plans[at.0 as int].units.len(),
        contract_of(d, at.0, at.1) == kf.0.den() && kf.0.events@.len() > 0
            && d.plans[at.0 as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@) && x.ends is None && x.port(
            kf.0.den().inputs[y.0],
            kf.0.den().items,
        ),
        x.e >= 1 && has_fact(entry_facts(kf.0.events@), starts_from_zero(x)),
        reads_row_alone(optimized_graph(d).nodes, kf.0.den(), plan_unit(d, at.0, at.1).binding, y),
        plan_unit(d, at.0, at.1).binding.inputs[y.0].index == dim_term(1) && plan_unit(
            d,
            at.0,
            at.1,
        ).binding.inputs[y.0].pin == kf.0.den().inputs[y.0].pin,
        entry_piece_found(
            d,
            at.0,
            at.1,
            restrict(
                MemAssert::Stores {
                    view: kf.0.den().inputs[y.0].view,
                    target: plan_unit(d, at.0, at.1).binding.inputs[y.0],
                },
                old_places(x),
            ),
        ),
        makes_rows(
            d,
            at.0,
            by,
            plan_unit(d, at.0, at.1).binding.inputs[y.0].node,
            kf.0.den().items,
        ),
    ensures
        links_ok(d, at.0, at.1, served_link(x)),
{
    crate::values_alone_proof::lemma_whole(d, at, x, y, by, kf);
}

/// **The link holds where each row is read alone, through a window.** `c`: the read by position,
/// and the words that only the read by member loads.
proof fn lemma_alone_slid(
    d: Deployment,
    at: (nat, int),
    x: WindowReadForm,
    y: (int, int, int),
    by: (int, int),
    kf: (ContractData, FrameData),
    c: (WindowedKvRead, TargetName),
)
    requires
        reaching_defs_int_ok(d),
        0 <= at.1 < d.plans[at.0 as int].units.len(),
        contract_of(d, at.0, at.1) == kf.0.den() && kf.0.events@.len() > 0
            && d.plans[at.0 as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@) && x.port(
            kf.0.den().inputs[y.0],
            plan_unit(d, at.0, at.1).binding.inputs[y.0],
            kf.0.den().items,
        ),
        reads_row_alone(optimized_graph(d).nodes, kf.0.den(), plan_unit(d, at.0, at.1).binding, y),
        x.f.e >= 1 && has_fact(entry_facts(kf.0.events@), starts_from_zero(x.f)),
        forall|i: int|
            0 <= i < 3 ==> has_fact(entry_facts(kf.0.events@), #[trigger] c.0.facts()[i]),
        forall|args: Args| #[trigger] params_in(args, kf.1.params@) ==> c.0.args_ok(args),
        c.0.kv.positions_per_stored_row == 1 && c.0.kv.readable_row_counts is None
            && kf.0.den().inputs[y.0].view == window_read_view(c.0.kv, c.0.tables, c.0.window),
        window_names_match(c.0.tables.low, plan_unit(d, at.0, at.1).binding.inputs[y.0], c.1),
        entry_piece_found(d, at.0, at.1, c.0.by_position(c.1, false)),
        makes_rows(
            d,
            at.0,
            by,
            plan_unit(d, at.0, at.1).binding.inputs[y.0].node,
            kf.0.den().items,
        ),
    ensures
        links_ok(d, at.0, at.1, served_link(x.f)),
{
    crate::values_alone_proof::lemma_window(d, at, x, y, by, kf, c);
}

// ---------------------------------------------------------------- The check
/// An argument of a body node that is port `p`, over a window that holds the reader's group.
fn group_arg(ns: &NodesData, k: &ContractData, b: &BindingData, p: usize, steps: &mut u64) -> (r:
    Option<(usize, usize)>)
    ensures
        r matches Some((bi, a)) ==> bi < k.den().body.len() && a
            < k.den().body[bi as int].args.len() && k.den().body[bi as int].args[a as int]
            == Operand::Input(p as nat) && from_own_group(
            ns.den()[b.den().body_nodes[bi as int]].inputs[a as int].window,
        ),
{
    proof {
        reveal(ContractData::den);
    }
    let mut bi: usize = 0;
    // No invariant: each return proves its facts from the operation it stands at.
    while bi < k.body.len() && bi < b.body_nodes.len()
        decreases k.body@.len() - bi,
    {
        if let Some(n) = node_at(ns, &b.body_nodes[bi]) {
            let args = &k.body[bi].args;
            let mut a: usize = 0;
            while a < args.len() && a < n.inputs.len()
                invariant
                    bi < k.body@.len() && bi < b.body_nodes@.len(),
                    args == &k.body@[bi as int].args,
                    n.den() == ns.den()[b.body_nodes@[bi as int].den()],
                decreases args@.len() - a,
            {
                proof {
                    reveal(ContractData::den);
                }
                *steps = steps.saturating_add(1);
                if n.inputs[a].lo == 0 && matches!(n.inputs[a].pick, PickData::Group)
                    && matches!(args[a], OperandData::Input(x) if x == p as u64) {
                    assert(k.den().body[bi as int] == k.body@[bi as int].den());
                    assert(k.den().body[bi as int].args[a as int] == args@[a as int].den());
                    assert(n.den().inputs[a as int] == n.inputs@[a as int].den());
                    assert(b.den().body_nodes[bi as int] == b.body_nodes@[bi as int].den());
                    return Some((bi, a));
                }
                a += 1;
            }
        }
        bi += 1;
    }
    None
}

/// The last unit of the plan that computes node `n` for the items `items`, and at which body node.
fn makes_rows_x(
    d: &DeploymentData,
    q: usize,
    n: &NodeIdData,
    items: &AffineData,
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        r matches Some((u, bi)) ==> makes_rows(
            d.den(),
            q as nat,
            (u as int, bi as int),
            n.den(),
            items.den(),
        ),
{
    let mut u: usize = d.plans[q].units.len();
    while u > 0
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            u <= d.plans@[q as int].units@.len(),
        decreases u,
    {
        u -= 1;
        *steps = steps.saturating_add(1);
        let (k, b) = (contract_at(d, q, u), &d.plans[q].units[u].binding);
        let mut bi: usize = 0;
        while bi < b.body_nodes.len() && bi < k.body.len()
            invariant
                q < d.plans@.len(),
                contracts_named(*d, q as int),
                u < d.plans@[q as int].units@.len(),
                *k == unit_contract(*d, q as int, u as int) && *b
                    == d.plans@[q as int].units@[u as int].binding,
            decreases k.body@.len() - bi,
        {
            if node_eq(&b.body_nodes[bi], n) && const_is(&b.item_group, -2) && dim_is(
                &b.item_index,
                0,
            ) && affine_eq(&k.items, items) {
                proof {
                    lemma_unit_den(*d, q as nat, u as int);
                    assert(k.den().body.len() == k.body@.len() && k.den().items == k.items.den())
                        by {
                        reveal(ContractData::den);
                    }
                    assert(b.den().body_nodes[bi as int] == b.body_nodes@[bi as int].den());
                    reveal(makes_rows);
                }
                return Some((u, bi));
            }
            bi += 1;
        }
    }
    None
}

/// `old_places` as data.
fn old_places_data(x: &PagedReadData) -> (r: AffineData)
    requires
        x.b.at < i64::MAX,
    ensures
        r.den() == old_places(x.form()),
{
    let r = affine_three_words_data(
        one_coordinate_data(-1, -1, 1),
        (1, entry_word(x.lens, 0, 3)),
        (-1, entry_word(x.b, 1, 3)),
        (1, entry_word(x.b, 0, 3)),
    );
    proof {
        assert(r.den().linear.terms =~= old_places(x.form()).linear.terms);
        assert(r.den().linear.stride_terms =~= old_places(x.form()).linear.stride_terms);
        assert(r.den().words =~= old_places(x.form()).words);
    }
    r
}

/// The fact is among `pre`.
fn fact_there(pre: &Vec<AssertData>, want: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> has_fact(pre@, want.den()),
{
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if check_same_fact(&pre[i], want) {
            proof {
                reveal(has_fact);
                assert(pre@[i as int].den() == want.den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `starts_from_zero` as data.
fn starts_from_zero_data(x: &PagedReadData) -> (r: AssertData)
    ensures
        r.den() == starts_from_zero(x.form()),
{
    let r = build_fact_over_one_coordinate(
        constant_data(x.n),
        affine_one_word_data(constant_data(0), 1, entry_word(x.b, 0, 0)),
    );
    proof {
        let want = starts_from_zero(x.form());
        assert(r.den()->AllHold_bounds =~= want->AllHold_bounds);
        assert(r.den()->AllHold_guards =~= want->AllHold_guards);
        assert(r.den()->AllHold_conclusion.words =~= want->AllHold_conclusion.words);
    }
    r
}

/// A port that may read each row alone, with what the check found of it.
struct AloneAt<'a> {
    /// The port.
    p: usize,
    /// The body node and the argument that read it.
    own: (usize, usize),
    /// The unit and the body node that compute its value for every row.
    made: (usize, usize),
    /// Where the plan's hint cuts the read: the positions that were there before the record.
    cut: &'a AffineData,
    /// The hint's piece for those.
    old: &'a PieceData,
}

impl<'a> AloneAt<'a> {
    /// The port, the body node and the argument.
    spec fn reads(self) -> (int, int, int) {
        (self.p as int, self.own.0 as int, self.own.1 as int)
    }

    /// The unit and the body node that compute the value.
    spec fn makes(self) -> (int, int) {
        (self.made.0 as int, self.made.1 as int)
    }

    /// It is so at unit `c` of plan `q`.
    #[verifier::opaque]
    spec fn at_unit(
        self,
        d: DeploymentData,
        ns: IMap<GraphNodeId, GraphNode>,
        q: int,
        c: int,
    ) -> bool {
        let (k, b) = (unit_contract(d, q, c), d.plans@[q].units@[c].binding);
        &&& self.p < k.inputs@.len() && self.p < b.inputs@.len() && k.events@.len() > 0
            && self.old.src is Entry
        &&& reads_row_alone(ns, k.den(), b.den(), self.reads())
        &&& makes_rows(
            d.den(),
            q as nat,
            self.makes(),
            b.inputs@[self.p as int].node.den(),
            k.items.den(),
        )
    }
}

/// The port reads each row alone, whole: the link of such a read, from the piece of its older rows.
#[allow(clippy::redundant_pattern_matching, reason = "the proof reads the match")]
fn check_whole_alone(
    d: &DeploymentData,
    rd: &ReadAt,
    z: &AloneAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len() && rd.c < d.plans@[rd.q as int].units@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
        z.at_unit(*d, rd.ns.den(), rd.q as int, rd.c as int),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    let (q, c, p) = (rd.q, rd.c, z.p);
    proof {
        reveal(AloneAt::at_unit);
    }
    let (k, b, f) = (contract_at(d, q, c), &d.plans[q].units[c].binding, &d.plans[q].frame);
    let (v, t) = (&k.inputs[p].view, &b.inputs[p]);
    let x = match find_read(&k.inputs[p], &k.items, &k.events[0].int_pre, &f.params, steps) {
        Ok(x) => x,
        Err(_) => return false,
    };
    if x.ends.is_some() || x.b.at == i64::MAX || !check_names_own(k, b, p) || !link_is(l, &x)
        || !affine_eq(z.cut, &old_places_data(&x)) {
        return false;
    }
    // Without an element the read has no point, and its older rows would say nothing.

    if x.e < 1 || !fact_there(&k.events[0].int_pre, &starts_from_zero_data(&x), steps) {
        return false;
    }
    let cut = slice_view(v, Some(z.cut));
    if let Err(_) = check_piece(d, rd, (&cut, t), z.old, 0, wix, steps) {
        return false;
    }
    proof {
        lemma_unit_den(*d, q as nat, c as int);
        lemma_restrict(*v, *t, *z.cut, cut);
        reveal(stores_den);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den() && k.den().items
            == k.items.den()) by {
            reveal(ContractData::den);
        }
        assert(b.den().inputs[p as int] == t.den());
        if reaching_defs_int_ok(d.den()) {
            reveal(links_ready);
            lemma_alone_whole(
                d.den(),
                (q as nat, c as int),
                x.form(),
                z.reads(),
                z.makes(),
                (*k, *f),
            );
        }
    }
    true
}

/// The same through a window.
#[allow(clippy::redundant_pattern_matching, reason = "the proof reads the match")]
fn check_slid_alone(
    d: &DeploymentData,
    rd: &ReadAt,
    z: &AloneAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len() && rd.c < d.plans@[rd.q as int].units@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
        z.at_unit(*d, rd.ns.den(), rd.q as int, rd.c as int),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    let (q, c, p) = (rd.q, rd.c, z.p);
    proof {
        reveal(AloneAt::at_unit);
    }
    let (k, b, f) = (contract_at(d, q, c), &d.plans[q].units[c].binding, &d.plans[q].frame);
    let (v, t, pre) = (&k.inputs[p].view, &b.inputs[p], &k.events[0].int_pre);
    let (y, n, longest) = match find_window_read(&k.inputs[p], t, &k.items, pre, &f.params, steps) {
        Ok(y) => y,
        Err(_) => return false,
    };
    let whole = PagedReadData {
        b: y.b,
        lens: y.lens,
        s: y.s,
        token_count_param: y.token_count_param,
        pp: y.pp,
        l: longest,
        e: y.e,
        c: y.c,
        n,
        ends: None,
    };
    if !link_is(l, &whole) {
        return false;
    }
    let (kv, ws, window, most) = match read_data_of_window(v, t, pre) {
        Some(kv) => kv,
        None => return false,
    };
    let (vx, tx) = (port_read_view_data(&kv), build_position_target(t));
    if kv.positions_per_stored_row != 1 || kv.readable_row_counts.is_some() || !view_eq(
        v,
        &window_read_view_data(&kv, &ws, window),
    ) || !check_window_names(&ws.low, t, &tx) || !affine_eq(z.cut, &old_length_cut_data(&kv)) {
        return false;
    }
    if y.e < 1 || !fact_there(pre, &starts_from_zero_data(&whole), steps) {
        return false;
    }
    // The read by position goes as far as the lengths, as `check_window_read_pieces` asks it.

    let (low, length, listed) = (
        window_start_fact_data(&kv, &ws.low),
        request_length_fact_data(&kv, most),
        listed_positions_fact_data(&kv, &ws.listed),
    );
    if !check_window_args(&kv, most, &f.params) || !fact_there(pre, &low, steps) || !fact_there(
        pre,
        &length,
        steps,
    ) || !fact_there(pre, &listed, steps) {
        return false;
    }
    let cut = slice_view(&vx, Some(z.cut));
    if let Err(_) = check_piece(d, rd, (&cut, &tx), z.old, 0, wix, steps) {
        return false;
    }
    proof {
        let sc = WindowedKvRead {
            kv: kv.den(),
            tables: ws,
            window: window as int,
            request_capacity: most as int,
        };
        lemma_unit_den(*d, q as nat, c as int);
        lemma_restrict(vx, tx, *z.cut, cut);
        reveal(stores_den);
        reveal(SameStepKvReadData::den);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den() && k.den().items
            == k.items.den()) by {
            reveal(ContractData::den);
        }
        assert(b.den().inputs[p as int] == t.den());
        let s = y.form(n as int, longest as int);
        assert(whole.form() == s.f);
        assert forall|i: int| 0 <= i < 3 implies has_fact(
            entry_facts(k.events@),
            #[trigger] sc.facts()[i],
        ) by {
            assert(sc.facts()[0] == low.den() && sc.facts()[1] == length.den() && sc.facts()[2]
                == listed.den());
        }
        if reaching_defs_int_ok(d.den()) {
            reveal(links_ready);
            lemma_alone_slid(
                d.den(),
                (q as nat, c as int),
                s,
                z.reads(),
                z.makes(),
                (*k, *f),
                (sc, tx.den()),
            );
        }
    }
    true
}

/// **The check of a name link before a unit that reads each row alone**, sound (`links_ok`): unit
/// `c` reads a group's input of the graph up to the row's own position, whole or through a window,
/// and `l` is that read's link.
pub(crate) fn check_link_alone(
    d: &DeploymentData,
    rd: &ReadAt,
    c: usize,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len() && c < d.plans@[rd.q as int].units@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, c as int, l.den()),
{
    let q = rd.q;
    let (k, b) = (contract_at(d, q, c), &d.plans[q].units[c].binding);
    if k.events.is_empty() || !const_is(&b.item_group, -2) || !dim_is(&b.item_index, 0) {
        return false;
    }
    let mut p: usize = 0;
    while p < k.inputs.len() && p < b.inputs.len()
        invariant
            q == rd.q && q < d.plans@.len() && c < d.plans@[q as int].units@.len(),
            contracts_named(*d, q as int),
            links_ready(*d, *rd.ns),
            spans_ok(*d, q as int, *rd.spans),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
            *k == unit_contract(*d, q as int, c as int) && *b
                == d.plans@[q as int].units@[c as int].binding,
            k.events@.len() > 0 && b.item_group.den() == const_term(-2) && b.item_index.den()
                == dim_term(0),
        decreases k.inputs@.len() - p,
    {
        let t = &b.inputs[p];
        if t.pin.is_some() && dim_is(&t.group, 3) {
            if let (Some(own), Some((gs, ps))) = (
                group_arg(rd.ns, k, b, p, steps),
                find_pieces(&d.plans[q].hints, (Some(c), p), steps),
            ) {
                if gs.len() == 1 && ps.len() == 2 && matches!(ps[0].src, ValSrcData::Entry(_)) {
                    let g = &gs[0];
                    if let Some(made) = makes_rows_x(d, q, &t.node, &k.items, steps) {
                        let at = ReadAt { q, c, at: (Some(c), p), ns: rd.ns, spans: rd.spans };
                        assert(reads_row_alone(
                            rd.ns.den(),
                            k.den(),
                            b.den(),
                            (p as int, own.0 as int, own.1 as int),
                        )) by {
                            assert(k.den().inputs.len() == k.inputs@.len()) by {
                                reveal(ContractData::den);
                            }
                            assert(b.den().inputs[p as int] == t.den());
                            reveal(reads_row_alone);
                        }
                        let z = AloneAt { p, own, made, cut: g, old: &ps[0] };
                        assert(z.at_unit(*d, rd.ns.den(), q as int, c as int)) by {
                            reveal(AloneAt::at_unit);
                        }
                        let shown = if t.index.words.is_empty() {
                            check_whole_alone(d, &at, &z, l, wix, steps)
                        } else {
                            check_slid_alone(d, &at, &z, l, wix, steps)
                        };
                        if shown {
                            return true;
                        }
                    }
                }
            }
        }
        p += 1;
    }
    false
}

} // verus!
