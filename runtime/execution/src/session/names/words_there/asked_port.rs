//! **The pin and the member count of a port of the unit as it was asked** (`lemma_asked_port`), by
//! the kind of the port: closed blocks, the positions from before the record, every position up to
//! the batch token, or a group.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// `lemma_port_held`, for the unit as it was asked and the tables that its port reads.
pub(super) proof fn lemma_asked_port(
    dx: DeploymentData,
    (r, kn): (Run, (nat, int)),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    (u, p, ks, e, there): (int, int, (ContractData, BindingData), int, CellTables),
    (w, i): (int, int),
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        rows_read(dx, r, kn.1, s, bt),
        bt.wf(),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= u < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[u].events.len(),
        x.memory == entry(r.invocations[kn.1].units[u]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, u),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, u).binding,
        0 <= w < bt.requests@.len(),
        0 <= i < bt.requests@[w].count,
        range_key(x.binding.item_group, x.binding.item_index, 0),
        0 <= first_token_index(bt.den(), w) + i - first_token(x.binding) < x.items(),
        ({
            let q = r.invocations[kn.1].plan as int;
            let un = dx.plans@[q].units@[u];
            let kd = dx.contracts@[un.contract.0 as int];
            &&& un.contract.0 < dx.contracts@.len()
            &&& 0 <= p < un.binding.inputs@.len() == kd.inputs@.len()
            &&& x.contract.inputs[p] == kd.inputs@[p].den() && x.binding.inputs[p]
                == un.binding.inputs@[p].den()
            &&& x.binding.item_index == un.binding.item_index.den() && x.binding.item_group
                == un.binding.item_group.den()
            &&& own_pin(kd, un.binding, p)
            &&& 0 <= e < s.table_places.cells@.len() && unit_said(dx, q, u, ks) && from_first_token(
                ks.1,
            ) && port_reads(
                dx,
                q,
                s.table_places.requests_param,
                ks.0,
                ks.1,
                p,
                (s.table_places.cells@[e].at, there),
            ) && tables_before(dx, q, s.table_places.cells@[e].at, there, u) && counts_own_alike(
                kd,
                ks.0,
                p,
            ) && cut_over(kd, un.binding, p, there)
        }),
    ensures
        pin_at(
            x,
            p,
            first_token_index(bt.den(), w) + i - first_token(x.binding),
            w,
            bt.den()[w].chain.len() - bt.den()[w].count + i + 1,
        ),
{
    let q = r.invocations[kn.1].plan as int;
    let bd = dx.plans@[q].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    bt.lemma_batch();
    let t = s.table_places.cells@[e].at;
    let (c, item) = (first_token(x.binding), first_token_index(bt.den(), w) + i);
    lemma_port_moved(dx, q, u, ks, p);
    assert(p < ks.0.inputs@.len()) by {
        reveal(port_moved);
    }
    reveal(port_reads);
    let (port, pin, index) = (
        ks.0.inputs@[p].den(),
        ks.1.inputs@[p].pin->Some_0.den(),
        ks.1.inputs@[p].index.den(),
    );
    lemma_pinned(pin);
    assert(port.pin == pinned(pin));
    lemma_tables_there(dx, r, kn, s, bt, u, (e, there));
    lemma_pin_range(dx, r, kn.1, s, bt, pin, t);
    assert(bt.requests@.len() <= there.requests) by {
        reveal(cells_match);
    }
    assert(bt.den()[w].chain.len() == bt.requests@[w].old + bt.requests@[w].count) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(bt.requests@[w].wf());
    }
    // A port with the older blocks alone has no facts of a count: its pin is proved by the tables.
    if !stored_port(ks.0, p) && by_blocks(index) {
        let f = lemma_blocks_form(
            dx,
            q,
            s.table_places.requests_param,
            (ks.0, ks.1, p),
            (t, there),
        );
        lemma_asked_blocks(dx, (r, kn), (s.made.pages[e], bt), x, (u, p, ks), (there, f), (w, i));
    }
    lemma_asked_back(x, (kd, bd), ks, (p, c), (s.made.pages[e], bt), (w, i), there);
    assert(pin_at(x, p, item - c, w, bt.den()[w].chain.len() - bt.den()[w].count + i + 1));
}

/// `lemma_asked_port`, from what the tables say: by the kind of the port that was asked. Of one
/// that reads a value kept once a block, those that the record closes too, its pin and its count
/// are given (`lemma_asked_blocks`).
proof fn lemma_asked_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    (p, c): (int, int),
    by: (BatchPages, Batch),
    at: (int, int),
    there: CellTables,
)
    requires
        port_moved(kb, ks, p, c) && own_pin(kb.0, kb.1, p) && own_pin(ks.0, ks.1, p),
        counts_own_alike(kb.0, ks.0, p) && cut_over(kb.0, kb.1, p, there),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        by.1.wf() && cells_match(x.memory, x.args, by.0, by.1, there),
        0 <= at.0 < by.1.requests@.len() && 0 <= at.1 < by.1.requests@[at.0].count,
        ({
            let (port, pin, index) = (
                ks.0.inputs@[p].den(),
                ks.1.inputs@[p].pin->Some_0.den(),
                ks.1.inputs@[p].index.den(),
            );
            let item = first_token_index(by.1.den(), at.0) + at.1;
            &&& pin_form(pin, there) && by.1.requests@.len() <= pin_count(x.args, pin)
                <= there.requests
            &&& if stored_port(ks.0, p) {
                true
            } else if by_blocks(index) {
                pinned_at(x.memory, x.args, pin, item) == Some(at.0) && member_count(
                    x.memory,
                    x.args,
                    port,
                    item,
                ) == members_of(index, by.1.requests@[at.0].old + at.1 + 1)
            } else {
                ends_at_token(port.members, index, there) || group_form(port.members, index)
            }
        }),
    ensures
        pin_at(
            x,
            p,
            first_token_index(by.1.den(), at.0) + at.1 - c,
            at.0,
            by.1.requests@[at.0].old + at.1 + 1,
        ),
{
    let index = ks.1.inputs@[p].index.den();
    let (item, n) = (
        first_token_index(by.1.den(), at.0) + at.1,
        by.1.requests@[at.0].old + at.1 + 1,
    );
    if stored_port(ks.0, p) {
        let pin = ks.1.inputs@[p].pin->Some_0.den();
        lemma_batch_pin(x.memory, x.args, by, there, pin, at);
        lemma_stored_back(x, kb, ks, p, c, (item, at.0, n), there);
    } else if by_blocks(index) {
        assert(!from_token_word(index));
        lemma_port_back(x, kb, ks, p, c, (item, at.0, n));
    } else if !group_form(ks.0.inputs@[p].members.den(), index) {
        lemma_text_back(x, kb, ks, (p, c), by, at, there);
    } else {
        lemma_group_back(x, kb, ks, p, c);
    }
}

/// `lemma_port_back`, for a port with the positions from before the record: its pin alone.
proof fn lemma_stored_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
    at: (int, int, int),
    there: CellTables,
)
    requires
        port_moved(kb, ks, p, c) && own_pin(kb.0, kb.1, p) && own_pin(ks.0, ks.1, p),
        counts_own_alike(kb.0, ks.0, p),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        stored_port(ks.0, p) && cut_over(kb.0, kb.1, p, there),
        pinned_at(x.memory, x.args, ks.1.inputs@[p].pin->Some_0.den(), at.0) == Some(at.1),
    ensures
        pin_at(x, p, at.0 - c, at.1, at.2),
{
    assert(ks.0.inputs@[p].den().view == ks.0.inputs@[p].view.den());
    assert(x.contract.inputs[p].view == kb.0.inputs@[p].view.den());
    lemma_before_form(x.binding.inputs[p].index, there);
    lemma_port_back(x, kb, ks, p, c, at);
}

/// `lemma_port_back`, for a port with every position of its request up to the batch token or before
/// it: its pin and its count are those of batch token `at.1` of batched request `at.0`.
proof fn lemma_text_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    (p, c): (int, int),
    by: (BatchPages, Batch),
    at: (int, int),
    there: CellTables,
)
    requires
        port_moved(kb, ks, p, c) && own_pin(kb.0, kb.1, p) && own_pin(ks.0, ks.1, p),
        counts_own_alike(kb.0, ks.0, p) && !stored_port(ks.0, p),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        by.1.wf() && cells_match(x.memory, x.args, by.0, by.1, there),
        0 <= at.0 < by.1.requests@.len() && 0 <= at.1 < by.1.requests@[at.0].count,
        ({
            let (port, pin, index) = (
                ks.0.inputs@[p].den(),
                ks.1.inputs@[p].pin->Some_0.den(),
                ks.1.inputs@[p].index.den(),
            );
            &&& pin_form(pin, there) && by.1.requests@.len() <= pin_count(x.args, pin)
                <= there.requests
            &&& ends_at_token(port.members, index, there) && !by_blocks(index)
        }),
    ensures
        pin_at(
            x,
            p,
            first_token_index(by.1.den(), at.0) + at.1 - c,
            at.0,
            by.1.requests@[at.0].old + at.1 + 1,
        ),
{
    let (port, pin, index) = (
        ks.0.inputs@[p].den(),
        ks.1.inputs@[p].pin->Some_0.den(),
        ks.1.inputs@[p].index.den(),
    );
    lemma_pinned(pin);
    assert(port.pin == pinned(pin));
    lemma_pin_of_batch_token(x.memory, x.args, by, there, port, index, at);
    let item = first_token_index(by.1.den(), at.0) + at.1;
    lemma_port_back(x, kb, ks, p, c, (item, at.0, by.1.requests@[at.0].old + at.1 + 1));
}

/// A port that the asked unit counts by a group is one of a group.
proof fn lemma_group_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
)
    requires
        port_moved(kb, ks, p, c),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        group_form(ks.0.inputs@[p].members.den(), ks.1.inputs@[p].index.den()),
    ensures
        of_group(x, p),
{
    reveal(port_moved);
    let a = kb.1.inputs@[p].index.den();
    if ks.1.inputs@[p].index.den() != a {
        lemma_moved_index(x.memory, x.args, a, c, 0);
    }
}

} // verus!
