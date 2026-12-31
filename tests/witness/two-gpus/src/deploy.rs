//! **The two-GPU run as a deployment**: the thirty-five contracts, the load plan (the host cuts
//! each rank's slice and head slice, then a plain copy moves each to its rank) and the serving plan
//! (the client inputs' copies, two norms, two parts, the joint in-place all-reduce, the two logits
//! shares, the joint gather, the two permutes, the sampler, replicated on both ranks, the copy of
//! rank 0's tokens to the host's reading thread and its read there), with their sync edges and
//! their entry and exit assertions.
//!
//! The reference graph is any graph that `is_model` accepts, and the certificate is `full_cert`.
//! Each plan has a concrete argument frame, one allocation per buffer, so a run's `args_ok` places
//! every rank's buffers on that rank's device. The startup check on data is `seal.rs`'s
//! (`lemma_split_seal_data`).
#[cfg(verus_keep_ghost)]
use crate::block::{block_read, block_write, word_of};
use crate::copy::*;
use crate::full::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::terms::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use crate::uploads::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Contracts
/// Contract ids: the host's cuts of the two ranks' slices (0, 1), the norms (2, 3), the parts (4,
/// 5), the all-reduce (6), the host's head slice cuts (7, 8), the shares (9, 10), the gather (11),
/// the permutes (12, 13), the replicated sampler (14), the final norms (15, 16), the slice copies
/// (17, 18), the head slice copies (19, 20), the host's copies of a step's client inputs into each
/// rank's staging (21 to 26), each rank's copies of them to the device (27 to 32), the copy of rank
/// 0's tokens to the reading host thread (33) and that thread's read of them (34).
pub open spec fn c_upload(r: nat) -> ContractId {
    ContractId(r)
}

pub open spec fn c_norm(r: nat) -> ContractId {
    ContractId(2 + r)
}

pub open spec fn c_part(r: nat) -> ContractId {
    ContractId(4 + r)
}

pub open spec fn c_reduce() -> ContractId {
    ContractId(6)
}

pub open spec fn c_hupload(r: nat) -> ContractId {
    ContractId(7 + r)
}

pub open spec fn c_share(r: nat) -> ContractId {
    ContractId(9 + r)
}

pub open spec fn c_gather() -> ContractId {
    ContractId(11)
}

pub open spec fn c_permute(q: nat) -> ContractId {
    ContractId(12 + q)
}

pub open spec fn c_sample() -> ContractId {
    ContractId(14)
}

/// The final add + RMSNorm on rank `r`.
pub open spec fn c_fnorm(r: nat) -> ContractId {
    ContractId(15 + r)
}

/// The copies of rank `r`'s slice and head slice from the host to the rank (`uploads.rs`).
pub open spec fn c_wcopy(r: nat) -> ContractId {
    ContractId(17 + r)
}

pub open spec fn c_hcopy(r: nat) -> ContractId {
    ContractId(19 + r)
}

/// Client value `v` (0 the input row, 1 the sampler's words, 2 its position).
pub open spec fn client_of(v: nat) -> Client {
    if v == 0 {
        Client::Row
    } else if v == 1 {
        Client::Words
    } else {
        Client::Pos
    }
}

/// Value `v`'s way in (`ingress_copy.rs`); its views do not depend on the row length.
pub open spec fn feed_of(v: nat, codec: CodecId) -> Feed {
    feed(client_of(v), 0, sample_codecs(codec))
}

/// The host's copy of value `v` from the step's inbox into rank `r`'s staging, and rank `r`'s copy
/// of it to the device.
pub open spec fn c_inbox(v: nat, r: nat) -> ContractId {
    ContractId(21 + 2 * v + r)
}

pub open spec fn c_stage(v: nat, r: nat) -> ContractId {
    ContractId(27 + 2 * v + r)
}

/// The token readback: rank 0's GPU copies its token table to host buffer 86, one token an item,
/// after the sampler. The server reads every step's tokens there (`emission_read`); it is a launch
/// the engine runs for every step.
pub open spec fn c_readback() -> ContractId {
    ContractId(33)
}

/// The host's read of the tokens: the reading thread loads buffer 86 and stores nothing (the engine
/// sends what it loaded).
pub open spec fn c_read() -> ContractId {
    ContractId(34)
}

/// The host's token buffer, on the reading thread's row.
pub open spec fn b_readback() -> BufferId {
    BufferId(86)
}

/// The reading host thread: device 3, the machine's second host row.
pub open spec fn reader_id() -> DeviceId {
    DeviceId(3)
}

/// The tokens on the host's token buffer: the serving plan's last exit fact. They lie in the block
/// that the read loads.
pub open spec fn readback_view(codec: CodecId) -> View {
    table_view(b_readback(), 8, 1, sample_codecs(codec).long)
}

/// The read's contract: one launch of kernel 21 on the reading thread, no slots, no peer; it reads
/// the tokens and stores nothing; no item, no port, no body, no output.
pub open spec fn read_contract(codec: CodecId) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![launch(21, 0, 3)],
                preds: seq![],
                reads: seq![block_read(word_of(b_readback()))],
                writes: seq![],
                int_pre: seq![],
                int_post: seq![],
            },
        ],
        items: aff(lin(0, seq![]), seq![]),
        inputs: seq![],
        body: seq![],
        outputs: seq![],
    }
}

/// The read's binding: no node, no port. It has no item, so its key names nothing: position 0 of
/// batched request 0, the one key that a unit without items may have.
pub open spec fn read_binding() -> Binding {
    Binding {
        body_nodes: seq![],
        item_group: aff(lin(0, seq![]), seq![]),
        item_index: aff(lin(0, seq![]), seq![]),
        inputs: seq![],
        outputs: seq![],
    }
}

/// The readback's copy: kernel 20 on rank 0's GPU, with the host as its peer.
pub open spec fn readback_copy(codec: CodecId) -> Copy {
    Copy {
        launch: with_peer(
            copying(launch(20, 0, 0), b_token(0), b_readback(), lin(8, seq![])),
            reader_id(),
        ),
        items: param(p_b()),
        src: token_view(0, sample_codecs(codec)),
        dst: readback_view(codec),
        read: block_read(word_of(b_token(0))),
        write: block_write(word_of(b_readback())),
    }
}

/// The twelve client-input copies (ids 21 to 32).
pub open spec fn ingress_contract(k: nat, codec: CodecId) -> KernelContract {
    if k < 27 {
        inbox_contract(
            client_of(ingress_value((k - 21) as nat)),
            ingress_rank((k - 21) as nat),
            0,
            sample_codecs(codec),
        )
    } else {
        stage_contract(
            client_of(ingress_value((k - 27) as nat)),
            ingress_rank((k - 27) as nat),
            0,
            sample_codecs(codec),
        )
    }
}

/// Copy `j` (0 to 5) of a group copies value `j / 2` for rank `j % 2`, spelled out.
pub open spec fn ingress_value(j: nat) -> nat {
    if j < 2 {
        0
    } else if j < 4 {
        1
    } else {
        2
    }
}

pub open spec fn ingress_rank(j: nat) -> nat {
    if j == 0 || j == 2 || j == 4 {
        0
    } else {
        1
    }
}

/// The body's seven contracts.
pub open spec fn body_contract(k: nat, codec: CodecId) -> KernelContract {
    if k < 2 {
        local_contract(shard_local(w_shard(k), codec))
    } else if k < 4 {
        local_contract(norm_local((k - 2) as nat, codec))
    } else if k < 6 {
        local_contract(part_local((k - 4) as nat, codec))
    } else {
        reduce_contract(codec)
    }
}

/// The head's ten contracts (ids 7 to 16), then the four copies (ids 17 to 20).
pub open spec fn head_contract(k: nat, codec: CodecId) -> KernelContract {
    if k < 9 {
        local_contract(shard_local(hw_shard((k - 7) as nat), codec))
    } else if k < 11 {
        local_contract(share_local((k - 9) as nat, codec))
    } else if k == 11 {
        gather_contract(codec)
    } else if k < 14 {
        permute_contract((k - 12) as nat, codec)
    } else if k == 14 {
        sampler_contract(sample_codecs(codec))
    } else if k < 17 {
        local_contract(fnorm_local((k - 15) as nat, codec))
    } else if k < 19 {
        copy_contract(shard_copy(w_shard((k - 17) as nat), codec))
    } else {
        copy_contract(shard_copy(hw_shard((k - 19) as nat), codec))
    }
}

/// The thirty-five contracts. Opaque: `lemma_split_contracts` states them.
#[verifier::opaque]
pub open spec fn split_contracts(codec: CodecId) -> IMap<ContractId, KernelContract> {
    IMap::new(|c: ContractId| c.0 < 35, |c: ContractId| split_contract(c.0, codec))
}

/// Contract `k`: the body's seven, the head's and the weight copies' fourteen, the twelve
/// client-input copies, the readback, the host's read.
pub open spec fn split_contract(k: nat, codec: CodecId) -> KernelContract {
    if k < 7 {
        body_contract(k, codec)
    } else if k < 21 {
        head_contract(k, codec)
    } else if k < 33 {
        ingress_contract(k, codec)
    } else if k == 33 {
        copy_contract(readback_copy(codec))
    } else {
        read_contract(codec)
    }
}

/// Contract id `c`, one of the thirty-five, and its contract. A caller reads one id at a time and
/// does not take in all of them.
pub proof fn lemma_split_contract_at(codec: CodecId, c: ContractId)
    requires
        c.0 < 35,
    ensures
        split_contracts(codec).contains_key(c),
        split_contracts(codec)[c] == split_contract(c.0, codec),
{
    reveal(split_contracts);
}

/// Which ids are contracts (the contracts' texts are in `lemma_split_contracts`).
pub proof fn lemma_split_has(codec: CodecId)
    ensures
        forall|c: ContractId| #[trigger] split_contracts(codec).contains_key(c) <==> c.0 < 35,
{
    reveal(split_contracts);
}

pub proof fn lemma_split_contracts(codec: CodecId)
    ensures
        forall|c: ContractId| #[trigger] split_contracts(codec).contains_key(c) <==> c.0 < 35,
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_upload(r)] == local_contract(
                shard_local(w_shard(r), codec),
            ),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_norm(r)] == local_contract(
                norm_local(r, codec),
            ),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_part(r)] == local_contract(
                part_local(r, codec),
            ),
        split_contracts(codec)[c_reduce()] == reduce_contract(codec),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_hupload(r)] == local_contract(
                shard_local(hw_shard(r), codec),
            ),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_share(r)] == local_contract(
                share_local(r, codec),
            ),
        split_contracts(codec)[c_gather()] == gather_contract(codec),
        forall|q: nat|
            q < 2 ==> split_contracts(codec)[#[trigger] c_permute(q)] == permute_contract(q, codec),
        split_contracts(codec)[c_sample()] == sampler_contract(sample_codecs(codec)),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_fnorm(r)] == local_contract(
                fnorm_local(r, codec),
            ),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_wcopy(r)] == copy_contract(
                shard_copy(w_shard(r), codec),
            ),
        forall|r: nat|
            r < 2 ==> split_contracts(codec)[#[trigger] c_hcopy(r)] == copy_contract(
                shard_copy(hw_shard(r), codec),
            ),
        split_contracts(codec)[c_readback()] == copy_contract(readback_copy(codec)),
        split_contracts(codec)[c_read()] == read_contract(codec),
{
    reveal(split_contracts);
}

/// The client-input copies' contracts.
pub proof fn lemma_split_ingress_contracts(codec: CodecId, v: nat, r: nat)
    requires
        v < 3,
        r < 2,
    ensures
        split_contracts(codec).contains_key(c_inbox(v, r)) && split_contracts(codec).contains_key(
            c_stage(v, r),
        ),
        split_contracts(codec)[c_inbox(v, r)] == inbox_contract(
            client_of(v),
            r,
            0,
            sample_codecs(codec),
        ),
        split_contracts(codec)[c_stage(v, r)] == stage_contract(
            client_of(v),
            r,
            0,
            sample_codecs(codec),
        ),
{
    reveal(split_contracts);
    let j = 2 * v + r;
    assert(ingress_value(j) == v && ingress_rank(j) == r) by {
        if v == 0 {
        } else if v == 1 {
        } else {
            assert(v == 2);
        }
    }
}

// ---------------------------------------------------------------- Plans
/// The load plan's exit: rank `r`'s slice holds the load step's slice `r`.
pub open spec fn slice_stored(r: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_upload(r), codec), target: load_target(n_slice(r)) }
}

pub open spec fn slice_read(r: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_slice(r), codec), target: load_target(n_slice(r)) }
}

/// The serving plan's exit: both ranks' rows hold the step's sum.
pub open spec fn sum_stored(r: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: row_view(r, codec), target: item_target(n_sum()) }
}

/// The head: rank `r`'s head slice after the load step (exit) and as a batch reads it (serving
/// entry), the host's head weight (load entry), and each rank's copy of the sampled token (serving
/// exit).
pub open spec fn hslice_stored(r: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_hupload(r), codec), target: load_target(n_hslice(r)) }
}

pub open spec fn hslice_read(r: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_hslice(r), codec), target: load_target(n_hslice(r)) }
}

pub open spec fn hweight_stored(codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_hhost(), codec), target: load_target(n_hw()) }
}

/// The serving exit's tokens on the host's token buffer: what the host's read loads.
pub open spec fn readback_stored(codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: readback_view(codec), target: item_target(n_token()) }
}

pub open spec fn token_stored(q: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: token_view(q, sample_codecs(codec)), target: item_target(n_token()) }
}

/// The serving plan's entry: the step's inbox holds its client inputs (the input row, the sampler's
/// words and its position). Nothing else of the step arrives from outside: the positions' bound is
/// the host copies' output fact (the engine's host code writes the positions and owes it), which
/// the device copies carry to each rank's table.
pub open spec fn inbox_stored(v: nat, codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: feed_of(v, codec).inbox, target: item_target(feed_of(v, codec).node) }
}

/// The load plan's entry: the host's copy holds the weight, its one arrival (trusted ingress).
pub open spec fn weight_stored(codec: CodecId) -> MemAssert {
    MemAssert::Stores { view: tile_view(t_host(), codec), target: load_target(n_w()) }
}

/// Unit `u` is one of the host's, of the units that bring values to the ranks: units `4 v` and
/// `4 v + 1` fill value `v`'s staging for ranks 0 and 1, and units `4 v + 2` and `4 v + 3` copy it
/// to them. A rank's copy comes before the next fill for that rank, since the runner fills the
/// staging slot on top.
pub open spec fn host_place(u: int) -> bool {
    u % 4 < 2
}

/// The number of the value and rank that such a unit `u` serves: value `u / 4` for rank `u % 2` has
/// number `2 (u / 4) + u % 2`, and its staging is the buffer of that number.
pub open spec fn lane(u: int) -> int {
    2 * (u / 4) + u % 2
}

/// The unit that copies the value of number `n` to its rank; its fill is the unit two before.
pub open spec fn copy_unit(n: int) -> int {
    4 * (n / 2) + 2 + n % 2
}

/// The load plan's sync edges (transitively closed): the host's stream (2) runs the four cuts in
/// order, each before every later unit; rank `r`'s stream runs its slice copy before its head slice
/// copy. No cut waits for a copy.
pub open spec fn load_sync() -> ISet<(nat, nat)> {
    ISet::new(
        |e: (nat, nat)|
            (e.0 < e.1 && e.1 < 8 && host_place(e.0 as int)) || e == (2nat, 6nat) || e == (
                3nat,
                7nat,
            ),
    )
}

/// Plan 0: the host cuts slices 0 and 1 out of the host's weight, on the host's stream (2), and two
/// copies move each to its rank, on the rank's stream; then the same of the head slices
/// (`uploads.rs`).
#[verifier::opaque]
pub open spec fn load_plan(codec: CodecId) -> ExecutionPlan {
    ExecutionPlan {
        units: seq![
            local_unit(c_upload(0), shard_names(w_shard(0)), 2),
            local_unit(c_upload(1), shard_names(w_shard(1)), 2),
            Unit {
                contract: c_wcopy(0),
                binding: copy_binding(shard_target(w_shard(0))),
                stream: 0,
            },
            Unit {
                contract: c_wcopy(1),
                binding: copy_binding(shard_target(w_shard(1))),
                stream: 1,
            },
            local_unit(c_hupload(0), shard_names(hw_shard(0)), 2),
            local_unit(c_hupload(1), shard_names(hw_shard(1)), 2),
            Unit {
                contract: c_hcopy(0),
                binding: copy_binding(shard_target(hw_shard(0))),
                stream: 0,
            },
            Unit {
                contract: c_hcopy(1),
                binding: copy_binding(shard_target(hw_shard(1))),
                stream: 1,
            },
        ],
        streams: 3,
        sync: load_sync(),
        entry: seq![weight_stored(codec), hweight_stored(codec)],
        exit: seq![
            slice_stored(0, codec),
            slice_stored(1, codec),
            hslice_stored(0, codec),
            hslice_stored(1, codec),
        ],
        frame: empty_frame(),
    }
}

/// Serving unit `u` of the body and head (norm 0 .. sampler) sits after the twelve client-input
/// copies.
pub open spec fn serving_unit_index(u: nat) -> nat {
    12 + u
}

/// The body and head units' levels (indices without the copies): norms, parts, all-reduce, final
/// norms, shares, gather, permutes, sampler.
pub open spec fn serve_level(u: nat) -> nat {
    if u < 2 {
        0
    } else if u < 4 {
        1
    } else if u < 5 {
        2
    } else if u < 7 {
        3
    } else if u < 9 {
        4
    } else if u < 10 {
        5
    } else if u < 12 {
        6
    } else {
        7
    }
}

/// The serving plan's sync edges (transitively closed): a unit before every unit of a later level,
/// except across the ranks where nothing flows (norm `r` and the other rank's part; final norm `r`
/// and the other rank's share). The sampler reads both ranks' logits, so it follows both permutes.
pub open spec fn body_sync() -> ISet<(nat, nat)> {
    ISet::new(
        |e: (nat, nat)|
            e.1 < 13 && serve_level(e.0) < serve_level(e.1) && e != (0nat, 3nat) && e != (
                1nat,
                2nat,
            ) && e != (5nat, 8nat) && e != (6nat, 7nat),
    )
}

/// The serving plan's sync edges (transitively closed), copies first. The host stages a client
/// input before it enqueues the copies of it, so every host copy (stream 2, in host order) precedes
/// every later unit. No host copy waits for a rank's copy before it. Rank `r`'s device copies run
/// in its stream order, before rank `r`'s norm and so before every unit after that norm. The body
/// and head keep `body_sync`, shifted past the copies. No edge across ranks that the engine does
/// not give.
pub open spec fn serve_sync() -> ISet<(nat, nat)> {
    ISet::new(
        |e: (nat, nat)|
            serve_edge(e) || (e.1 == 25 && before_readback(e.0)) || (e.1 == 26 && (e.0 == 25
                || before_readback(e.0))),
    )
}

/// Unit `u` comes before the token readback (25): the sampler (24) and every unit before it. The
/// host's read (26) follows the readback, and so every unit before that.
pub open spec fn before_readback(u: nat) -> bool {
    u == 24 || serve_edge((u, 24nat))
}

/// The edges among units 0 to 24; the token readback (25) follows the sampler (24), and so every
/// unit before it.
pub open spec fn serve_edge(e: (nat, nat)) -> bool {
    e.0 < e.1 && e.1 < 25 && {
        ||| e.0 < 12 && host_place(e.0 as int)
        ||| (e.0 < 12 && e.1 < 12 && !host_place(e.1 as int) && e.0 % 2 == e.1 % 2)
        ||| (e.0 < 12 && e.1 >= 12 && ((e.1 - 12) as nat == e.0 % 2 || body_sync().contains(
            (e.0 % 2, (e.1 - 12) as nat),
        )))
        ||| (e.0 >= 12 && body_sync().contains(((e.0 - 12) as nat, (e.1 - 12) as nat)))
    }
}

/// The serving plan's first twelve units: the client-input copies. Opaque: `lemma_serve_copies`
/// states them.
#[verifier::opaque]
pub open spec fn ingress_units(codec: CodecId) -> Seq<Unit> {
    seq![
        Unit {
            contract: c_inbox(0, 0),
            binding: copy_binding(item_target(feed_of(0, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_inbox(0, 1),
            binding: copy_binding(item_target(feed_of(0, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_stage(0, 0),
            binding: copy_binding(item_target(feed_of(0, codec).node)),
            stream: 0,
        },
        Unit {
            contract: c_stage(0, 1),
            binding: copy_binding(item_target(feed_of(0, codec).node)),
            stream: 1,
        },
        Unit {
            contract: c_inbox(1, 0),
            binding: copy_binding(item_target(feed_of(1, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_inbox(1, 1),
            binding: copy_binding(item_target(feed_of(1, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_stage(1, 0),
            binding: copy_binding(item_target(feed_of(1, codec).node)),
            stream: 0,
        },
        Unit {
            contract: c_stage(1, 1),
            binding: copy_binding(item_target(feed_of(1, codec).node)),
            stream: 1,
        },
        Unit {
            contract: c_inbox(2, 0),
            binding: copy_binding(item_target(feed_of(2, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_inbox(2, 1),
            binding: copy_binding(item_target(feed_of(2, codec).node)),
            stream: 2,
        },
        Unit {
            contract: c_stage(2, 0),
            binding: copy_binding(item_target(feed_of(2, codec).node)),
            stream: 0,
        },
        Unit {
            contract: c_stage(2, 1),
            binding: copy_binding(item_target(feed_of(2, codec).node)),
            stream: 1,
        },
    ]
}

/// The body and head units (norm 0 .. sampler), then the token readback and the host's read.
/// Opaque: `lemma_serve_units` states them.
#[verifier::opaque]
pub open spec fn body_units(codec: CodecId) -> Seq<Unit> {
    seq![
        local_unit(c_norm(0), norm_names(0), 0),
        local_unit(c_norm(1), norm_names(1), 1),
        local_unit(c_part(0), part_names(0), 0),
        local_unit(c_part(1), part_names(1), 1),
        reduce_unit(c_reduce()),
        local_unit(c_fnorm(0), fnorm_names(0), 0),
        local_unit(c_fnorm(1), fnorm_names(1), 1),
        local_unit(c_share(0), share_names(0), 0),
        local_unit(c_share(1), share_names(1), 1),
        Unit { contract: c_gather(), binding: gather_binding(), stream: 0 },
        Unit { contract: c_permute(0), binding: permute_binding(), stream: 0 },
        Unit { contract: c_permute(1), binding: permute_binding(), stream: 1 },
        Unit { contract: c_sample(), binding: sampler_binding(), stream: 0 },
        Unit { contract: c_readback(), binding: copy_binding(item_target(n_token())), stream: 0 },
        Unit { contract: c_read(), binding: read_binding(), stream: 2 },
    ]
}

/// Plan 1: the twelve client-input copies (of each value the host's two, then the ranks' two), then
/// norm 0, norm 1, part 0, part 1, the all-reduce, final norm 0, final norm 1, share 0, share 1,
/// the gather, permute 0, permute 1, the sampler (one unit, a launch on each rank), the token
/// readback and the host's read.
#[verifier::opaque]
pub open spec fn serve_plan(codec: CodecId) -> ExecutionPlan {
    ExecutionPlan {
        units: ingress_units(codec) + body_units(codec),
        streams: 3,
        sync: serve_sync(),
        entry: seq![
            slice_read(0, codec),
            slice_read(1, codec),
            hslice_read(0, codec),
            hslice_read(1, codec),
            inbox_stored(0, codec),
            inbox_stored(1, codec),
            inbox_stored(2, codec),
        ],
        exit: seq![
            sum_stored(0, codec),
            sum_stored(1, codec),
            token_stored(0, codec),
            token_stored(1, codec),
            readback_stored(codec),
        ],
        frame: empty_frame(),
    }
}

/// The load plan's units, entry and exit.
pub proof fn lemma_load_plan(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
        load_plan(codec).units[0].contract == c_upload(0),
        load_plan(codec).units[1].contract == c_upload(1),
        load_plan(codec).units[2].contract == c_wcopy(0),
        load_plan(codec).units[3].contract == c_wcopy(1),
        load_plan(codec).units[4].contract == c_hupload(0),
        load_plan(codec).units[5].contract == c_hupload(1),
        load_plan(codec).units[6].contract == c_hcopy(0),
        load_plan(codec).units[7].contract == c_hcopy(1),
        load_plan(codec).entry == seq![weight_stored(codec), hweight_stored(codec)],
        load_plan(codec).exit == seq![
            slice_stored(0, codec),
            slice_stored(1, codec),
            hslice_stored(0, codec),
            hslice_stored(1, codec),
        ],
{
    lemma_load_plan_len(codec);
    lemma_load_contracts(codec);
    lemma_load_ends(codec);
}

/// The load plan has eight units.
pub proof fn lemma_load_plan_len(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
{
    reveal(load_plan);
}

/// The load plan's units' contracts.
pub proof fn lemma_load_contracts(codec: CodecId)
    ensures
        load_plan(codec).units[0].contract == c_upload(0),
        load_plan(codec).units[1].contract == c_upload(1),
        load_plan(codec).units[2].contract == c_wcopy(0),
        load_plan(codec).units[3].contract == c_wcopy(1),
        load_plan(codec).units[4].contract == c_hupload(0),
        load_plan(codec).units[5].contract == c_hupload(1),
        load_plan(codec).units[6].contract == c_hcopy(0),
        load_plan(codec).units[7].contract == c_hcopy(1),
{
    reveal(load_plan);
}

/// The load plan's entry and exit.
proof fn lemma_load_ends(codec: CodecId)
    ensures
        load_plan(codec).entry == seq![weight_stored(codec), hweight_stored(codec)],
        load_plan(codec).exit == seq![
            slice_stored(0, codec),
            slice_stored(1, codec),
            hslice_stored(0, codec),
            hslice_stored(1, codec),
        ],
{
    reveal(load_plan);
}

/// The serving plan's units' contracts.
pub proof fn lemma_serve_units(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
        serve_plan(codec).units[serving_unit_index(0) as int].contract == c_norm(0),
        serve_plan(codec).units[serving_unit_index(1) as int].contract == c_norm(1),
        serve_plan(codec).units[serving_unit_index(2) as int].contract == c_part(0),
        serve_plan(codec).units[serving_unit_index(3) as int].contract == c_part(1),
        serve_plan(codec).units[serving_unit_index(4) as int].contract == c_reduce(),
        serve_plan(codec).units[serving_unit_index(5) as int].contract == c_fnorm(0),
        serve_plan(codec).units[serving_unit_index(6) as int].contract == c_fnorm(1),
        serve_plan(codec).units[serving_unit_index(7) as int].contract == c_share(0),
        serve_plan(codec).units[serving_unit_index(8) as int].contract == c_share(1),
        serve_plan(codec).units[serving_unit_index(9) as int].contract == c_gather(),
        serve_plan(codec).units[serving_unit_index(10) as int].contract == c_permute(0),
        serve_plan(codec).units[serving_unit_index(11) as int].contract == c_permute(1),
        serve_plan(codec).units[serving_unit_index(12) as int].contract == c_sample(),
        serve_plan(codec).units[serving_unit_index(13) as int].contract == c_readback(),
        serve_plan(codec).units[serving_unit_index(14) as int].contract == c_read(),
{
    reveal(serve_plan);
    reveal(body_units);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert forall|u: int| 0 <= u < 15 implies (a + b)[12 + u] == b[u] by {}
}

/// The serving plan's twelve client-input copies.
pub proof fn lemma_serve_copies(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
        serve_plan(codec).units[0].contract == c_inbox(0, 0),
        serve_plan(codec).units[1].contract == c_inbox(0, 1),
        serve_plan(codec).units[2].contract == c_stage(0, 0),
        serve_plan(codec).units[3].contract == c_stage(0, 1),
        serve_plan(codec).units[4].contract == c_inbox(1, 0),
        serve_plan(codec).units[5].contract == c_inbox(1, 1),
        serve_plan(codec).units[6].contract == c_stage(1, 0),
        serve_plan(codec).units[7].contract == c_stage(1, 1),
        serve_plan(codec).units[8].contract == c_inbox(2, 0),
        serve_plan(codec).units[9].contract == c_inbox(2, 1),
        serve_plan(codec).units[10].contract == c_stage(2, 0),
        serve_plan(codec).units[11].contract == c_stage(2, 1),
{
    reveal(serve_plan);
    reveal(ingress_units);
    reveal(body_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert forall|u: int| 0 <= u < 12 implies (a + b)[u] == a[u] by {}
}

/// The serving plan's sync edges and exit.
pub proof fn lemma_serve_exit(codec: CodecId)
    ensures
        serve_plan(codec).sync == serve_sync(),
        serve_plan(codec).exit == seq![
            sum_stored(0, codec),
            sum_stored(1, codec),
            token_stored(0, codec),
            token_stored(1, codec),
            readback_stored(codec),
        ],
{
    reveal(serve_plan);
}

// ---------------------------------------------------------------- Shape
/// The model's shape, fixed after load: hidden row `h`, a weight slice `s`, the sum `n`, the weight
/// `w`, a logits share `share` (the logits are `2 * share`), a head slice `hs`, the head weight
/// `hw`, and the batch capacity `cap`.
pub struct RunShape {
    pub h: nat,
    pub s: nat,
    pub n: nat,
    pub w: nat,
    pub share: nat,
    pub hs: nat,
    pub hw: nat,
    pub cap: nat,
}

/// Every length is at least one element and the batch capacity at least one item.
pub open spec fn shape_ok(z: RunShape) -> bool {
    &&& 1 <= z.h && 1 <= z.s && 1 <= z.n && 1 <= z.w
    &&& 1 <= z.share && 1 <= z.hs && 1 <= z.hw
    &&& 1 <= z.cap
}

/// The optimized graph's value lengths are the shape's, at every step (what the units' size
/// premises read; the tie between a frame's pinned lengths and `OperatorGraph::lens`).
pub open spec fn shape_lens(g: OperatorGraph, z: RunShape) -> bool {
    forall|s: StepId|
        {
            &&& #[trigger] (g.lens)(ValueId { step: s, node: n_x() }) == z.h
            &&& (g.lens)(ValueId { step: s, node: n_norm(0) }) == z.h
            &&& (g.lens)(ValueId { step: s, node: n_norm(1) }) == z.h
            &&& (g.lens)(ValueId { step: s, node: n_part(0) }) == z.n
            &&& (g.lens)(ValueId { step: s, node: n_part(1) }) == z.n
            &&& (g.lens)(ValueId { step: s, node: n_sum() }) == z.n
            &&& (g.lens)(ValueId { step: s, node: n_w() }) == z.w
            &&& (g.lens)(ValueId { step: s, node: n_slice(0) }) == z.s
            &&& (g.lens)(ValueId { step: s, node: n_slice(1) }) == z.s
            &&& (g.lens)(ValueId { step: s, node: n_hw() }) == z.hw
            &&& (g.lens)(ValueId { step: s, node: n_hslice(0) }) == z.hs
            &&& (g.lens)(ValueId { step: s, node: n_hslice(1) }) == z.hs
            &&& (g.lens)(ValueId { step: s, node: n_hpart(0) }) == z.share
            &&& (g.lens)(ValueId { step: s, node: n_fnorm(0) }) == z.n
            &&& (g.lens)(ValueId { step: s, node: n_fnorm(1) }) == z.n
            &&& (g.lens)(ValueId { step: s, node: n_hpart(1) }) == z.share
            &&& (g.lens)(ValueId { step: s, node: n_logits() }) == 2 * z.share
            &&& (g.lens)(ValueId { step: s, node: n_token() }) == 1
            &&& (g.lens)(ValueId { step: s, node: n_words() }) == words()
            &&& (g.lens)(ValueId { step: s, node: n_pos() }) == 1
        }
}

/// A parameter pinned to one value.
pub open spec fn pin(v: int) -> ParamRange {
    ParamRange { lo: v, hi: v }
}

/// Each pinned parameter's value: lengths, row strides (`elem_bytes()` bytes an element,
/// `row_elem_bytes()` of the input row, rows packed), the gather's block stride and negated share,
/// and each buffer's byte size (for `cap` rows where the buffer holds a batch).
pub open spec fn shape_value(z: RunShape, p: ParamId) -> int {
    let (e, h, sl, n, w, sh, hs, hw, cap) = (
        elem_bytes() as int,
        z.h as int,
        z.s as int,
        z.n as int,
        z.w as int,
        z.share as int,
        z.hs as int,
        z.hw as int,
        z.cap as int,
    );
    if p == p_n() {
        n
    } else if p == p_row() {
        e * n
    } else if p == p_h() {
        h
    } else if p == p_hrow() {
        e * h
    } else if p == p_xrow() {
        row_elem_bytes() as int * h
    } else if p == p_s() {
        sl
    } else if p == p_w() {
        w
    } else if p == p_same() {
        0
    } else if p == p_share() {
        sh
    } else if p == p_shrow() {
        e * sh
    } else if p == p_v() {
        2 * sh
    } else if p == p_vrow() {
        e * (2 * sh)
    } else if p == p_hs() {
        hs
    } else if p == p_hw() {
        hw
    } else if p == p_nshare() {
        -sh
    } else if p == p_qstride() {
        e * sh * (cap - 1)
    } else if p == p_ab() {
        e * n * cap
    } else if p == p_xb() {
        e * h * cap
    } else if p == p_rowb() {
        row_elem_bytes() as int * h * cap
    } else if p == p_sb() {
        e * sl
    } else if p == p_wb() {
        e * w
    } else if p == p_hsb() {
        e * hs
    } else if p == p_hwb() {
        e * hw
    } else if p == p_shb() {
        e * sh * cap
    } else if p == p_gb() {
        e * sh * cap * 2
    } else if p == p_lb() {
        e * (2 * sh) * cap
    } else if p == p_nwb() {
        e * h
    } else if p == p_errn() || p == p_world() {
        2
    } else if p == p_errb() {
        4
    } else if p == p_tb() || p == p_posb() {
        8 * cap
    } else if p == p_wdb() {
        4 * words() * cap
    } else {
        e * cap
    }
}

/// A plan parameter's range: every parameter pinned, the batch to the capacity. The served program
/// runs a whole bucket (its rows are the class's capacity, and the gather's block stride is that
/// bucket's rows), so one frame describes one batch class.
pub open spec fn shape_range(z: RunShape, p: ParamId) -> ParamRange {
    if p == p_b() {
        pin(z.cap as int)
    } else {
        pin(shape_value(z, p))
    }
}

// ---------------------------------------------------------------- Frames
/// Byte sizes of a rank's norm rows, a slice, a rank's accumulator rows and the host's weight. A
/// tile's size is one parameter (the core evaluates tile sizes at the empty point, so no
/// item-times-stride products).
pub open spec fn p_xb() -> ParamId {
    ParamId(50)
}

/// Bytes of the input rows, one word an element.
pub open spec fn p_rowb() -> ParamId {
    ParamId(54)
}

pub open spec fn p_sb() -> ParamId {
    ParamId(51)
}

pub open spec fn p_ab() -> ParamId {
    ParamId(52)
}

pub open spec fn p_wb() -> ParamId {
    ParamId(53)
}

/// Byte sizes of the head's buffers: a rank's head slice, the host's head weight, a share, a gather
/// buffer, a rank's row-major logits, a rank's tokens.
pub open spec fn p_hsb() -> ParamId {
    ParamId(90)
}

pub open spec fn p_hwb() -> ParamId {
    ParamId(91)
}

pub open spec fn p_shb() -> ParamId {
    ParamId(92)
}

pub open spec fn p_gb() -> ParamId {
    ParamId(93)
}

pub open spec fn p_lb() -> ParamId {
    ParamId(94)
}

pub open spec fn p_tb() -> ParamId {
    ParamId(95)
}

/// Byte sizes of the body norm's side buffers: the norm weight (one row) and the error word.
pub open spec fn p_nwb() -> ParamId {
    ParamId(96)
}

pub open spec fn p_errb() -> ParamId {
    ParamId(97)
}

/// Byte sizes of a rank's sampler tables: words (7 `u32` a row) and position (one `i64` a row).
/// Tokens (`p_tb()`) are one `i64` a row.
pub open spec fn p_wdb() -> ParamId {
    ParamId(98)
}

pub open spec fn p_posb() -> ParamId {
    ParamId(99)
}

/// The serving plan's buffers: both ranks' accumulators (10, 11), input rows (20, 21), norm rows
/// (22, 23), slices (24, 25), head slices (30, 31), shares (34, 35), gather buffers (36, 37),
/// row-major logits (40, 41), tokens (42, 43), the sampler's words (44, 45) and positions (46, 47),
/// the final norms (50, 51), the norm's side buffers (60 to 67), the host's staging (74 to 79),
/// inbox (80 to 82) and token buffer (86). Rank `r`'s buffers have ids of parity `r`. Plan data
/// numbers buffers from 0 without a gap, so the frame has every number below 87; no event uses the
/// others.
pub open spec fn is_serve_buffer(b: BufferId) -> bool {
    b.0 < 87
}

/// The load plan's buffers: both slices, the host's weight (26), both head slices, the host's head
/// weight (32), and the host's cut slices (70, 71) and head slices (72, 73). The frame has every
/// number below 87, as the serving plan's.
pub open spec fn is_load_buffer(b: BufferId) -> bool {
    b.0 < 87
}

/// Each buffer's device: the token buffer on the reading host thread (3), the host's weights, cuts,
/// staging and inbox on the submitting host thread (2), every other buffer on the rank of its id's
/// parity.
pub open spec fn buffer_device(k: nat) -> DeviceId {
    if k == 86 {
        reader_id()
    } else if k == 26 || k == 32 || (70 <= k && k < 86) {
        DeviceId(2)
    } else {
        DeviceId(k % 2)
    }
}

/// Each buffer's size parameter.
pub open spec fn buffer_size(k: nat) -> ParamId {
    if k < 20 {
        p_ab()
    } else if k < 22 {
        p_rowb()
    } else if k < 24 {
        p_xb()
    } else if k < 26 {
        p_sb()
    } else if k == 26 {
        p_wb()
    } else if k < 32 {
        p_hsb()
    } else if k == 32 {
        p_hwb()
    } else if k < 36 {
        p_shb()
    } else if k < 40 {
        p_gb()
    } else if k < 42 {
        p_lb()
    } else if k < 44 {
        p_tb()
    } else if k < 46 {
        p_wdb()
    } else if k < 48 {
        p_posb()
    } else if k < 52 {
        p_ab()
    } else if k < 62 {
        p_xb()
    } else if k < 64 {
        p_nwb()
    } else if k < 66 {
        p_xb()
    } else if k < 68 {
        p_errb()
    } else if k < 72 {
        p_sb()
    } else if k < 74 {
        p_hsb()
    } else if k < 76 || k == 80 || k == 83 {
        p_rowb()
    } else if k < 78 || k == 81 || k == 84 {
        p_wdb()
    } else if k == 86 {
        p_tb()
    } else {
        p_posb()
    }
}

/// One allocation per buffer, of one tile.
pub open spec fn own_alloc(k: nat) -> AllocFrame {
    AllocFrame { device: buffer_device(k), tiles: seq![param(buffer_size(k))] }
}

pub open spec fn own_buffer(k: nat) -> BufferFrame {
    BufferFrame { alloc: AllocId(k), first: 0, count: 1 }
}

/// The serving plan's parameters. Plan data numbers parameters from 0 without a gap, so the frame
/// has every number below 100; no event reads the others, whose value is `shape_value`'s last case.
pub open spec fn is_serve_param(p: ParamId) -> bool {
    p.0 < 100
}

/// The load plan's parameters: the same numbers.
pub open spec fn is_load_param(p: ParamId) -> bool {
    p.0 < 100
}

/// The serving plan's argument frame at shape `z`. Opaque: `lemma_serve_frame` states its fields.
#[verifier::opaque]
pub open spec fn serve_frame(z: RunShape) -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| is_serve_param(p), |p: ParamId| shape_range(z, p)),
        allocs: IMap::new(|a: AllocId| is_serve_buffer(BufferId(a.0)), |a: AllocId| own_alloc(a.0)),
        buffers: IMap::new(|b: BufferId| is_serve_buffer(b), |b: BufferId| own_buffer(b.0)),
    }
}

/// The load plan's argument frame at shape `z`. Opaque: `lemma_load_frame` states its fields.
#[verifier::opaque]
pub open spec fn load_frame(z: RunShape) -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| is_load_param(p), |p: ParamId| shape_range(z, p)),
        allocs: IMap::new(|a: AllocId| is_load_buffer(BufferId(a.0)), |a: AllocId| own_alloc(a.0)),
        buffers: IMap::new(|b: BufferId| is_load_buffer(b), |b: BufferId| own_buffer(b.0)),
    }
}

pub proof fn lemma_serve_frame(z: RunShape)
    ensures
        forall|p: ParamId| #[trigger] serve_frame(z).params.contains_key(p) <==> is_serve_param(p),
        forall|p: ParamId|
            is_serve_param(p) ==> #[trigger] serve_frame(z).params[p] == shape_range(z, p),
        forall|a: AllocId| #[trigger]
            serve_frame(z).allocs.contains_key(a) <==> is_serve_buffer(BufferId(a.0)),
        forall|a: AllocId|
            is_serve_buffer(BufferId(a.0)) ==> #[trigger] serve_frame(z).allocs[a] == own_alloc(
                a.0,
            ),
        forall|b: BufferId| #[trigger]
            serve_frame(z).buffers.contains_key(b) <==> is_serve_buffer(b),
        forall|b: BufferId|
            is_serve_buffer(b) ==> #[trigger] serve_frame(z).buffers[b] == own_buffer(b.0),
{
    reveal(serve_frame);
}

pub proof fn lemma_load_frame(z: RunShape)
    ensures
        forall|p: ParamId| #[trigger] load_frame(z).params.contains_key(p) <==> is_load_param(p),
        forall|p: ParamId|
            is_load_param(p) ==> #[trigger] load_frame(z).params[p] == shape_range(z, p),
        forall|a: AllocId| #[trigger]
            load_frame(z).allocs.contains_key(a) <==> is_load_buffer(BufferId(a.0)),
        forall|a: AllocId|
            is_load_buffer(BufferId(a.0)) ==> #[trigger] load_frame(z).allocs[a] == own_alloc(a.0),
        forall|b: BufferId| #[trigger] load_frame(z).buffers.contains_key(b) <==> is_load_buffer(b),
        forall|b: BufferId|
            is_load_buffer(b) ==> #[trigger] load_frame(z).buffers[b] == own_buffer(b.0),
{
    reveal(load_frame);
}

/// A plan with its frame. The plans' units, sync and assertions do not depend on the shape; only
/// the frames do.
pub open spec fn with_frame(g: ExecutionPlan, f: ArgFrame) -> ExecutionPlan {
    ExecutionPlan { frame: f, ..g }
}

/// The frame a plan carries before `d_split` gives it the shape's.
pub open spec fn empty_frame() -> ArgFrame {
    ArgFrame { params: IMap::empty(), allocs: IMap::empty(), buffers: IMap::empty() }
}

/// The devices of one machine: its two GPUs, by rank, the host thread that builds inputs and
/// submits (2), and the host thread that reads the results (3); the two host threads share the
/// machine's memory.
pub open spec fn split_devices() -> Seq<DeviceInfo> {
    let gpu = DeviceKind::Device { backend: seq!['s', 'i', 'm'] };
    seq![
        DeviceInfo { node: 0, kind: gpu, ordinal: 0 },
        DeviceInfo { node: 0, kind: gpu, ordinal: 1 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 1 },
    ]
}

/// The deployment: the reference graph as given (`is_model` says which it is), the certificate that
/// copies the norm and splits the sum and the logits at the cuts `p`, the thirty-five contracts and
/// the two plans.
pub open spec fn d_split(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
) -> Deployment {
    Deployment {
        reference_graph: g1,
        cert: full_cert(p),
        devices: split_devices(),
        contracts: split_contracts(codec),
        plans: seq![
            with_frame(load_plan(codec), load_frame(z)),
            with_frame(serve_plan(codec), serve_frame(z)),
        ],
    }
}

/// Every load unit names one of the thirty-five contracts.
proof fn lemma_load_have(codec: CodecId)
    ensures
        forall|u: int|
            0 <= u < load_plan(codec).units.len() ==> split_contracts(codec).contains_key(
                #[trigger] load_plan(codec).units[u].contract,
            ),
{
    lemma_load_plan(codec);
    lemma_split_has(codec);
}

/// Every serving unit names one of the thirty-five contracts.
proof fn lemma_serve_have(codec: CodecId)
    ensures
        forall|u: int|
            0 <= u < serve_plan(codec).units.len() ==> split_contracts(codec).contains_key(
                #[trigger] serve_plan(codec).units[u].contract,
            ),
{
    lemma_serve_units(codec);
    lemma_serve_copies(codec);
    lemma_split_has(codec);
    assert forall|u: int| 0 <= u < serve_plan(codec).units.len() implies split_contracts(
        codec,
    ).contains_key(#[trigger] serve_plan(codec).units[u].contract) by {
        if u >= 12 {
            assert(serve_plan(codec).units[serving_unit_index((u - 12) as nat) as int].contract.0
                < 35);
        }
    }
}

/// Every unit of both plans names one of the thirty-five contracts.
pub proof fn lemma_split_have_contracts(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
)
    ensures
        plans_have_contracts(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_load_have(codec);
    lemma_serve_have(codec);
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[q].units[u].contract,
    ) by {
        assert(d.plans[0] == with_frame(load_plan(codec), load_frame(z)));
        assert(d.plans[1] == with_frame(serve_plan(codec), serve_frame(z)));
    }
}

/// No event of `k` waits for another event of `k`.
pub open spec fn no_preds(k: KernelContract) -> bool {
    forall|j: int| 0 <= j < k.events.len() ==> (#[trigger] k.events[j]).preds.len() == 0
}

/// A local unit's contract is one event, with no predecessor.
proof fn lemma_local_no_preds(l: Local)
    ensures
        no_preds(local_contract(l)),
{
    reveal(local_contract);
    lemma_joint_contract(joint_of(l));
}

/// Every contract is one event, so no event waits for another (one lemma call per contract kind).
pub proof fn lemma_contract_no_preds(codec: CodecId, c: ContractId)
    requires
        split_contracts(codec).contains_key(c),
    ensures
        no_preds(split_contracts(codec)[c]),
{
    reveal(split_contracts);
    if c.0 < 7 {
        lemma_body_no_preds(codec, c.0);
    } else if c.0 < 21 {
        lemma_head_no_preds(codec, c.0);
    } else if c.0 < 33 {
        lemma_ingress_no_preds(codec, c.0);
    } else {
        reveal(copy_contract);
    }
}

/// The client-input copies: one event each.
proof fn lemma_ingress_no_preds(codec: CodecId, k: nat)
    requires
        21 <= k < 33,
    ensures
        no_preds(ingress_contract(k, codec)),
{
    let c = sample_codecs(codec);
    if k < 27 {
        let (v, r) = (client_of(ingress_value((k - 21) as nat)), ingress_rank((k - 21) as nat));
        lemma_copy_contract(inbox_copy(feed(v, 0, c), r));
        reveal(copy_contract);
    } else {
        let (v, r) = (client_of(ingress_value((k - 27) as nat)), ingress_rank((k - 27) as nat));
        lemma_fact_copy(stage_copy(feed(v, 0, c), r), feed_facts(v, b_rank(v, r)));
    }
}

/// The body's contracts: one event each.
proof fn lemma_body_no_preds(codec: CodecId, k: nat)
    requires
        k < 7,
    ensures
        no_preds(body_contract(k, codec)),
{
    if k < 2 {
        lemma_local_no_preds(shard_local(w_shard(k), codec));
    } else if k < 4 {
        lemma_local_no_preds(norm_local((k - 2) as nat, codec));
    } else if k < 6 {
        lemma_local_no_preds(part_local((k - 4) as nat, codec));
    } else {
        lemma_reduce_contract(codec);
    }
}

/// The head's and the copies' contracts: no event waits for another (the sampler's two events are
/// unordered).
proof fn lemma_head_no_preds(codec: CodecId, k: nat)
    requires
        7 <= k < 21,
    ensures
        no_preds(head_contract(k, codec)),
{
    if k < 9 {
        lemma_local_no_preds(shard_local(hw_shard((k - 7) as nat), codec));
    } else if k < 11 {
        lemma_local_no_preds(share_local((k - 9) as nat, codec));
    } else if 11 <= k < 15 {
        lemma_joint_no_preds(codec, k);
    } else if k < 17 {
        lemma_local_no_preds(fnorm_local((k - 15) as nat, codec));
    } else {
        reveal(copy_contract);
    }
}

/// The gather's, the permutes' and the sampler's events wait for no other event.
proof fn lemma_joint_no_preds(codec: CodecId, k: nat)
    requires
        11 <= k < 15,
    ensures
        no_preds(head_contract(k, codec)),
{
    if k == 11 {
        lemma_gather_no_preds(codec);
    } else if k < 14 {
        lemma_permute_no_preds(codec, (k - 12) as nat);
    } else {
        lemma_sampler_no_preds(codec);
    }
}

/// The gather's one event waits for no other.
proof fn lemma_gather_no_preds(codec: CodecId)
    ensures
        no_preds(gather_contract(codec)),
{
    reveal(gather_contract);
}

/// A permute's one event waits for no other.
proof fn lemma_permute_no_preds(codec: CodecId, q: nat)
    ensures
        no_preds(permute_contract(q, codec)),
{
    reveal(permute_contract);
}

/// The sampler's two events wait for no other.
proof fn lemma_sampler_no_preds(codec: CodecId)
    ensures
        no_preds(sampler_contract(sample_codecs(codec))),
{
    reveal(sampler_contract);
}

// ---------------------------------------------------------------- The device table
/// A launch runs on one of the four devices and names one as its peer, if any.
pub open spec fn launch_listed(launch: Launch) -> bool {
    launch.device.0 < 4 && (launch.peer matches Some(p) ==> p.0 < 4)
}

/// A launch runs on one of the first `n` devices and names one of them as its peer, if any
/// (`devices_ok`'s clause).
pub open spec fn launch_in(launch: Launch, n: nat) -> bool {
    launch.device.0 < n && (launch.peer matches Some(p) ==> p.0 < n)
}

/// Every launch of `k` is listed.
pub open spec fn launches_listed(k: KernelContract) -> bool {
    forall|j: int, l: int|
        0 <= j < k.events.len() && 0 <= l < k.events[j].launches.len() ==> launch_listed(
            #[trigger] k.events[j].launches[l],
        )
}

/// A local kernel's one launch.
proof fn lemma_local_listed(l: Local)
    requires
        launch_listed(l.launch),
    ensures
        launches_listed(local_contract(l)),
{
    reveal(local_contract);
    reveal(joint_contract);
}

/// A copy's one launch.
proof fn lemma_copy_listed(c: Copy)
    requires
        launch_listed(c.launch),
    ensures
        launches_listed(copy_contract(c)),
{
    reveal(copy_contract);
}

/// The body's contracts' launches.
proof fn lemma_body_listed(codec: CodecId, k: nat)
    requires
        k < 7,
    ensures
        launches_listed(body_contract(k, codec)),
{
    if k < 2 {
        lemma_local_listed(shard_local(w_shard(k), codec));
    } else if k < 4 {
        lemma_local_listed(norm_local((k - 2) as nat, codec));
    } else if k < 6 {
        reveal(part_local);
        lemma_local_listed(part_local((k - 4) as nat, codec));
    } else {
        lemma_reduce_contract(codec);
    }
}

/// The head's local kernels' launches: the head slice cuts, the shares and the final norms.
proof fn lemma_head_local_listed(codec: CodecId, k: nat)
    requires
        7 <= k < 11 || k == 15 || k == 16,
    ensures
        launches_listed(head_contract(k, codec)),
{
    if k < 9 {
        lemma_local_listed(shard_local(hw_shard((k - 7) as nat), codec));
    } else if k < 11 {
        lemma_share_local((k - 9) as nat, codec);
        lemma_local_listed(share_local((k - 9) as nat, codec));
    } else {
        lemma_fnorm_local((k - 15) as nat, codec);
        lemma_local_listed(fnorm_local((k - 15) as nat, codec));
    }
}

/// The gather's launches (one on each rank).
proof fn lemma_gather_listed(codec: CodecId)
    ensures
        launches_listed(gather_contract(codec)),
{
    reveal(gather_contract);
}

/// Permute `q`'s launch (on rank `q`).
proof fn lemma_permute_listed(codec: CodecId, q: nat)
    requires
        q < 2,
    ensures
        launches_listed(permute_contract(q, codec)),
{
    reveal(permute_contract);
}

/// The sampler's launches (one on each rank).
proof fn lemma_sampler_listed(codec: CodecId)
    ensures
        launches_listed(sampler_contract(sample_codecs(codec))),
{
    reveal(sampler_contract);
}

/// The gather's, the permutes' and the sampler's launches.
proof fn lemma_head_joint_listed(codec: CodecId, k: nat)
    requires
        11 <= k < 15,
    ensures
        launches_listed(head_contract(k, codec)),
{
    if k == 11 {
        lemma_gather_listed(codec);
    } else if k < 14 {
        lemma_permute_listed(codec, (k - 12) as nat);
    } else {
        lemma_sampler_listed(codec);
    }
}

/// The head's and the weight copies' contracts' launches.
proof fn lemma_head_listed(codec: CodecId, k: nat)
    requires
        7 <= k < 21,
    ensures
        launches_listed(head_contract(k, codec)),
{
    if 11 <= k < 15 {
        lemma_head_joint_listed(codec, k);
    } else if k < 17 {
        lemma_head_local_listed(codec, k);
    } else if k < 19 {
        lemma_copy_listed(shard_copy(w_shard((k - 17) as nat), codec));
    } else {
        lemma_copy_listed(shard_copy(hw_shard((k - 19) as nat), codec));
    }
}

/// The client-input copies' launches.
proof fn lemma_ingress_listed(codec: CodecId, k: nat)
    requires
        21 <= k < 33,
    ensures
        launches_listed(ingress_contract(k, codec)),
{
    let c = sample_codecs(codec);
    if k < 27 {
        let (v, r) = (client_of(ingress_value((k - 21) as nat)), ingress_rank((k - 21) as nat));
        lemma_copy_contract(inbox_copy(feed(v, 0, c), r));
        reveal(copy_contract);
    } else {
        let (v, r) = (client_of(ingress_value((k - 27) as nat)), ingress_rank((k - 27) as nat));
        lemma_fact_copy(stage_copy(feed(v, 0, c), r), feed_facts(v, b_rank(v, r)));
    }
}

/// Every contract's launches are listed.
proof fn lemma_contract_listed(codec: CodecId, c: ContractId)
    requires
        split_contracts(codec).contains_key(c),
    ensures
        launches_listed(split_contracts(codec)[c]),
{
    reveal(split_contracts);
    if c.0 < 7 {
        lemma_body_listed(codec, c.0);
    } else if c.0 < 21 {
        lemma_head_listed(codec, c.0);
    } else if c.0 < 33 {
        lemma_ingress_listed(codec, c.0);
    } else if c.0 == 33 {
        lemma_copy_listed(readback_copy(codec));
    }
}

/// Every launch of every unit of `d` runs on one of the first `n` devices and names one of them as
/// its peer.
#[verifier::opaque]
pub open spec fn launches_in(d: Deployment, n: nat) -> bool {
    forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len()
            ==> launch_in(#[trigger] contract_of(d, q as nat, u).events[j].launches[l], n)
}

/// Every allocation of both of `d`'s frames is on one of the first `n` devices.
#[verifier::opaque]
pub open spec fn allocs_in(d: Deployment, n: nat) -> bool {
    forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(a)
            ==> d.plans[q].frame.allocs[a].device.0 < n
}

/// The device list: different devices of one machine, whose row `h` is a host row.
#[verifier::opaque]
pub open spec fn device_list_ok(ds: Seq<DeviceInfo>, h: int) -> bool {
    &&& forall|i: int, j: int| 0 <= i < j < ds.len() ==> #[trigger] ds[i] != #[trigger] ds[j]
    &&& 0 <= h < ds.len() && ds[h].kind is Host
    &&& forall|i: int| 0 <= i < ds.len() ==> (#[trigger] ds[i]).node == ds[h].node
}

/// A list of four different devices of one machine whose third is a host row is a sound device
/// list.
proof fn lemma_device_list_intro(ds: Seq<DeviceInfo>)
    requires
        ds.len() == 4,
        ds[0] != ds[1] && ds[0] != ds[2] && ds[0] != ds[3] && ds[1] != ds[2] && ds[1] != ds[3]
            && ds[2] != ds[3],
        ds[2].kind is Host,
        ds[0].node == ds[2].node && ds[1].node == ds[2].node && ds[3].node == ds[2].node,
    ensures
        device_list_ok(ds, 2),
{
    reveal(device_list_ok);
    assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).node == ds[2].node by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

/// The two GPUs and the two host threads make a sound device list.
proof fn lemma_devices_table(ds: Seq<DeviceInfo>)
    requires
        ds == split_devices(),
    ensures
        device_list_ok(ds, 2),
{
    assert(ds[0] != ds[1] && ds[0] != ds[2] && ds[0] != ds[3] && ds[1] != ds[2] && ds[1] != ds[3]
        && ds[2] != ds[3]);
    lemma_device_list_intro(ds);
}

/// Every unit's launches are listed.
proof fn lemma_devices_launches(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    d: Deployment,
    ds: Seq<DeviceInfo>,
)
    requires
        d == d_split(g1, p, z, codec),
        ds == split_devices(),
    ensures
        launches_in(d, ds.len()),
{
    reveal(launches_in);
    lemma_split_have_contracts(g1, p, z, codec);
    assert(ds.len() == 4);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(
            d,
            q as nat,
            u,
        ).events[j].launches.len() implies launch_in(
        #[trigger] contract_of(d, q as nat, u).events[j].launches[l],
        ds.len(),
    ) by {
        assert(d.contracts.contains_key(d.plans[q].units[u].contract));
        lemma_contract_listed(codec, d.plans[q].units[u].contract);
        assert(launch_listed(contract_of(d, q as nat, u).events[j].launches[l]));
    }
}

/// Every allocation of both frames is on one of the four devices.
proof fn lemma_devices_allocs(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    d: Deployment,
    ds: Seq<DeviceInfo>,
)
    requires
        d == d_split(g1, p, z, codec),
        ds == split_devices(),
    ensures
        allocs_in(d, ds.len()),
{
    reveal(allocs_in);
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    lemma_load_frame(z);
    assert(ds.len() == 4);
    assert forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(
            a,
        ) implies d.plans[q].frame.allocs[a].device.0 < ds.len() by {
        assert(buffer_device(a.0).0 < 4);
    }
}

/// **The device table is sound**: the two GPUs and the two host threads are four different devices
/// of one machine, every launch runs on one of them and names one of them as its peer, if any, and
/// every allocation is on one of them.
pub proof fn lemma_split_devices_ok(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        devices_ok(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    let ds = split_devices();
    lemma_devices_table(ds);
    lemma_devices_launches(g1, p, z, codec, d, ds);
    lemma_devices_allocs(g1, p, z, codec, d, ds);
    lemma_devices_ok_intro(d, ds);
}

/// `devices_ok` from the device list and its launch and allocation clauses, for any deployment.
proof fn lemma_devices_ok_intro(d: Deployment, ds: Seq<DeviceInfo>)
    requires
        d.devices == ds,
        device_list_ok(ds, 2),
        launches_in(d, ds.len()),
        allocs_in(d, ds.len()),
    ensures
        devices_ok(d),
{
    reveal(devices_ok);
    reveal(device_list_ok);
    reveal(launches_in);
    reveal(allocs_in);
    assert(ds[2].kind is Host);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < ds.len() && (launch.peer matches Some(p) ==> p.0 < ds.len())
    } by {
        assert(launch_in(contract_of(d, q as nat, u).events[j].launches[l], ds.len()));
    }
}

/// Happens-before runs forward: no event waits for a later one, and every sync edge goes to a later
/// unit.
pub proof fn lemma_split_forward(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        plans_forward(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    assert forall|c: ContractId, j: int, k: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= k
            < d.contracts[c].events[j].preds.len() implies (
    #[trigger] d.contracts[c].events[j].preds[k]).0 < j by {
        lemma_contract_no_preds(codec, c);
        assert(d.contracts[c].events[j].preds.len() == 0);
    }
    assert forall|q: int, u: nat, v: nat|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u, v)) implies u < v by {
        assert(d.plans[0] == with_frame(load_plan(codec), load_frame(z)) && d.plans[1]
            == with_frame(serve_plan(codec), serve_frame(z)));
        reveal(load_plan);
        reveal(serve_plan);
    }
}

/// The two plans' frames.
pub proof fn lemma_split_frames(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        d_split(g1, p, z, codec).plans.len() == 2,
        d_split(g1, p, z, codec).plans[0].frame == load_frame(z),
        d_split(g1, p, z, codec).plans[1].frame == serve_frame(z),
{
}

/// A plan uses at most `stream_cap()` streams and every unit names one of them.
pub open spec fn streams_ok(g: ExecutionPlan) -> bool {
    &&& g.streams <= stream_cap()
    &&& forall|u: int| 0 <= u < g.units.len() ==> (#[trigger] g.units[u]).stream < g.streams
}

/// The load plan: three streams.
proof fn lemma_load_streams(codec: CodecId)
    ensures
        streams_ok(load_plan(codec)),
{
    reveal(load_plan);
}

/// The serving plan: three streams (the host's is 2).
proof fn lemma_serve_streams(codec: CodecId)
    ensures
        streams_ok(serve_plan(codec)),
{
    reveal(serve_plan);
    reveal(ingress_units);
    reveal(body_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert forall|u: int| 0 <= u < 27 implies (#[trigger] (a + b)[u]).stream < 3 by {
        if u < 12 {
            assert((a + b)[u] == a[u]);
        } else {
            assert((a + b)[u] == b[u - 12]);
        }
    }
}

/// Both plans use three streams (the host's is 2), and every unit names one of them.
pub proof fn lemma_split_units_wf(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        units_wf(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_load_streams(codec);
    lemma_serve_streams(codec);
    assert(streams_ok(d.plans[0]) && streams_ok(d.plans[1]));
}

// ---------------------------------------------------------------- The source premises
/// The premises on the reference graph and the certificate: the reference graph is the model graph
/// (with weight lengths the cuts divide), both cuts are proper, and `expand` gives the seven nodes
/// of the reference graph their nodes of the optimized graph.
pub open spec fn split_source_ok(g1: OperatorGraph, p: WeightCuts) -> bool {
    &&& is_model(g1, p)
    &&& split_ok(p)
    &&& expands_full(g1, full_cert(p))
}

// ---------------------------------------------------------------- Tiles fit their buffers
/// Arguments that fit the serving frame set every shape parameter to its pinned value and the batch
/// to `cap`.
pub proof fn lemma_serve_params(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
    ensures
        forall|q: ParamId|
            is_serve_param(q) && q != p_b() ==> #[trigger] args.ints.contains_key(q) && args.ints[q]
                == shape_value(z, q),
        args.ints.contains_key(p_b()) && args.ints[p_b()] == z.cap,
{
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    assert forall|q: ParamId|
        is_serve_param(q) && q != p_b() implies #[trigger] args.ints.contains_key(q) && args.ints[q]
        == shape_value(z, q) by {
        assert(serve_frame(z).params.contains_key(q));
    }
    assert(serve_frame(z).params.contains_key(p_b()));
}

} // verus!
