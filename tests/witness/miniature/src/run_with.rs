//! The concrete runs: `b1_run()` (request 0 overflows in the attention chain) and
//! `b1_run_with(true)` (both requests clean), the runs the witnesses read.
//!
//! Record `k` runs step `k` (plans 0, 1, 2, 2), and the trace is the submission order: records 0,
//! 1, 2, 3, each event by event. Nothing overlaps. So op `n` of the trace is serial event `n`, and
//! its memories are the record event's.
//!
//! Memory. Every byte is initialized. Every buffer holds, from the start, the value its writer
//! stores (so a writer stores the bytes it finds), except the in-place AllReduce buffer of each
//! decode step, which holds rank `r`'s partial sum until that step's AllReduce runs and the full
//! sum after. `b1_img(clean, a2, a3)` is the memory with the AllReduce of step 2 (`a2`) and of step
//! 3 (`a3`) done or not; serial position `n` is `b1_img(clean, n >= 17, n >= 34)` (the AllReduce is
//! event 12 of a decode record).
//!
//! So no kernel but the AllReduce changes a byte: the run would not notice a missing write. It
//! shows that the premises can hold together, not that they catch an error.
//!
//! Byte layout: device `r < 2`, offset `4096 * kind + 256 * slot + off` (layout's stripes). Dense
//! element `e` is bytes `off = 2e, 2e + 1` (BF16 little-endian, `run_vals`); a KV page `p` element
//! `e` is `off = 16p + 2e` of slot 0; a page-table word `j` is `off = 4j`; the status word is 4
//! bytes at `off = 0`.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::run::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use crate::contracts::*;
use crate::deployment::*;
use crate::layout::*;
use crate::run::*;
use crate::steps::*;
use crate::model::*;
use crate::run_vals::*;
use crate::terms::*;
use crate::log::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Values
/// The two elements of a 2-vector, by element.
pub open spec fn b1_v2(e: nat, a: nat, b: nat) -> nat {
    if e == 0 {
        a
    } else if e == 1 {
        b
    } else {
        0
    }
}

/// The 2x2 identity, row-major.
pub open spec fn b1_eye(e: nat) -> nat {
    if e == 0 || e == 3 {
        b1_c_one()
    } else {
        0
    }
}

/// Step `s`'s token (`clean` picks request 0's clean token).
#[verifier::opaque]
pub open spec fn b1_tok_bits(clean: bool, s: nat, e: nat) -> nat {
    if s == 1 {
        b1_v2(e, b1_c_one(), b1_c_half())
    } else if s == 2 {
        if clean {
            b1_v2(e, b1_c_one(), b1_c_half())
        } else {
            b1_v2(e, b1_c_2p67(), b1_c_one())
        }
    } else if s == 3 {
        b1_v2(e, b1_c_half(), b1_c_one())
    } else {
        0
    }
}

/// Request 0 overflows at step 2 in the overflow run.
pub open spec fn b1_faulted(clean: bool, s: nat) -> bool {
    !clean && s == 2
}

/// `q = x1 * table`.
#[verifier::opaque]
pub open spec fn b1_q_bits(clean: bool, s: nat, e: nat) -> nat {
    if s == 2 {
        if clean {
            b1_v2(e, b1_c_one(), b1_c_quarter())
        } else {
            b1_v2(e, b1_c_2p67(), b1_c_half())
        }
    } else if s == 3 {
        b1_v2(e, b1_c_half(), b1_c_half())
    } else {
        0
    }
}

/// The attention output.
#[verifier::opaque]
pub open spec fn b1_att_bits(clean: bool, s: nat, e: nat) -> nat {
    if b1_faulted(clean, s) {
        b1_v2(e, b1_c_nan(), b1_c_nan())
    } else if s == 2 {
        b1_v2(e, b1_c_9_4(), b1_c_9_8())
    } else if s == 3 {
        b1_v2(e, b1_c_9_8(), b1_c_9_8())
    } else {
        0
    }
}

/// `act = relu(tok + att)` (and the full AllReduce sum and the logits, which equal it with identity
/// weights).
#[verifier::opaque]
pub open spec fn b1_act_bits(clean: bool, s: nat, e: nat) -> nat {
    if b1_faulted(clean, s) {
        b1_v2(e, b1_c_nan(), b1_c_nan())
    } else if s == 2 {
        b1_v2(e, b1_c_13_4(), b1_c_13_8())
    } else if s == 3 {
        b1_v2(e, b1_c_13_8(), b1_c_17_8())
    } else {
        0
    }
}

/// Rank `r`'s partial sum: `act[r]` at element `r`, zero elsewhere.
pub open spec fn b1_part_bits(clean: bool, s: nat, r: nat, e: nat) -> nat {
    if b1_faulted(clean, s) {
        b1_v2(e, b1_c_nan(), b1_c_nan())
    } else if e == r {
        b1_act_bits(clean, s, e)
    } else {
        0
    }
}

/// The argmax token.
#[verifier::opaque]
pub open spec fn b1_next_bits(clean: bool, s: nat) -> nat {
    if b1_faulted(clean, s) {
        b1_c_nan()
    } else if s == 2 {
        b1_c_zero()
    } else if s == 3 {
        b1_c_one()
    } else {
        0
    }
}

/// The KV value of page `p` (page 0 = the prefix step 1, page 1 = step 2, page 2 = step 3): the
/// step's token.
pub open spec fn b1_kv_bits(clean: bool, p: nat, e: nat) -> nat {
    b1_tok_bits(clean, p + 1, e)
}

/// The BF16 pattern of dense element `e` of buffer kind `kind`, rank `r`, slot `slot`; `done` says
/// whether that slot's AllReduce ran.
#[verifier::opaque]
pub open spec fn b1_val(clean: bool, done: bool, kind: nat, r: nat, slot: SlotNo, e: nat) -> nat {
    if kind == kind_tok() {
        b1_tok_bits(clean, slot.0, e)
    } else if kind == kind_w_norm() && slot.0 == 0 {
        b1_v2(e, b1_c_one(), b1_c_one())
    } else if (kind == kind_w_attn() || kind == kind_w_mlp() || kind == kind_w_head()) && slot.0
        == 0 {
        b1_eye(e)
    } else if kind == kind_table() && slot.0 == 0 && r == 1 {
        // Rank 0's stripe of this kind is the prefix's page word, 0.
        b1_v2(e, b1_c_one(), b1_c_half())
    } else if kind == kind_x() {
        b1_tok_bits(clean, slot.0, e)
    } else if kind == kind_q() {
        b1_q_bits(clean, slot.0, e)
    } else if kind == kind_att() {
        b1_att_bits(clean, slot.0, e)
    } else if kind == kind_act() || kind == kind_log() {
        b1_act_bits(clean, slot.0, e)
    } else if kind == kind_ar() {
        if done {
            b1_act_bits(clean, slot.0, e)
        } else {
            b1_part_bits(clean, slot.0, r, e)
        }
    } else if (kind == kind_next() || kind == kind_next_host()) && e == 0 {
        b1_next_bits(clean, slot.0)
    } else {
        0
    }
}

// ---------------------------------------------------------------- Bytes
/// The byte at `off` of kind `kind`'s stripe `slot` on rank `r`.
#[verifier::opaque]
pub open spec fn b1_stripe_byte(
    clean: bool,
    a2: bool,
    a3: bool,
    r: nat,
    kind: nat,
    slot: SlotNo,
    off: nat,
) -> u8 {
    if kind == kind_pt() {
        if off == 4 && slot.0 == 2 {
            1u8
        } else if off == 4 && slot.0 == 3 {
            2u8
        } else {
            0u8
        }
    } else if kind == kind_kv() {
        if slot.0 == 0 && off < 48 {
            let bits = b1_kv_bits(clean, off / 16, (off % 16) / 2);
            if off % 2 == 0 {
                b1_lo(bits)
            } else {
                b1_hi(bits)
            }
        } else {
            0u8
        }
    } else if kind == kind_status() {
        if b1_faulted(clean, slot.0) && off == 0 {
            1u8
        } else {
            0u8
        }
    } else {
        let done = (slot.0 == 2 && a2) || (slot.0 == 3 && a3);
        let bits = b1_val(clean, done, kind, r, slot, off / 2);
        if off % 2 == 0 {
            b1_lo(bits)
        } else {
            b1_hi(bits)
        }
    }
}

#[verifier::opaque]
pub open spec fn b1_byte(clean: bool, a2: bool, a3: bool, x: Addr) -> u8 {
    if x.device.0 < 2 && 0 <= b1_dev_off(x) {
        let o = b1_dev_off(x) as nat;
        b1_stripe_byte(
            clean,
            a2,
            a3,
            x.device.0,
            o / 4096,
            SlotNo((o % 4096) / 256),
            (o % 4096) % 256,
        )
    } else if x.device == b1_host_dev() && 0 <= b1_dev_off(x) && (b1_dev_off(x) as nat) / 4096
        == kind_next_host() {
        // The host holds only the emitted-token copies (one stripe a step).
        let o = b1_dev_off(x) as nat;
        b1_stripe_byte(
            clean,
            a2,
            a3,
            0,
            kind_next_host(),
            SlotNo((o % 4096) / 256),
            (o % 4096) % 256,
        )
    } else {
        0u8
    }
}

/// The run's memory with the AllReduce of step 2 (`a2`) and of step 3 (`a3`) done or not. Every
/// byte initialized.
#[verifier::opaque]
pub open spec fn b1_img(clean: bool, a2: bool, a3: bool) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| b1_byte(clean, a2, a3, x)) }
}

pub proof fn lemma_b1_img(clean: bool, a2: bool, a3: bool, x: Addr)
    ensures
        b1_img(clean, a2, a3).bytes.contains_key(x),
        b1_img(clean, a2, a3).bytes[x] == b1_byte(clean, a2, a3, x),
{
    reveal(b1_img);
}

/// The byte at `off` of buffer `b`'s stripe in slot `slot`: its address decomposes into kind, slot
/// and offset.
pub proof fn lemma_b1_byte_at(clean: bool, a2: bool, a3: bool, b: BufferId, slot: SlotNo, off: nat)
    requires
        b.0 < b1_nbuf(),
        slot.0 < b1_slots(),
        off < 256,
    ensures
        b1_byte(clean, a2, a3, addr_plus(b1_base(b, slot.0), off as int)) == b1_stripe_byte(
            clean,
            a2,
            a3,
            b1_rank(b),
            b1_kind(b),
            SlotNo(b1_slot(b, slot.0)),
            off,
        ),
{
    reveal(b1_byte);
    let k = b1_kind(b);
    let sl = b1_slot(b, slot.0);
    let o = 4096 * k + 256 * sl + off;
    assert(b1_dev_off(addr_plus(b1_base(b, slot.0), off as int)) == o);
    assert(sl < 16);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        o as int,
        4096,
        k as int,
        (256 * sl + off) as int,
    );
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (256 * sl + off) as int,
        256,
        sl as int,
        off as int,
    );
}

/// Whether slot `slot`'s AllReduce ran in `b1_img(_, a2, a3)`.
pub open spec fn b1_done(a2: bool, a3: bool, slot: SlotNo) -> bool {
    (slot.0 == 2 && a2) || (slot.0 == 3 && a3)
}

/// A dense element of the image decodes to its table value (the `b1_vec_elem_is` form).
pub proof fn lemma_b1_img_dense(clean: bool, a2: bool, a3: bool, b: BufferId, s: nat, e: int)
    requires
        b.0 < b1_nbuf(),
        s < b1_slots(),
        0 <= e < 128,
        b1_kind(b) != kind_pt() && b1_kind(b) != kind_kv() && b1_kind(b) != kind_status(),
    ensures
        b1_vec_elem_is(
            b1_img(clean, a2, a3),
            s,
            b,
            e,
            b1_dec(
                b1_val(
                    clean,
                    b1_done(a2, a3, SlotNo(b1_slot(b, s))),
                    b1_kind(b),
                    b1_rank(b),
                    SlotNo(b1_slot(b, s)),
                    e as nat,
                ),
            ),
        ),
{
    reveal(b1_stripe_byte);
    let base = b1_base(b, s);
    let a = addr_plus(base, 2 * e);
    assert(addr_plus(a, 1) == addr_plus(base, 2 * e + 1));
    lemma_b1_byte_at(clean, a2, a3, b, SlotNo(s), (2 * e) as nat);
    lemma_b1_byte_at(clean, a2, a3, b, SlotNo(s), (2 * e + 1) as nat);
    lemma_b1_img(clean, a2, a3, a);
    lemma_b1_img(clean, a2, a3, addr_plus(a, 1));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(2 * e, 2, e, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(2 * e + 1, 2, e, 1);
}

/// A KV page element of the image (rank 0's pool, page `p < 3`) decodes to that page's token value.
pub proof fn lemma_b1_img_page(clean: bool, a2: bool, a3: bool, s: nat, p: int, e: int)
    requires
        s < b1_slots(),
        0 <= p < 3,
        0 <= e < 8,
    ensures
        b1_page_elem_is(
            b1_img(clean, a2, a3),
            s,
            p,
            e,
            b1_dec(b1_kv_bits(clean, p as nat, e as nat)),
        ),
{
    reveal(b1_stripe_byte);
    let b = b1_b_kv(0);
    let base = b1_base(b, s);
    let off = 16 * p + 2 * e;
    let a = addr_plus(base, off);
    assert(b1_kind(b) == kind_kv() && b1_rank(b) == 0 && b1_slot(b, s) == 0);
    assert(addr_plus(a, 1) == addr_plus(base, off + 1));
    lemma_b1_byte_at(clean, a2, a3, b, SlotNo(s), off as nat);
    lemma_b1_byte_at(clean, a2, a3, b, SlotNo(s), (off + 1) as nat);
    lemma_b1_img(clean, a2, a3, a);
    lemma_b1_img(clean, a2, a3, addr_plus(a, 1));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 16, p, 2 * e);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 1, 16, p, 2 * e + 1);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(2 * e, 2, e, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(2 * e + 1, 2, e, 1);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 2, 8 * p + e, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 1, 2, 8 * p + e, 1);
}

/// One page-table word of the image.
pub proof fn lemma_b1_img_pt_word(clean: bool, a2: bool, a3: bool, step: nat, j: int)
    requires
        1 <= step <= 3,
        j == 0 || (j == 1 && step >= 2),
    ensures
        b1_pt_word_stored(b1_img(clean, a2, a3), 0, step, j),
{
    reveal(b1_stripe_byte);
    reveal(b1_pt_word_stored);
    let b = b1_b_pt(0);
    let base = b1_base(b, step);
    assert(b1_kind(b) == kind_pt() && b1_rank(b) == 0 && b1_slot(b, step) == step);
    assert forall|k: int| 0 <= k < 4 implies #[trigger] b1_img(clean, a2, a3).bytes.contains_key(
        addr_plus(addr_plus(base, 4 * j), k),
    ) && b1_img(clean, a2, a3).bytes[addr_plus(addr_plus(base, 4 * j), k)] == if k == 0 {
        b1_page_byte(b1_pt_page(step, j))
    } else {
        0u8
    } by {
        assert(addr_plus(addr_plus(base, 4 * j), k) == addr_plus(base, 4 * j + k));
        lemma_b1_byte_at(clean, a2, a3, b, SlotNo(step), (4 * j + k) as nat);
        lemma_b1_img(clean, a2, a3, addr_plus(base, 4 * j + k));
    }
}

/// The image holds every step's page-table row on rank 0.
pub proof fn lemma_b1_img_pt_rows(clean: bool, a2: bool, a3: bool, step: nat)
    requires
        1 <= step <= 3,
    ensures
        b1_pt_row_stored(b1_img(clean, a2, a3), 0, step),
{
    lemma_b1_img_pt_word(clean, a2, a3, step, 0);
    if step >= 2 {
        lemma_b1_img_pt_word(clean, a2, a3, step, 1);
    }
}

// ---------------------------------------------------------------- Records and trace
/// The serial (and trace) position of event `t` of record `k`.
#[verifier::opaque]
pub open spec fn b1_sidx(k: nat, t: nat) -> nat {
    if k == 0 {
        t
    } else if k == 1 {
        1 + t
    } else if k == 2 {
        4 + t
    } else {
        21 + t
    }
}

/// The record of serial position `n`.
#[verifier::opaque]
pub open spec fn b1_srec(n: nat) -> nat {
    if n == 0 {
        0
    } else if n < 4 {
        1
    } else if n < 21 {
        2
    } else {
        3
    }
}

/// The event number of serial position `n` within its record.
#[verifier::opaque]
pub open spec fn b1_st(n: nat) -> nat {
    if n == 0 {
        0
    } else if n < 4 {
        (n - 1) as nat
    } else if n < 21 {
        (n - 4) as nat
    } else {
        (n - 21) as nat
    }
}

/// The memory before serial position `n`.
pub open spec fn b1_mem_at(clean: bool, n: nat) -> Mem {
    b1_img(clean, n >= 17, n >= 34)
}

/// Event `j` of unit `u` of record `k`: from the memory before its serial position to the memory
/// after it, loading its read footprint and storing its write extent.
pub open spec fn b1_run_event(clean: bool, k: nat, u: nat, j: nat) -> EventExecution {
    let ae = b1_unit_contract(k, u).events[j as int];
    let n = b1_sidx(k, b1_ev_index(k, u, j));
    EventExecution {
        m0: b1_mem_at(clean, n),
        m1: b1_mem_at(clean, n + 1),
        loads: views_footprint(b1_mem_at(clean, n), b1_args(k), ae.reads),
        stores: views_write_bytes(b1_mem_at(clean, n), b1_args(k), ae.writes),
    }
}

/// Step `s`'s token, as reals (model.rs's ingress).
pub open spec fn b1_tok_real(clean: bool, s: nat) -> Tensor {
    if clean {
        b1_token_clean_of(s)
    } else {
        b1_token_of(s)
    }
}

/// `q = x1 * table`, as reals.
pub open spec fn b1_q_real(clean: bool, s: nat) -> Tensor {
    seq![b1_tok_real(clean, s)[0], b1_tok_real(clean, s)[1] / 2real]
}

/// The attention output of a clean item, as reals.
pub open spec fn b1_att_real(s: nat) -> Tensor {
    if s == 2 {
        seq![9real / 4real, 9real / 8real]
    } else {
        seq![9real / 8real, 9real / 8real]
    }
}

/// `act` (the fused sum, the AllReduce sum and the logits) of a clean item, as reals.
pub open spec fn b1_act_real(s: nat) -> Tensor {
    if s == 2 {
        seq![13real / 4real, 13real / 8real]
    } else {
        seq![13real / 8real, 17real / 8real]
    }
}

/// Rank `r`'s partial sum of a clean item, as reals.
pub open spec fn b1_part_real(s: nat, r: nat) -> Tensor {
    if r == 0 {
        seq![b1_act_real(s)[0], 0real]
    } else {
        seq![0real, b1_act_real(s)[1]]
    }
}

/// The argmax token of a clean item.
pub open spec fn b1_next_real(s: nat) -> Tensor {
    if s == 2 {
        seq![0real]
    } else {
        seq![1real]
    }
}

/// The one body value of unit `u` of record `k` (item 0, body node 0), or of both fused nodes.
#[verifier::opaque]
pub open spec fn b1_body0(clean: bool, k: nat, u: nat) -> Tensor {
    if k == 0 {
        seq![1real, 1real / 2real]
    } else if (k == 1 && (u == 1 || u == 2)) || (k >= 2 && (u == 1 || u == 2 || u == 3)) {
        b1_tok_real(clean, k)
    } else if b1_faulted(clean, k) && u >= 6 {
        seq![0real, 0real]
    } else if u == 4 {
        b1_q_real(clean, k)
    } else if u == 6 {
        b1_att_real(k)
    } else if u == 7 || u == 11 || u == 12 {
        b1_act_real(k)
    } else if u == 9 {
        b1_part_real(k, 0)
    } else if u == 10 {
        b1_part_real(k, 1)
    } else if u == 13 {
        b1_next_real(k)
    } else {
        seq![0real, 0real]
    }
}

/// The body values of unit `u` of record `k`: item 0, body node 0 (and body node 1 of the fused
/// unit, the same sum: relu leaves it unchanged).
pub open spec fn b1_body_vals(clean: bool, k: nat, u: nat) -> IMap<(int, int), Tensor> {
    IMap::new(
        |key: (int, int)| key.0 == 0 && (key.1 == 0 || (key.1 == 1 && k >= 2 && u == 7)),
        |key: (int, int)| b1_body0(clean, k, u),
    )
}

pub open spec fn b1_run_unit_event(clean: bool, k: nat, u: nat) -> UnitEvent {
    UnitEvent {
        args: b1_args(k),
        events: Seq::new(b1_ev_count(k, u), |j: int| b1_run_event(clean, k, u, j as nat)),
        body_values: b1_body_vals(clean, k, u),
    }
}

pub open spec fn b1_run_record(clean: bool, k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: seq![StepId(k)],
        plan: b1_plan_idx(k),
        args: b1_args(k),
        names: b1_names(k),
        units: Seq::new(b1_n_units(k), |u: int| b1_run_unit_event(clean, k, u as nat)),
    }
}

/// Trace position `n`: serial event `n`.
#[verifier::opaque]
pub open spec fn b1_run_trace_op(clean: bool, n: nat) -> DeviceOp {
    let k = b1_srec(n);
    let (u, j) = b1_ev_at(k, b1_st(n));
    DeviceOp {
        step: k,
        plan: b1_plan_idx(k),
        unit: u,
        local: j,
        sent: b1_op_sent(clean, n),
        staged: None,
        event: b1_run_event(clean, k, u, j),
        unfinished: ISet::empty(),
    }
}

/// The host unit (decode unit 15) of record `k`, which reads the token that record emits, in host
/// memory.
pub open spec fn b1_read_of(k: nat) -> EventRef {
    EventRef { step: k, unit: 15, local: 0 }
}

/// The emissions: request 1's next token (step 3), and in the clean run request 0's too (step 2,
/// first).
pub open spec fn b1_emitted(clean: bool) -> Seq<Emission> {
    let e3 = Emission {
        value: ValueId { step: StepId(3), node: b1_n_next() },
        out: seq![1real],
        invocation: 3,
        via: 0,
        read: b1_read_of(3),
    };
    if clean {
        seq![
            Emission {
                value: ValueId { step: StepId(2), node: b1_n_next() },
                out: seq![0real],
                invocation: 2,
                via: 0,
                read: b1_read_of(2),
            },
            e3,
        ]
    } else {
        seq![e3]
    }
}

/// The device memory the run was given: one allocation on each GPU, its whole address range.
pub open spec fn b1_given() -> Seq<(DeviceId, int, nat)> {
    seq![(b1_dev(0), 0int, 131072nat), (b1_dev(1), 131072int, 131072nat)]
}

/// The concrete run: `clean` picks the ingress (`b1_ingress_clean()` or `b1_ingress()`). Opaque;
/// read through `lemma_b1_run_with`.
#[verifier::opaque]
pub open spec fn b1_run_with(clean: bool) -> Run {
    Run {
        step_graph: b1_step_graph(),
        invocations: Seq::new(4, |k: int| b1_run_record(clean, k as nat)),
        ingress: if clean {
            b1_ingress_clean()
        } else {
            b1_ingress()
        },
        weights: b1_weights(),
        engine_fed: ISet::empty(),
        emitted: b1_emitted(clean),
        trace: DeviceTrace {
            mem0: b1_mem_at(clean, 0),
            ops: Seq::new(38, |n: int| b1_run_trace_op(clean, n as nat)),
        },
        logs: b1_logs(clean),
        sid: b1_sid(),
        given: b1_given(),
        captured: IMap::empty(),
    }
}

/// Request 0 overflows in the attention chain; request 1 is clean and emitted.
pub open spec fn b1_run() -> Run {
    b1_run_with(false)
}

pub proof fn lemma_b1_run_with(clean: bool)
    ensures
        b1_run_with(clean).step_graph == b1_step_graph(),
        b1_run_with(clean).invocations.len() == 4,
        forall|k: int|
            0 <= k < 4 ==> #[trigger] b1_run_with(clean).invocations[k] == b1_run_record(
                clean,
                k as nat,
            ),
        b1_run_with(clean).ingress == (if clean {
            b1_ingress_clean()
        } else {
            b1_ingress()
        }),
        b1_run_with(clean).weights == b1_weights(),
        b1_run_with(clean).emitted == b1_emitted(clean),
        b1_run_with(clean).trace.mem0 == b1_mem_at(clean, 0),
        b1_run_with(clean).trace.ops.len() == 38,
        forall|n: int|
            0 <= n < 38 ==> #[trigger] b1_run_with(clean).trace.ops[n] == b1_run_trace_op(
                clean,
                n as nat,
            ),
{
    reveal(b1_run_with);
}

/// The concrete run's unquantified fields.
pub proof fn lemma_b1_rw_fields(clean: bool)
    ensures
        b1_run_with(clean).step_graph == b1_step_graph(),
        b1_run_with(clean).invocations.len() == 4,
        b1_run_with(clean).ingress == (if clean {
            b1_ingress_clean()
        } else {
            b1_ingress()
        }),
        b1_run_with(clean).weights == b1_weights(),
        b1_run_with(clean).emitted == b1_emitted(clean),
{
    reveal(b1_run_with);
}

/// A concrete record's fields other than its units.
pub proof fn lemma_b1_run_record_fields(clean: bool, k: nat)
    ensures
        b1_run_record(clean, k).steps == seq![StepId(k)],
        b1_run_record(clean, k).plan == b1_plan_idx(k),
        b1_run_record(clean, k).args == b1_args(k),
        b1_run_record(clean, k).names == b1_names(k),
{
}

/// The decode plan's exit facts and every plan's entry facts.
pub proof fn lemma_b1_decode_plan()
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[2].exit == b1_decode_exit(),
        b1_deployment().plans[2].entry == b1_decode_entry(),
        b1_deployment().plans[1].entry == b1_prefill_entry(),
        b1_deployment().plans[0].entry == b1_load_entry(),
{
    lemma_b1_deployment();
}

/// Record `k` of a concrete run.
pub proof fn lemma_b1_rw_step(clean: bool, k: int)
    requires
        0 <= k < 4,
    ensures
        b1_run_with(clean).invocations[k] == b1_run_record(clean, k as nat),
{
    reveal(b1_run_with);
}

pub proof fn lemma_b1_sidx(k: nat, t: nat)
    requires
        k < 4,
        t < b1_n_events(k),
    ensures
        b1_sidx(k, t) < 38,
        b1_srec(b1_sidx(k, t)) == k,
        b1_st(b1_sidx(k, t)) == t,
{
    reveal(b1_sidx);
    reveal(b1_srec);
    reveal(b1_st);
}

pub proof fn lemma_b1_sidx_inv(n: nat)
    requires
        n < 38,
    ensures
        b1_srec(n) < 4,
        b1_st(n) < b1_n_events(b1_srec(n)),
        b1_sidx(b1_srec(n), b1_st(n)) == n,
{
    reveal(b1_sidx);
    reveal(b1_srec);
    reveal(b1_st);
}

// ---------------------------------------------------------------- Where two images differ
/// The value table reads the AllReduce flag only for the AllReduce kind, and only at elements 0
/// and 1.
pub proof fn lemma_b1_val_flag(
    clean: bool,
    d1: bool,
    d2: bool,
    kind: nat,
    r: nat,
    slot: SlotNo,
    e: nat,
)
    requires
        kind != kind_ar() || e >= 2,
    ensures
        b1_val(clean, d1, kind, r, slot, e) == b1_val(clean, d2, kind, r, slot, e),
{
    reveal(b1_act_bits);
    reveal(b1_val);
}

/// A stripe byte reads the flags only in an AllReduce buffer's first four bytes.
pub proof fn lemma_b1_stripe_flag(
    clean: bool,
    a2: bool,
    a3: bool,
    b2: bool,
    b3: bool,
    r: nat,
    kind: nat,
    slot: SlotNo,
    off: nat,
)
    requires
        !(kind == kind_ar() && b1_done(a2, a3, slot) != b1_done(b2, b3, slot) && off < 4),
    ensures
        b1_stripe_byte(clean, a2, a3, r, kind, slot, off) == b1_stripe_byte(
            clean,
            b2,
            b3,
            r,
            kind,
            slot,
            off,
        ),
{
    reveal(b1_stripe_byte);
    if kind != kind_pt() && kind != kind_kv() && kind != kind_status() {
        if b1_done(a2, a3, slot) != b1_done(b2, b3, slot) {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(off as int, 2);
            lemma_b1_val_flag(
                clean,
                b1_done(a2, a3, slot),
                b1_done(b2, b3, slot),
                kind,
                r,
                slot,
                off / 2,
            );
        }
    }
}

/// Two images differ at `x` only on a GPU, in the first four bytes of an AllReduce stripe whose
/// flag differs.
pub proof fn lemma_diff_parts(clean: bool, a2: bool, a3: bool, b2: bool, b3: bool, x: Addr)
    requires
        b1_byte(clean, a2, a3, x) != b1_byte(clean, b2, b3, x),
    ensures
        x.device.0 < 2 && 0 <= b1_dev_off(x),
        ({
            let o = b1_dev_off(x) as nat;
            let slot = (o % 4096) / 256;
            &&& o / 4096 == kind_ar() && b1_done(a2, a3, SlotNo(slot)) != b1_done(
                b2,
                b3,
                SlotNo(slot),
            ) && (o % 4096) % 256 < 4
            &&& o == 4096 * kind_ar() + 256 * slot + (o % 4096) % 256
        }),
{
    reveal(b1_byte);
    let o = b1_dev_off(x) as nat;
    let (kind, slot, off) = (o / 4096, (o % 4096) / 256, (o % 4096) % 256);
    let r = if x.device.0 < 2 {
        x.device.0
    } else {
        0
    };
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(o as int, 4096);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod((o % 4096) as int, 256);
    if !(kind == kind_ar() && b1_done(a2, a3, SlotNo(slot)) != b1_done(b2, b3, SlotNo(slot)) && off
        < 4) {
        lemma_b1_stripe_flag(clean, a2, a3, b2, b3, r, kind, SlotNo(slot), off);
    }
}

/// Two images that agree on which AllReduce ran in slot `x`'s stripe agree at `x`; where they
/// differ, `x` is one of the four bytes of an AllReduce buffer's two elements in a slot whose
/// AllReduce flag differs.
pub proof fn lemma_b1_img_diff(clean: bool, a2: bool, a3: bool, b2: bool, b3: bool, x: Addr)
    requires
        b1_byte(clean, a2, a3, x) != b1_byte(clean, b2, b3, x),
    ensures
        x.device.0 < 2,
        exists|s: nat, off: int|
            #![trigger addr_plus(b1_base(b1_b_ar(x.device.0), s), off)]
            (s == 2 || s == 3) && b1_done(a2, a3, SlotNo(s)) != b1_done(b2, b3, SlotNo(s)) && 0
                <= off < 4 && x == addr_plus(b1_base(b1_b_ar(x.device.0), s), off),
{
    lemma_diff_parts(clean, a2, a3, b2, b3, x);
    let o = b1_dev_off(x) as nat;
    let (slot, off) = ((o % 4096) / 256, (o % 4096) % 256);
    assert(slot == 2 || slot == 3) by {
        reveal(b1_done);
    }
    assert(b1_base(b1_b_ar(x.device.0), slot) == (Addr {
        device: x.device,
        offset: (b1_dev_base(x.device) + 4096 * kind_ar() + 256 * slot) as int,
    })) by {
        reveal(b1_base);
        assert(b1_kind(b1_b_ar(x.device.0)) == kind_ar() && b1_rank(b1_b_ar(x.device.0))
            == x.device.0);
    }
    assert(x == addr_plus(b1_base(b1_b_ar(x.device.0), slot), off as int));
}

/// The memory changes only at the AllReduce events (serial 16 and 33).
pub proof fn lemma_b1_mem_same(clean: bool, n: nat)
    requires
        n != 16 && n != 33,
    ensures
        b1_mem_at(clean, n + 1) == b1_mem_at(clean, n),
{
}

/// The AllReduce's writes (only that field of its contract).
pub proof fn lemma_b1_ar_writes()
    ensures
        b1_k_allreduce().events.len() == 1,
        b1_k_allreduce().events[0].writes == seq![b1_v_ar(0, 2), b1_v_ar(1, 2)],
{
    lemma_b1_k_allreduce();
}

/// The first four bytes of rank `r`'s AllReduce buffer in step `k` are in its dense view's write
/// extent.
pub proof fn lemma_b1_ar_vwb(m: Mem, k: nat, r: nat, off: int)
    requires
        k < 4,
        r < 2,
        0 <= off < 4,
    ensures
        view_write_bytes(m, b1_args(k), b1_v_ar(r, 2)).contains(
            addr_plus(b1_base(b1_b_ar(r), k), off),
        ),
{
    let args = b1_args(k);
    let b = b1_b_ar(r);
    let v = b1_v_ar(r, 2);
    lemma_b1_args(k);
    assert(args.base.contains_key(b) && args.base[b] == b1_base(b, k));
    let e = off / 2;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(off, 2);
    let pt = seq![0int, 0int, e];
    lemma_b1_vec_point(m, args, b, 2, pt);
    lemma_b1_v_vec_units(b, 2);
    lemma_b1_cell_at(m, args, b, pt);
    let x = addr_plus(b1_base(b, k), off);
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, v.write_units).contains(x));
}

/// The first four bytes of rank `r`'s AllReduce buffer in decode step `k` are in the AllReduce
/// event's write extent.
pub proof fn lemma_b1_ar_stored(m: Mem, k: nat, r: nat, off: int)
    requires
        2 <= k <= 3,
        r < 2,
        0 <= off < 4,
    ensures
        views_write_bytes(m, b1_args(k), b1_unit_contract(k, 11).events[0].writes).contains(
            addr_plus(b1_base(b1_b_ar(r), k), off),
        ),
{
    reveal(b1_contract_of);
    lemma_b1_unit_contract(k, 11);
    lemma_b1_ar_writes();
    lemma_b1_ar_vwb(m, k, r, off);
    let ws = b1_unit_contract(k, 11).events[0].writes;
    assert(ws[r as int] == b1_v_ar(r, 2));
}

/// Each trace op changes memory only inside its stores: the memories before and after serial
/// position `n` agree outside op `n`'s write extent.
pub proof fn lemma_b1_mem_step(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        agree_on(
            b1_mem_at(clean, n),
            b1_mem_at(clean, n + 1),
            b1_run_trace_op(clean, n).event.stores.complement(),
        ),
{
    reveal(b1_run_trace_op);
    reveal(b1_srec);
    reveal(b1_st);
    if n != 16 && n != 33 {
        lemma_b1_mem_same(clean, n);
    } else {
        let k: nat = if n == 16 {
            2
        } else {
            3
        };
        lemma_b1_sidx_inv(n);
        assert(b1_srec(n) == k && b1_st(n) == 12);
        assert(b1_ev_at(k, 12) == (11nat, 0nat));
        assert(b1_ev_index(k, 11, 0) == 12);
        let st = b1_run_trace_op(clean, n).event.stores;
        assert forall|x: Addr| #[trigger] st.complement().contains(x) implies (b1_mem_at(
            clean,
            n,
        ).bytes.contains_key(x) <==> b1_mem_at(clean, n + 1).bytes.contains_key(x)) && (b1_mem_at(
            clean,
            n,
        ).bytes.contains_key(x) ==> b1_mem_at(clean, n).bytes[x] == b1_mem_at(
            clean,
            n + 1,
        ).bytes[x]) by {
            lemma_b1_img(clean, n >= 17, n >= 34, x);
            lemma_b1_img(clean, n + 1 >= 17, n + 1 >= 34, x);
            if b1_byte(clean, n >= 17, n >= 34, x) != b1_byte(clean, n + 1 >= 17, n + 1 >= 34, x) {
                lemma_b1_img_diff(clean, n >= 17, n >= 34, n + 1 >= 17, n + 1 >= 34, x);
                let (s, off) = choose|s: nat, off: int|
                    #![trigger addr_plus(b1_base(b1_b_ar(x.device.0), s), off)]
                    (s == 2 || s == 3) && b1_done(n >= 17, n >= 34, SlotNo(s)) != b1_done(
                        n + 1 >= 17,
                        n + 1 >= 34,
                        SlotNo(s),
                    ) && 0 <= off < 4 && x == addr_plus(b1_base(b1_b_ar(x.device.0), s), off);
                assert(s == k);
                lemma_b1_ar_stored(b1_mem_at(clean, n), k, x.device.0, off);
            }
        }
    }
}

// ---------------------------------------------------------------- Records of the concrete runs
/// Consecutive events of a record are consecutive serial positions.
pub proof fn lemma_b1_ev_index_next(k: nat, u: nat)
    requires
        k < 4,
        u < b1_n_units(k),
    ensures
        u + 1 < b1_n_units(k) ==> b1_ev_index(k, u, (b1_ev_count(k, u) - 1) as nat) + 1
            == b1_ev_index(k, u + 1, 0),
        u + 1 == b1_n_units(k) ==> b1_ev_index(k, u, (b1_ev_count(k, u) - 1) as nat) + 1
            == b1_n_events(k),
        b1_ev_count(k, u) == 2 ==> b1_ev_index(k, u, 0) + 1 == b1_ev_index(k, u, 1),
        b1_ev_index(k, 0, 0) == 0,
{
}

pub proof fn lemma_b1_sidx_next(k: nat, t: nat)
    requires
        k < 4,
    ensures
        b1_sidx(k, t) + 1 == b1_sidx(k, t + 1),
        k < 3 ==> b1_sidx(k, b1_n_events(k)) == b1_sidx(k + 1, 0),
{
    reveal(b1_sidx);
}

/// One unit of a concrete record: its arguments and its events run back to back; its entry and exit
/// memories.
pub proof fn lemma_b1_run_unit_event(clean: bool, k: nat, u: nat)
    requires
        k < 4,
        u < b1_n_units(k),
    ensures
        b1_run_unit_event(clean, k, u).args == b1_args(k),
        event_chain_ok(b1_run_unit_event(clean, k, u)),
        entry(b1_run_unit_event(clean, k, u)) == b1_mem_at(clean, b1_sidx(k, b1_ev_index(k, u, 0))),
        exit(b1_run_unit_event(clean, k, u)) == b1_mem_at(
            clean,
            b1_sidx(k, b1_ev_index(k, u, (b1_ev_count(k, u) - 1) as nat)) + 1,
        ),
{
    let ue = b1_run_unit_event(clean, k, u);
    lemma_b1_ev_index_next(k, u);
    lemma_b1_sidx_next(k, b1_ev_index(k, u, 0));
    assert(ue.events[0] == b1_run_event(clean, k, u, 0));
    assert(ue.events.last() == b1_run_event(clean, k, u, (b1_ev_count(k, u) - 1) as nat));
    if b1_ev_count(k, u) == 2 {
        assert(ue.events[1] == b1_run_event(clean, k, u, 1));
    }
}

/// A concrete record's shape (`execution::plan_verifier::invocation_shape_ok`).
pub proof fn lemma_b1_rw_shape(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        invocation_shape_ok(b1_deployment(), b1_run_record(clean, k)),
{
    let r = b1_run_record(clean, k);
    lemma_b1_unit_contract(k, 0);
    assert forall|u: int| 0 <= u < r.units.len() implies (#[trigger] r.units[u]).args == r.args
        && event_chain_ok(r.units[u]) by {
        assert(r.units[u] == b1_run_unit_event(clean, k, u as nat));
        lemma_b1_run_unit_event(clean, k, u as nat);
    }
    assert forall|u: int| 0 <= u < r.units.len() - 1 implies exit(#[trigger] r.units[u]) == entry(
        r.units[u + 1],
    ) by {
        assert(r.units[u] == b1_run_unit_event(clean, k, u as nat));
        assert(r.units[u + 1] == b1_run_unit_event(clean, k, (u + 1) as nat));
        lemma_b1_run_unit_event(clean, k, u as nat);
        lemma_b1_run_unit_event(clean, k, (u + 1) as nat);
        lemma_b1_ev_index_next(k, u as nat);
        lemma_b1_sidx_next(k, b1_ev_index(k, u as nat, (b1_ev_count(k, u as nat) - 1) as nat));
    }
}

/// A concrete record's entry and exit memories.
pub proof fn lemma_b1_rw_ends(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        invocation_entry(b1_run_record(clean, k)) == b1_mem_at(clean, b1_sidx(k, 0)),
        invocation_exit(b1_run_record(clean, k)) == b1_mem_at(clean, b1_sidx(k, b1_n_events(k))),
{
    let r = b1_run_record(clean, k);
    let last = (b1_n_units(k) - 1) as nat;
    assert(r.units[0] == b1_run_unit_event(clean, k, 0));
    assert(r.units.last() == b1_run_unit_event(clean, k, last));
    lemma_b1_run_unit_event(clean, k, 0);
    lemma_b1_run_unit_event(clean, k, last);
    lemma_b1_ev_index_next(k, 0);
    lemma_b1_ev_index_next(k, last);
    lemma_b1_sidx_next(k, b1_ev_index(k, last, (b1_ev_count(k, last) - 1) as nat));
}

/// One concrete record: it runs step `k` only, its shape, its entry and exit memories, and its
/// names.
pub proof fn lemma_b1_rw_rec(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        b1_run_with(clean).invocations[k as int] == b1_run_record(clean, k),
        b1_run_record(clean, k).steps == seq![StepId(k)],
        invocation_shape_ok(b1_deployment(), b1_run_record(clean, k)),
        invocation_entry(b1_run_record(clean, k)) == b1_mem_at(clean, b1_sidx(k, 0)),
        invocation_exit(b1_run_record(clean, k)) == b1_mem_at(clean, b1_sidx(k, b1_n_events(k))),
        forall|key: ItemKey| #[trigger]
            b1_run_record(clean, k).names.contains_key(key) ==> b1_run_record(clean, k).names[key].0
                <= k,
{
    lemma_b1_run_with(clean);
    lemma_b1_names(k);
    lemma_b1_rw_shape(clean, k);
    lemma_b1_rw_ends(clean, k);
}

} // verus!
