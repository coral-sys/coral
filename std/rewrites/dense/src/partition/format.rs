//! The number format of an op's result, which the parts of a split must share with the whole op.
//! Each op says it itself ([`Formatted`]). One of its words names the format, and the position of
//! that word differs between ops: in attention with a divisor, for example, the divisor comes after
//! it. Or the op always has the same format. Or it is a copy, whose result is exact in any format.
//! An op that says nothing is refused.
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_rows::AttendRows;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice, Slice};
use coral_op_dense::experts::product::ExpertProduct;
use coral_op_dense::gate::GatedSigmoid;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::gelu::GeluTanh;
use coral_op_dense::layer_norm::LayerNorm;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::recurrent::conv::ConvShift;
use coral_op_dense::recurrent::delta::{GatedDelta, STATE_FORMAT};
use coral_op_dense::rotate::Rotate;
use coral_graph_ir::data::{AxisData, PartUseData, RegisteredSpec};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::OpSpec;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// Where an op's number format is given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FormatRule {
    /// The word at this place names it.
    Word(usize),
    /// It is this one, whatever the words are.
    Always(u64),
    /// Nowhere: the op only copies elements.
    Copied,
}

/// The number format of one op of the table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RowFormat {
    /// The result is rounded to this format.
    In(u64),
    /// The result is a copy, not rounded.
    Exact,
}

/// An op that says which number format its result has.
pub trait Formatted: OpSpec {
    /// Where the format is given.
    spec fn format() -> FormatRule;

    /// `format`, executable.
    fn format_exec() -> (r: FormatRule)
        ensures
            r == Self::format(),
    ;

    /// **A copy is an exact op**: only the exact value is a result of it. So an op that rounds
    /// cannot say `Copied`.
    proof fn lemma_copied(w: Seq<nat>)
        requires
            Self::format() is Copied,
        ensures
            Self::class(w) is Exact,
    ;
}

impl Formatted for Matmul {
    open spec fn format() -> FormatRule {
        FormatRule::Word(3)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(3)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for ExpertProduct {
    open spec fn format() -> FormatRule {
        FormatRule::Word(8)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(8)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Add {
    open spec fn format() -> FormatRule {
        FormatRule::Word(2)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(2)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Rotate {
    open spec fn format() -> FormatRule {
        FormatRule::Word(3)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(3)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for GatedSilu {
    open spec fn format() -> FormatRule {
        FormatRule::Word(1)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(1)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for GatedGeluTanh {
    open spec fn format() -> FormatRule {
        FormatRule::Word(1)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(1)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for GatedSigmoid {
    open spec fn format() -> FormatRule {
        FormatRule::Word(2)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(2)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Attend {
    open spec fn format() -> FormatRule {
        FormatRule::Word(7)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(7)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for AttendScaled {
    open spec fn format() -> FormatRule {
        FormatRule::Word(7)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(7)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for RmsNorm {
    open spec fn format() -> FormatRule {
        FormatRule::Word(4)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(4)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for RmsNormPlusOne {
    open spec fn format() -> FormatRule {
        FormatRule::Word(4)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(4)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Slice {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Concat {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for ConvShift {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for GatedDelta {
    open spec fn format() -> FormatRule {
        FormatRule::Always(STATE_FORMAT)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Always(STATE_FORMAT)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for LayerNorm {
    open spec fn format() -> FormatRule {
        FormatRule::Word(4)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(4)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for AttendRows {
    open spec fn format() -> FormatRule {
        FormatRule::Word(5)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(5)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for GeluTanh {
    open spec fn format() -> FormatRule {
        FormatRule::Word(1)
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Word(1)
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for RepeatSlice {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for Lookup {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

impl Formatted for LookupRows {
    open spec fn format() -> FormatRule {
        FormatRule::Copied
    }

    fn format_exec() -> (r: FormatRule) {
        FormatRule::Copied
    }

    proof fn lemma_copied(w: Seq<nat>) {
    }
}

/// What the op `id` says of its format. The ops with an answer are those that the law
/// ([`Partition`](crate::partition::law::Partition)) splits or puts into a split, and `conv-shift`
/// and `gated-delta`, which have no word for the format. `None` for an op that says nothing.
// verus-lint: allow(no-new-open-spec): names what the format check compares
#[verifier::opaque]
pub open spec fn format_rule(id: Seq<char>) -> Option<FormatRule> {
    if id == AttendScaled::id() {
        Some(AttendScaled::format())
    } else if id == GatedSigmoid::id() {
        Some(GatedSigmoid::format())
    } else if id == Matmul::id() {
        Some(Matmul::format())
    } else if id == Add::id() {
        Some(Add::format())
    } else if id == Rotate::id() {
        Some(Rotate::format())
    } else if id == GatedSilu::id() {
        Some(GatedSilu::format())
    } else if id == GatedGeluTanh::id() {
        Some(GatedGeluTanh::format())
    } else if id == Attend::id() {
        Some(Attend::format())
    } else if id == RmsNorm::id() {
        Some(RmsNorm::format())
    } else if id == RmsNormPlusOne::id() {
        Some(RmsNormPlusOne::format())
    } else if id == Slice::id() {
        Some(Slice::format())
    } else if id == Concat::id() {
        Some(Concat::format())
    } else if id == ExpertProduct::id() {
        Some(ExpertProduct::format())
    } else if id == ConvShift::id() {
        Some(ConvShift::format())
    } else if id == GatedDelta::id() {
        Some(GatedDelta::format())
    } else if id == LayerNorm::id() {
        Some(LayerNorm::format())
    } else if id == AttendRows::id() {
        Some(AttendRows::format())
    } else if id == GeluTanh::id() {
        Some(GeluTanh::format())
    } else if id == RepeatSlice::id() {
        Some(RepeatSlice::format())
    } else if id == Lookup::id() {
        Some(Lookup::format())
    } else if id == LookupRows::id() {
        Some(LookupRows::format())
    } else {
        None
    }
}

/// `format_rule`, executable.
pub fn format_rule_of(id: &str) -> (r: Option<FormatRule>)
    ensures
        r == format_rule(id@),
{
    proof {
        reveal(format_rule);
    }
    if same_text(id, AttendScaled::id_exec()) {
        Some(AttendScaled::format_exec())
    } else if same_text(id, GatedSigmoid::id_exec()) {
        Some(GatedSigmoid::format_exec())
    } else if same_text(id, Matmul::id_exec()) {
        Some(Matmul::format_exec())
    } else if same_text(id, Add::id_exec()) {
        Some(Add::format_exec())
    } else if same_text(id, Rotate::id_exec()) {
        Some(Rotate::format_exec())
    } else if same_text(id, GatedSilu::id_exec()) {
        Some(GatedSilu::format_exec())
    } else if same_text(id, GatedGeluTanh::id_exec()) {
        Some(GatedGeluTanh::format_exec())
    } else if same_text(id, Attend::id_exec()) {
        Some(Attend::format_exec())
    } else if same_text(id, RmsNorm::id_exec()) {
        Some(RmsNorm::format_exec())
    } else if same_text(id, RmsNormPlusOne::id_exec()) {
        Some(RmsNormPlusOne::format_exec())
    } else if same_text(id, Slice::id_exec()) {
        Some(Slice::format_exec())
    } else if same_text(id, Concat::id_exec()) {
        Some(Concat::format_exec())
    } else if same_text(id, ExpertProduct::id_exec()) {
        Some(ExpertProduct::format_exec())
    } else if same_text(id, ConvShift::id_exec()) {
        Some(ConvShift::format_exec())
    } else if same_text(id, GatedDelta::id_exec()) {
        Some(GatedDelta::format_exec())
    } else if same_text(id, LayerNorm::id_exec()) {
        Some(LayerNorm::format_exec())
    } else if same_text(id, AttendRows::id_exec()) {
        Some(AttendRows::format_exec())
    } else if same_text(id, GeluTanh::id_exec()) {
        Some(GeluTanh::format_exec())
    } else if same_text(id, RepeatSlice::id_exec()) {
        Some(RepeatSlice::format_exec())
    } else if same_text(id, Lookup::id_exec()) {
        Some(Lookup::format_exec())
    } else if same_text(id, LookupRows::id_exec()) {
        Some(LookupRows::format_exec())
    } else {
        None
    }
}

/// The number format of op `o`. `None` for an op that says nothing of it, or whose words end before
/// the position that it names.
// verus-lint: allow(no-new-open-spec): names what the format check compares
#[verifier::opaque]
pub open spec fn format_of(ops: Seq<RegisteredSpec>, o: u64) -> Option<RowFormat> {
    if o < ops.len() {
        match format_rule(ops[o as int].id@) {
            Some(FormatRule::Word(at)) => if at < ops[o as int].attributes@.len() {
                Some(RowFormat::In(ops[o as int].attributes@[at as int]))
            } else {
                None
            },
            Some(FormatRule::Always(f)) => Some(RowFormat::In(f)),
            Some(FormatRule::Copied) => Some(RowFormat::Exact),
            None => None,
        }
    } else {
        None
    }
}

/// `format_of`, executable.
pub fn format_at(ops: &[RegisteredSpec], o: u64) -> (r: Option<RowFormat>)
    ensures
        r == format_of(ops@, o),
{
    proof {
        reveal(format_of);
    }
    if o >= ops.len() as u64 {
        return None;
    }
    let row = &ops[o as usize];
    match format_rule_of(row.id.as_str()) {
        Some(FormatRule::Word(at)) => if at < row.attributes.len() {
            Some(RowFormat::In(row.attributes[at]))
        } else {
            None
        },
        Some(FormatRule::Always(f)) => Some(RowFormat::In(f)),
        Some(FormatRule::Copied) => Some(RowFormat::Exact),
        None => None,
    }
}

/// Whether a sum of format `sum` may add the parts of an op of format `whole`: the two must be the
/// same. **If the parts are copies, the sum names the format**, any that is known: a copy is exact
/// in every format, and what is added to it is zeros. The sum's kernel reads the parts in the
/// format that the sum names, so a format other than the copied numbers' own does not fit their
/// buffers.
// verus-lint: allow(no-new-open-spec): names what the format check compares
pub open spec fn sum_format(whole: Option<RowFormat>, sum: Option<RowFormat>) -> bool {
    sum == whole || whole == Some(RowFormat::Exact) && (sum == Some(RowFormat::In(0)) || sum
        == Some(RowFormat::In(1)))
}

/// The whole op says what its format is, every part has the same one, and for a reduction split the
/// sum has a format that `sum_format` allows.
// verus-lint: allow(no-new-open-spec): what the format check says; the laws ensure it by name
#[verifier::opaque]
pub open spec fn one_format(ops: Seq<RegisteredSpec>, u: PartUseData) -> bool {
    &&& format_of(ops, u.op) is Some
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> format_of(ops, #[trigger] u.ops@[k]) == format_of(ops, u.op)
    &&& u.axis is Reduction ==> sum_format(format_of(ops, u.op), format_of(ops, u.combine))
}

/// Whether the two formats are the same.
fn same_format(a: Option<RowFormat>, b: Option<RowFormat>) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (Some(RowFormat::In(x)), Some(RowFormat::In(y))) => x == y,
        (Some(RowFormat::Exact), Some(RowFormat::Exact)) => true,
        (None, None) => true,
        _ => false,
    }
}

/// `one_format`, executable.
pub fn check_format(ops: &[RegisteredSpec], u: &PartUseData) -> (r: bool)
    ensures
        r == one_format(ops@, *u),
{
    proof {
        reveal(one_format);
    }
    let f = format_at(ops, u.op);
    if f.is_none() {
        return false;
    }
    let sum = format_at(ops, u.combine);
    let named = matches!(f, Some(RowFormat::Exact)) && matches!(sum, Some(RowFormat::In(0 | 1)));
    if matches!(u.axis, AxisData::Reduction) && !same_format(sum, f) && !named {
        return false;
    }
    let mut k: usize = 0;
    while k < u.ops.len()
        invariant
            k <= u.ops@.len(),
            f is Some,
            f == format_of(ops@, u.op),
            forall|i: int| 0 <= i < k ==> format_of(ops@, #[trigger] u.ops@[i]) == f,
        decreases u.ops@.len() - k,
    {
        if !same_format(format_at(ops, u.ops[k]), f) {
            proof {
                reveal(one_format);
            }
            return false;
        }
        k += 1;
    }
    true
}

} // verus!
