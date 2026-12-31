//! **What a wire value means to the engine**, and the moves between the two forms. A move copies no
//! bytes, except for a short output that lies inside its value, and its contract says that the
//! result says what went in. `lemma_requests_told_apart` says that the meaning loses nothing: two
//! requests that mean the same have the same words, names, shapes and rule.
//! `lemma_items_told_apart` says so of the items that a client reads.
//!
//! `kind_of`, `codec_of`, `end_of` and `refusal_of` are the definition of what a wire value means:
//! read them, since no proof can check them. Two names swapped there would lose nothing, and every
//! contract would still hold. The tests below have the expected values written out.
use coral_spec::model::value::{CodecIx, RuleIx, TensorCodec, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::named;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqInput};
use coral_runtime_plugin::plugin::{
    End, NamedTensor, StepOutput, Request, StreamItem, SubmitError, TensorData,
};
use coral_runtime_plugin::plugin::aux_inputs::AuxiliaryInputRefusal;
use coral_runtime_requests::{
    AuxiliaryInputRefusalWire, ChunkWire, EndWire, NamedTensorWire, RequestWire, StreamItemWire,
    SubmitErrorWire, TensorCodecWire, TensorDataWire, IntKind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::response_item;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
use vstd::prelude::*;

verus! {

/// The integer type that `w` names.
pub closed spec fn kind_of(w: IntKind) -> WordKindData {
    match w {
        IntKind::U8 => WordKindData::U8,
        IntKind::U32 => WordKindData::U32,
        IntKind::I32 => WordKindData::I32,
        IntKind::U64 => WordKindData::U64,
        IntKind::I64 => WordKindData::I64,
    }
}

/// The number format that `w` names.
pub closed spec fn codec_of(w: TensorCodecWire) -> TensorCodec {
    match w {
        TensorCodecWire::Int(k) => TensorCodec::Int(kind_of(k)),
        TensorCodecWire::Table(at) => TensorCodec::Table(CodecIx(at)),
    }
}

/// The tensor with the format, the shape and the bytes of `w`.
pub closed spec fn tensor_of(w: TensorDataWire) -> TensorData {
    TensorData { codec: codec_of(w.codec), shape: w.shape, bytes: w.bytes }
}

/// The tensors `w`, each under its own name, in their order.
pub closed spec fn tensors_of(w: Seq<NamedTensorWire>) -> Seq<NamedTensor> {
    w.map_values(|t: NamedTensorWire| NamedTensor { name: t.name, data: tensor_of(t.data) })
}

/// **What the client of `w` asks for**: its inputs, its parameters and its rule.
pub closed spec fn request_of(w: RequestWire) -> ReqInput {
    ReqInput {
        inputs: named(tensors_of(w.inputs@)),
        params: named(tensors_of(w.params@)),
        rule: RuleIx(w.rule),
    }
}

/// The end that `w` names.
pub closed spec fn end_of(w: EndWire) -> End {
    match w {
        EndWire::Done => End::Done,
        EndWire::Cancelled => End::Cancelled,
        EndWire::Shutdown => End::Shutdown,
        EndWire::Unserved => End::Unserved,
        EndWire::Fault => End::Fault,
    }
}

/// What the chunk `w` says: its places, its tensor and its mark.
pub closed spec fn chunk_of(w: ChunkWire) -> ChunkV {
    ChunkV { at: w.at as nat, data: tensor_of(w.data)@, settled: w.settled }
}

/// **A client reads the engine's item `i` as `w`**: a chunk that says the same places, tensor and
/// mark, or the same end.
pub closed spec fn reads_as(w: StreamItemWire, i: StreamItem) -> bool {
    match (w, i) {
        (StreamItemWire::Chunk(c), StreamItem::Chunk(k)) => k@ == chunk_of(c),
        (StreamItemWire::End(e), StreamItem::End(x)) => x == end_of(e),
        _ => false,
    }
}

/// Why the values of a request do not fit, as `w` says it.
pub closed spec fn aux_input_why(w: AuxiliaryInputRefusalWire) -> AuxiliaryInputRefusal {
    match w {
        AuxiliaryInputRefusalWire::NoPrompt => AuxiliaryInputRefusal::NoPrompt,
        AuxiliaryInputRefusalWire::UnknownName => AuxiliaryInputRefusal::UnknownName,
        AuxiliaryInputRefusalWire::OtherForm => AuxiliaryInputRefusal::OtherForm,
        AuxiliaryInputRefusalWire::NoWords => AuxiliaryInputRefusal::NoWords,
        AuxiliaryInputRefusalWire::BrokenRun => AuxiliaryInputRefusal::BrokenRun,
        AuxiliaryInputRefusalWire::OtherCount => AuxiliaryInputRefusal::OtherCount,
        AuxiliaryInputRefusalWire::NoNumber => AuxiliaryInputRefusal::NoNumber,
    }
}

/// The refusal that `w` names, with its numbers.
pub closed spec fn refusal_of(w: SubmitErrorWire) -> SubmitError {
    match w {
        SubmitErrorWire::Invalid => SubmitError::Invalid,
        SubmitErrorWire::TooLarge { asked, limit } => SubmitError::TooLarge { asked, limit },
        SubmitErrorWire::OutOfRange { position } => SubmitError::OutOfRange { position },
        SubmitErrorWire::AuxiliaryInputRefused { why, at } => SubmitError::AuxiliaryInputRefused {
            why: aux_input_why(why),
            at,
        },
        SubmitErrorWire::Busy => SubmitError::Busy,
        SubmitErrorWire::Faulted => SubmitError::Faulted,
    }
}

/// `a` and `b` have the same format, shape and bytes.
pub closed spec fn same_tensor(a: TensorDataWire, b: TensorDataWire) -> bool {
    a.codec == b.codec && a.shape@ == b.shape@ && a.bytes@ == b.bytes@
}

/// `a` and `b` have as many tensors, and each two at one place have the same name, format, shape
/// and bytes.
pub closed spec fn same_tensors(a: Seq<NamedTensorWire>, b: Seq<NamedTensorWire>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int|
        0 <= i < a.len() ==> (#[trigger] a[i]).name@ == b[i].name@ && same_tensor(
            a[i].data,
            b[i].data,
        )
}

/// Tensors with one meaning are the same.
proof fn lemma_tensor_told_apart(a: TensorDataWire, b: TensorDataWire)
    requires
        tensor_of(a)@ == tensor_of(b)@,
    ensures
        same_tensor(a, b),
{
    let (s, t) = (a.shape@, b.shape@);
    assert(nats(s) == nats(t));
    assert(nats(s).len() == s.len() && nats(t).len() == t.len());
    assert forall|k: int| 0 <= k < s.len() implies s[k] == t[k] by {
        assert(nats(s)[k] == nats(t)[k]);
    }
    assert(s =~= t);
}

/// Lists of tensors with one meaning are the same.
proof fn lemma_tensors_told_apart(a: Seq<NamedTensorWire>, b: Seq<NamedTensorWire>)
    requires
        named(tensors_of(a)) == named(tensors_of(b)),
    ensures
        same_tensors(a, b),
{
    let (x, y) = (named(tensors_of(a)), named(tensors_of(b)));
    assert(x.len() == a.len() && y.len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies (#[trigger] a[i]).name@ == b[i].name@
        && same_tensor(a[i].data, b[i].data) by {
        assert(x[i] == y[i]);
        lemma_tensor_told_apart(a[i].data, b[i].data);
    }
}

/// **The meaning loses nothing**: two requests that mean the same to the engine have the same rule,
/// and the same inputs and parameters under the same names in the same order. So the contract of
/// `Intake::ask` refuses a move that drops, swaps or changes any of them.
pub proof fn lemma_requests_told_apart(a: RequestWire, b: RequestWire)
    requires
        request_of(a) == request_of(b),
    ensures
        a.rule == b.rule && same_tensors(a.inputs@, b.inputs@) && same_tensors(
            a.params@,
            b.params@,
        ),
{
    lemma_tensors_told_apart(a.inputs@, b.inputs@);
    lemma_tensors_told_apart(a.params@, b.params@);
}

/// `a` and `b` are the same chunk, tensor and mark, or the same end.
pub closed spec fn same_item(a: StreamItemWire, b: StreamItemWire) -> bool {
    match (a, b) {
        (StreamItemWire::Chunk(c), StreamItemWire::Chunk(d)) => c.at == d.at && c.settled
            == d.settled && same_tensor(c.data, d.data),
        (StreamItemWire::End(c), StreamItemWire::End(d)) => c == d,
        _ => false,
    }
}

/// **An item loses nothing either**: two items that a client may read for one item of the engine
/// are the same, tensor and mark and end. So the contract of `RequestStream::try_next` refuses a
/// move that changes any of it.
pub proof fn lemma_items_told_apart(a: StreamItemWire, b: StreamItemWire, i: StreamItem)
    requires
        reads_as(a, i) && reads_as(b, i),
    ensures
        same_item(a, b),
{
    if let (StreamItemWire::Chunk(c), StreamItemWire::Chunk(d)) = (a, b) {
        lemma_tensor_told_apart(c.data, d.data);
    }
}

/// What item `w` of the wire says to its client, as the release claim states it. Of an end it says
/// only whether the rule ended the request: by the claim a client cannot tell `Cancelled`,
/// `Shutdown`, `Unserved` and `Fault` apart.
// verus-lint: allow(no-new-open-spec): what a caller compares the items that it was given with; it has to open it
pub open spec fn item_of_wire(w: StreamItemWire) -> ItemV {
    match w {
        StreamItemWire::Chunk(c) => ItemV::Chunk(chunk_of(c)),
        StreamItemWire::End(e) => ItemV::End { done: end_of(e) == End::Done },
    }
}

/// The integer type that `w` names.
pub(crate) fn kind_in(w: IntKind) -> (k: WordKindData)
    ensures
        k == kind_of(w),
{
    match w {
        IntKind::U8 => WordKindData::U8,
        IntKind::U32 => WordKindData::U32,
        IntKind::I32 => WordKindData::I32,
        IntKind::U64 => WordKindData::U64,
        IntKind::I64 => WordKindData::I64,
    }
}

/// A tensor from the wire.
fn tensor(w: TensorDataWire) -> (t: TensorData)
    ensures
        t == tensor_of(w),
{
    let codec = match w.codec {
        TensorCodecWire::Int(k) => TensorCodec::Int(kind_in(k)),
        TensorCodecWire::Table(at) => TensorCodec::Table(CodecIx(at)),
    };
    TensorData { codec, shape: w.shape, bytes: w.bytes }
}

/// Named tensors from the wire. Popped from the end and then turned round, because the check of
/// this crate refuses a `for` loop: Verus's own wrapper of the iterator has a `requires`.
fn tensors(w: Vec<NamedTensorWire>) -> (t: Vec<NamedTensor>)
    ensures
        t@ == tensors_of(w@),
{
    let ghost all = tensors_of(w@);
    let mut w = w;
    let mut turned: Vec<NamedTensor> = Vec::new();
    while let Some(x) = w.pop()
        invariant
            tensors_of(w@) == all.take(w@.len() as int),
            w@.len() + turned@.len() == all.len(),
            forall|i: int|
                0 <= i < turned@.len() ==> #[trigger] turned@[i] == all[all.len() - 1 - i],
        ensures
            w@.len() == 0,
        decreases w@.len(),
    {
        let ghost n = w@.len() as int;
        turned.push(NamedTensor { name: x.name, data: tensor(x.data) });
        assert(turned@.last() == all.take(n + 1)[n]);
        assert(tensors_of(w@) =~= all.take(n));
    }
    let mut out: Vec<NamedTensor> = Vec::new();
    while let Some(x) = turned.pop()
        invariant
            out@ == all.take(out@.len() as int),
            out@.len() + turned@.len() == all.len(),
            forall|i: int|
                0 <= i < turned@.len() ==> #[trigger] turned@[i] == all[all.len() - 1 - i],
        ensures
            turned@.len() == 0,
        decreases turned@.len(),
    {
        out.push(x);
        assert(out@ =~= all.take(out@.len() as int));
    }
    assert(out@ =~= all);
    out
}

/// **A request from the wire**: the engine gets what the client asked for.
pub(crate) fn request(w: RequestWire) -> (r: Request)
    ensures
        r.den() == request_of(w),
{
    Request { inputs: tensors(w.inputs), params: tensors(w.params), rule: RuleIx(w.rule) }
}

/// An output to the wire. For an output that lies inside its value the lists that the client gets
/// are made here, as it reads.
fn tensor_out(t: StepOutput) -> (w: TensorDataWire)
    ensures
        tensor_of(w)@ == t@,
{
    let t = t.into_data();
    let codec = match t.codec {
        TensorCodec::Int(WordKindData::U8) => TensorCodecWire::Int(IntKind::U8),
        TensorCodec::Int(WordKindData::U32) => TensorCodecWire::Int(IntKind::U32),
        TensorCodec::Int(WordKindData::I32) => TensorCodecWire::Int(IntKind::I32),
        TensorCodec::Int(WordKindData::U64) => TensorCodecWire::Int(IntKind::U64),
        TensorCodec::Int(WordKindData::I64) => TensorCodecWire::Int(IntKind::I64),
        TensorCodec::Table(at) => TensorCodecWire::Table(at.0),
    };
    TensorDataWire { codec, shape: t.shape, bytes: t.bytes }
}

/// How a request ended, to the wire.
pub(crate) fn end_out(e: End) -> (w: EndWire)
    ensures
        end_of(w) == e,
{
    match e {
        End::Done => EndWire::Done,
        End::Cancelled => EndWire::Cancelled,
        End::Shutdown => EndWire::Shutdown,
        End::Unserved => EndWire::Unserved,
        End::Fault => EndWire::Fault,
    }
}

/// **An item to the wire**: the client reads what the engine sent.
pub(crate) fn item_out(i: StreamItem) -> (w: StreamItemWire)
    ensures
        reads_as(w, i) && item_of_wire(w) == response_item(i),
        (w is End) == (i is End),
{
    match i {
        StreamItem::Chunk(c) => StreamItemWire::Chunk(
            ChunkWire { at: c.at, data: tensor_out(c.data), settled: c.settled },
        ),
        StreamItem::End(e) => StreamItemWire::End(end_out(e)),
    }
}

/// Why the values of a request do not fit, to the wire.
fn why_out(e: AuxiliaryInputRefusal) -> (w: AuxiliaryInputRefusalWire)
    ensures
        aux_input_why(w) == e,
{
    match e {
        AuxiliaryInputRefusal::NoPrompt => AuxiliaryInputRefusalWire::NoPrompt,
        AuxiliaryInputRefusal::UnknownName => AuxiliaryInputRefusalWire::UnknownName,
        AuxiliaryInputRefusal::OtherForm => AuxiliaryInputRefusalWire::OtherForm,
        AuxiliaryInputRefusal::NoWords => AuxiliaryInputRefusalWire::NoWords,
        AuxiliaryInputRefusal::BrokenRun => AuxiliaryInputRefusalWire::BrokenRun,
        AuxiliaryInputRefusal::OtherCount => AuxiliaryInputRefusalWire::OtherCount,
        AuxiliaryInputRefusal::NoNumber => AuxiliaryInputRefusalWire::NoNumber,
    }
}

/// A refusal to the wire.
pub(crate) fn refusal_out(e: SubmitError) -> (w: SubmitErrorWire)
    ensures
        refusal_of(w) == e,
        (w is Faulted) == (e is Faulted),
{
    match e {
        SubmitError::Invalid => SubmitErrorWire::Invalid,
        SubmitError::TooLarge { asked, limit } => SubmitErrorWire::TooLarge { asked, limit },
        SubmitError::OutOfRange { position } => SubmitErrorWire::OutOfRange { position },
        SubmitError::AuxiliaryInputRefused { why, at } => SubmitErrorWire::AuxiliaryInputRefused {
            why: why_out(why),
            at,
        },
        SubmitError::Busy => SubmitErrorWire::Busy,
        SubmitError::Faulted => SubmitErrorWire::Faulted,
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// One tensor in a request, as the engine gets it.
    fn asked(codec: TensorCodecWire) -> TensorCodec {
        let data = TensorDataWire {
            codec,
            shape: vec![2],
            bytes: vec![1, 2],
        };
        let x = NamedTensorWire {
            name: "x".to_string(),
            data,
        };
        request(RequestWire {
            inputs: vec![x],
            params: vec![],
            rule: 0,
            label: 0,
        })
        .inputs[0]
            .data
            .codec
    }

    /// One item with a tensor, as the client reads it.
    fn read(codec: TensorCodec) -> TensorCodecWire {
        let data = StepOutput::of(TensorData {
            codec,
            shape: vec![2],
            bytes: vec![1, 2],
        });
        match item_out(StreamItem::Chunk(coral_runtime_plugin::plugin::Chunk {
            at: 5,
            data,
            settled: false,
        })) {
            StreamItemWire::Chunk(c) => {
                assert_eq!(
                    (c.at, c.settled, c.data.shape, c.data.bytes),
                    (5, false, vec![2], vec![1, 2])
                );
                c.data.codec
            }
            StreamItemWire::End(e) => panic!("a chunk became the end {e:?}"),
        }
    }

    /// A token that lay in the chunk itself is the client's tensor of one token, and so is a list
    /// of three.
    #[test]
    fn a_token_in_place_reaches_the_client_as_a_tensor() {
        for words in [&[0x0403_0201][..], &[1, 2, u32::MAX]] {
            let want: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let data = StepOutput::of_u32s(words);
            let x = StreamItem::Chunk(coral_runtime_plugin::plugin::Chunk {
                at: 7,
                data,
                settled: true,
            });
            let StreamItemWire::Chunk(c) = item_out(x) else {
                panic!("a chunk became an end")
            };
            assert_eq!(
                (c.at, c.settled, c.data.shape, c.data.bytes),
                (7, true, vec![words.len() as u64], want)
            );
            assert!(matches!(c.data.codec, TensorCodecWire::Int(IntKind::U32)));
        }
    }

    #[test]
    fn each_word_kind_is_itself_both_ways() {
        use coral_spec::model::value::TensorCodec as E;
        use TensorCodecWire as W;
        assert!(matches!(
            asked(W::Int(IntKind::U8)),
            E::Int(WordKindData::U8)
        ));
        assert!(matches!(
            asked(W::Int(IntKind::U32)),
            E::Int(WordKindData::U32)
        ));
        assert!(matches!(
            asked(W::Int(IntKind::I32)),
            E::Int(WordKindData::I32)
        ));
        assert!(matches!(
            asked(W::Int(IntKind::U64)),
            E::Int(WordKindData::U64)
        ));
        assert!(matches!(
            asked(W::Int(IntKind::I64)),
            E::Int(WordKindData::I64)
        ));
        assert!(matches!(asked(W::Table(7)), E::Table(CodecIx(7))));
        assert_eq!(read(E::Int(WordKindData::U8)), W::Int(IntKind::U8));
        assert_eq!(read(E::Int(WordKindData::U32)), W::Int(IntKind::U32));
        assert_eq!(read(E::Int(WordKindData::I32)), W::Int(IntKind::I32));
        assert_eq!(read(E::Int(WordKindData::U64)), W::Int(IntKind::U64));
        assert_eq!(read(E::Int(WordKindData::I64)), W::Int(IntKind::I64));
        assert_eq!(read(E::Table(CodecIx(7))), W::Table(7));
    }

    #[test]
    fn a_request_keeps_its_tensors_in_order_under_their_names() {
        let t = |name: &str, byte: u8| NamedTensorWire {
            name: name.to_string(),
            data: TensorDataWire {
                codec: TensorCodecWire::Int(IntKind::U8),
                shape: vec![1],
                bytes: vec![byte],
            },
        };
        let r = request(RequestWire {
            inputs: vec![t("a", 1), t("b", 2), t("c", 3)],
            params: vec![t("p", 4)],
            rule: 9,
            label: 0,
        });
        let seen = |l: &[NamedTensor]| {
            l.iter()
                .map(|t| (t.name.clone(), t.data.bytes[0]))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            seen(&r.inputs),
            [
                ("a".to_string(), 1),
                ("b".to_string(), 2),
                ("c".to_string(), 3)
            ]
        );
        assert_eq!(seen(&r.params), [("p".to_string(), 4)]);
        assert_eq!(r.rule, RuleIx(9));
    }

    #[test]
    fn each_end_is_itself() {
        let read = |e: End| item_out(StreamItem::End(e));
        assert_eq!(read(End::Done), StreamItemWire::End(EndWire::Done));
        assert_eq!(
            read(End::Cancelled),
            StreamItemWire::End(EndWire::Cancelled)
        );
        assert_eq!(read(End::Shutdown), StreamItemWire::End(EndWire::Shutdown));
        assert_eq!(read(End::Unserved), StreamItemWire::End(EndWire::Unserved));
        assert_eq!(read(End::Fault), StreamItemWire::End(EndWire::Fault));
    }

    #[test]
    fn each_refusal_is_itself_with_its_numbers() {
        assert_eq!(refusal_out(SubmitError::Invalid), SubmitErrorWire::Invalid);
        assert_eq!(
            refusal_out(SubmitError::TooLarge { asked: 9, limit: 8 }),
            SubmitErrorWire::TooLarge { asked: 9, limit: 8 }
        );
        assert_eq!(
            refusal_out(SubmitError::OutOfRange { position: 3 }),
            SubmitErrorWire::OutOfRange { position: 3 }
        );
        let whys = [
            (
                AuxiliaryInputRefusal::NoPrompt,
                AuxiliaryInputRefusalWire::NoPrompt,
            ),
            (
                AuxiliaryInputRefusal::UnknownName,
                AuxiliaryInputRefusalWire::UnknownName,
            ),
            (
                AuxiliaryInputRefusal::OtherForm,
                AuxiliaryInputRefusalWire::OtherForm,
            ),
            (
                AuxiliaryInputRefusal::NoWords,
                AuxiliaryInputRefusalWire::NoWords,
            ),
            (
                AuxiliaryInputRefusal::BrokenRun,
                AuxiliaryInputRefusalWire::BrokenRun,
            ),
            (
                AuxiliaryInputRefusal::OtherCount,
                AuxiliaryInputRefusalWire::OtherCount,
            ),
            (
                AuxiliaryInputRefusal::NoNumber,
                AuxiliaryInputRefusalWire::NoNumber,
            ),
        ];
        for (why, wire) in whys {
            assert_eq!(
                refusal_out(SubmitError::AuxiliaryInputRefused { why, at: 7 }),
                SubmitErrorWire::AuxiliaryInputRefused { why: wire, at: 7 }
            );
        }
        assert_eq!(refusal_out(SubmitError::Busy), SubmitErrorWire::Busy);
        assert_eq!(refusal_out(SubmitError::Faulted), SubmitErrorWire::Faulted);
    }
}
