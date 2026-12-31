//! Every port and output of a contract has the cells its codec decodes (`views_formatted`).
//! `formats[c]` says what codec `c` decodes: an integer word or a floating-point number, and the
//! bytes of each cell one element has. The linked library gives the list and shows `formats_ok`
//! (`plugin::library::Library::formats`).
//!
//! A cell of another width decodes to no number, so every item would count as faulted
//! (`item_faulted`), and the kernel's contract and the serving theorem would say nothing of it. An
//! integer port's element is one whole word for the same reason. Refusals are the bindings rule's.
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::execution::memory::{View, WordKind};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::library::*;
use coral_plan_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

/// An integer port's element is not one word of its format.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus asks for the lifetime")]
pub const NOT_A_WORD: &'static str =
    "an integer port's element is not one whole word of its format";

/// A port's codec is not in the format list.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus asks for the lifetime")]
pub const NO_FORMAT: &'static str = "a port's codec has no declared format";

/// A view's cells are not the ones its format decodes.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus asks for the lifetime")]
pub const WIDTHS: &'static str = "a view's cells do not have the widths its codec decodes";

/// The view's cells are the ones its codec decodes.
#[verifier::opaque]
pub open spec fn view_formatted(v: View, fs: Seq<FormatData>) -> bool {
    &&& v.codec.0 < fs.len()
    &&& v.cells.len() == fs[v.codec.0 as int].cells@.len()
    &&& forall|i: int|
        0 <= i < v.cells.len() ==> (#[trigger] v.cells[i]).dtype.width
            == fs[v.codec.0 as int].cells@[i]
}

/// The view's element is one word of kind `k`, in lane 0.
// verus-lint: allow(no-new-open-spec): the shape of a one-word element; its two uses need every clause
pub open spec fn one_word(v: View, k: WordKind) -> bool {
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == word_width(k)
    &&& v.lane.constant == 0 && v.lane.terms.len() == 0 && v.lane.stride_terms.len() == 0
}

/// Port view `v` is formatted, and holds one whole word if its codec is an integer's.
#[verifier::opaque]
pub open spec fn port_formatted(v: View, fs: Seq<FormatData>) -> bool {
    &&& view_formatted(v, fs)
    &&& fs[v.codec.0 as int].word matches Some(w) ==> one_word(v, w.den())
}

/// Every port and output of the contract has the cells its codec decodes.
#[verifier::opaque]
pub open spec fn views_formatted(k: KernelContract, fs: Seq<FormatData>) -> bool {
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> port_formatted((#[trigger] k.inputs[p]).view, fs)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> view_formatted((#[trigger] k.outputs[o]).view, fs)
}

/// The first `n` contracts are formatted.
#[verifier::opaque]
pub open spec fn contracts_formatted(cs: Seq<ContractData>, fs: Seq<FormatData>, n: int) -> bool {
    forall|c: int| 0 <= c < n ==> views_formatted(#[trigger] cs[c].den(), fs)
}

// ---------------------------------------------------------------- Executable
fn check_one_word(v: &ViewData, k: &WordKindData) -> (r: bool)
    ensures
        r == one_word(v.den(), k.den()),
{
    proof {
        reveal(ViewData::den);
    }
    assert(v.den().cells.len() == v.cells@.len());
    if v.cells.len() != 1 {
        return false;
    }
    assert(v.den().cells[0] == v.cells@[0].den());
    v.cells[0].width == kind_width(k) && v.lane.constant == 0 && v.lane.terms.is_empty()
        && v.lane.stride_terms.is_empty()
}

/// `view_formatted`; the cause otherwise.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_view_formatted(v: &ViewData, fs: &Vec<FormatData>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> view_formatted(v.den(), fs@),
{
    proof {
        reveal(view_formatted);
    }
    ;
    proof {
        reveal(ViewData::den);
    }
    if v.codec >= fs.len() as u64 {
        return Err(NO_FORMAT);
    }
    let want = &fs[v.codec as usize].cells;
    if v.cells.len() != want.len() {
        return Err(WIDTHS);
    }
    let mut i: usize = 0;
    while i < v.cells.len()
        invariant
            i <= v.cells@.len(),
            v.cells@.len() == want@.len(),
            v.den().cells.len() == v.cells@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] v.den().cells[x]).dtype.width == want@[x],
        decreases v.cells@.len() - i,
    {
        proof {
            reveal(view_formatted);
        }
        ;
        proof {
            reveal(ViewData::den);
        }
        assert(v.den().cells[i as int] == v.cells@[i as int].den());
        if v.cells[i].width != want[i] {
            return Err(WIDTHS);
        }
        i += 1;
    }
    Ok(())
}

/// `port_formatted`; the cause otherwise.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_port_formatted(v: &ViewData, fs: &Vec<FormatData>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> port_formatted(v.den(), fs@),
{
    proof {
        reveal(port_formatted);
        reveal(view_formatted);
        reveal(ViewData::den);
    }
    check_view_formatted(v, fs)?;
    let c = v.codec as usize;
    // The list's length fits a `usize`, so the cast keeps the codec's number.
    assert(v.den().codec.0 == v.codec && v.codec < fs.len() && c == v.codec);
    if let Some(w) = &fs[c].word {
        if !check_one_word(v, w) {
            return Err(NOT_A_WORD);
        }
    }
    Ok(())
}

/// Every output's cells have the widths its format decodes. The values of a refusal are the output.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_outs_formatted(k: &ContractData, fs: &Vec<FormatData>, at: Site, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    ensures
        r is Ok ==> forall|o: int|
            0 <= o < k.den().outputs.len() ==> view_formatted(
                (#[trigger] k.den().outputs[o]).view,
                fs@,
            ),
{
    let mut o: usize = 0;
    proof {
        reveal(ContractData::den);
    }
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            k.den().outputs.len() == k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> view_formatted((#[trigger] k.den().outputs[x]).view, fs@),
        decreases k.outputs@.len() - o,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
        if let Err(cause) = check_view_formatted(&k.outputs[o].view, fs) {
            return Err(
                Refusal::Failed { rule: Rule::Bindings, cause, site: at, values: vec![o as i64] },
            );
        }
        o += 1;
    }
    Ok(())
}

/// One contract: `views_formatted`, soundly. `at` is the contract's place in the plan data.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn check_contract_formats(
    k: &ContractData,
    fs: &Vec<FormatData>,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> views_formatted(k.den(), fs@),
{
    let mut p: usize = 0;
    proof {
        reveal(ContractData::den);
    }
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            k.den().inputs.len() == k.inputs@.len(),
            forall|x: int| 0 <= x < p ==> port_formatted((#[trigger] k.den().inputs[x]).view, fs@),
        decreases k.inputs@.len() - p,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
        if let Err(cause) = check_port_formatted(&k.inputs[p].view, fs) {
            let site = Site {
                plan: at.plan,
                unit: at.unit,
                contract: at.contract,
                buffer: at.buffer,
                port: Some(p as u64),
                node: at.node,
            };
            return Err(Refusal::Failed { rule: Rule::Bindings, cause, site, values: Vec::new() });
        }
        p += 1;
    }
    check_outs_formatted(k, fs, at, steps)?;
    proof {
        reveal(views_formatted);
    }
    Ok(())
}

/// **Every contract's views have the cells their codecs decode.** Linear in the contracts' views.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn check_formats(d: &DeploymentData, fs: &Vec<FormatData>, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> contracts_formatted(d.contracts@, fs@, d.contracts@.len() as int),
{
    proof {
        reveal(contracts_formatted);
    }
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            contracts_formatted(d.contracts@, fs@, c as int),
        decreases d.contracts@.len() - c,
    {
        proof {
            reveal(contracts_formatted);
        }
        let at = Site {
            plan: None,
            unit: None,
            contract: Some(ContractIx(c as u64)),
            buffer: None,
            port: None,
            node: None,
        };
        check_contract_formats(&d.contracts[c], fs, at, steps)?;
        c += 1;
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;

    /// A contract with one port of codec `codec`, of one cell of `width` bytes.
    fn contract(codec: u64, width: u64) -> ContractData {
        let lin = |constant| LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        };
        let aff = |constant| AffineData {
            linear: lin(constant),
            words: vec![],
        };
        let view = ViewData {
            rank: 3,
            bounds: vec![lin(1), lin(1), lin(1)],
            guards: vec![],
            cells: vec![CellData {
                buffer: BufferIx(0),
                offset: aff(0),
                width,
            }],
            write_units: vec![],
            codec,
            lane: lin(0),
        };
        let port = PortData {
            view,
            members: aff(1),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        ContractData {
            events: vec![],
            items: aff(1),
            inputs: vec![port],
            body: vec![],
            outputs: vec![],
        }
    }

    /// Codec 0 is a 2-byte float, codec 1 an `i32`.
    fn formats() -> Vec<FormatData> {
        vec![
            FormatData {
                word: None,
                cells: vec![2],
            },
            FormatData {
                word: Some(WordKindData::I32),
                cells: vec![4],
            },
        ]
    }

    fn check(k: &ContractData) -> Result<(), Refusal> {
        check_contract_formats(k, &formats(), Site::none(), &mut 0)
    }

    fn refused(k: &ContractData, cause: &'static str, port: Option<u64>, values: Vec<i64>) {
        let site = Site {
            port,
            ..Site::none()
        };
        assert_eq!(
            check(k),
            Err(Refusal::Failed {
                rule: Rule::Bindings,
                cause,
                site,
                values
            })
        );
    }

    #[test]
    fn a_word_and_a_float_pass() {
        assert_eq!(check(&contract(1, 4)), Ok(()));
        assert_eq!(check(&contract(0, 2)), Ok(()));
    }

    #[test]
    fn an_integer_element_that_is_not_one_word_is_refused() {
        let mut lane = contract(1, 4);
        lane.inputs[0].view.lane.constant = 1;
        refused(&lane, NOT_A_WORD, Some(0), vec![]);
        // A float's lane is its codec's business.
        lane.inputs[0].view.codec = 0;
        lane.inputs[0].view.cells[0].width = 2;
        assert_eq!(check(&lane), Ok(()));
    }

    #[test]
    fn cells_that_are_not_the_formats_are_refused() {
        // A 4-byte cell under a 2-byte float format and the reverse, no cell, and an unlisted
        // codec.
        refused(&contract(0, 4), WIDTHS, Some(0), vec![]);
        refused(&contract(1, 2), WIDTHS, Some(0), vec![]);
        let mut none = contract(0, 2);
        none.inputs[0].view.cells.clear();
        refused(&none, WIDTHS, Some(0), vec![]);
        refused(&contract(2, 4), NO_FORMAT, Some(0), vec![]);
        // The same for an output.
        let mut out = contract(0, 2);
        let view = contract(0, 4).inputs.remove(0).view;
        out.outputs.push(OutputData {
            view,
            source: OperandData::Input(0),
            live: vec![],
            pin: None,
        });
        refused(&out, WIDTHS, None, vec![0]);
        out.outputs[0].view.codec = 2;
        refused(&out, NO_FORMAT, None, vec![0]);
    }

    /// One step a port and output, whatever the contracts hold.
    #[test]
    fn the_cost_is_linear() {
        for n in [10, 1_000, 100_000] {
            let policy = PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            };
            let hist = PaddingSpecData {
                pad: None,
                padded: vec![],
            };
            let (nodes, kinds, laws, parts, stages, lens) =
                (vec![], vec![], vec![], vec![], vec![], vec![]);
            let g1 = GraphData {
                nodes,
                kinds,
                laws,
                parts,
                stages,
                lens,
                padding: hist,
            };
            let contracts = (0..n).map(|_| contract(1, 4)).collect();
            let d = DeploymentData {
                policy,
                devices: vec![],
                reference_graph: g1,
                cert: vec![],
                contracts,
                plans: vec![],
            };
            let mut steps = 0;
            assert_eq!(check_formats(&d, &formats(), &mut steps), Ok(()));
            assert_eq!(steps, n);
        }
    }
}
