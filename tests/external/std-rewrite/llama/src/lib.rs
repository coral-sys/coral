//! One product of Llama 3.1 computed in two halves, by Coral's split law, checked against the
//! model's own graph; and the same split with its halves exchanged.
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests {
    use external_std_rewrite::check;
    use coral::author::kernel::RegisteredSpec;
    use coral::author::rewrite::data::{
        AxisData, IntervalsData, OpKindData, OpListData, PartUseData, RewriteData,
    };
    use coral::author::rewrite::{model_of, GraphRefusal, GraphSpecs, LibraryRefusal, SpecKind};
    use coral::model::{read_config, TokenFamily};
    use coral_std::models::llama31::Llama31;

    /// The published settings of Llama 3.1 8B that Coral reads: a file of ours, not Meta's.
    const LLAMA31_8B: &str = include_str!("../../../std-models/src/llama31_8b.config.json");

    /// The first product of the graph (`q_proj` of layer 0) as two, each with half of the weight's
    /// rows, and whether the check takes it. Half `i` reads the rows `read[i]` of the weight.
    fn split(read: [usize; 2]) -> Result<(), String> {
        let config = read_config(LLAMA31_8B.as_bytes()).map_err(|e| e.what.to_string())?;
        let model = Llama31.read(config).map_err(|e| format!("{e:?}"))?;
        let model = model_of(model.reference.data);
        let (mut graph, mut ops) = (model.graph, model.ops);
        let node = graph
            .nodes
            .iter()
            .position(|n| ops[n.op as usize].id == "coral/matmul")
            .ok_or("a graph without a product")?;
        let whole = graph.nodes[node].op;
        let words = ops[whole as usize].attributes.clone();
        let [places, out, inner, format] = words[..] else {
            return Err(format!("the words of a product: {words:?}"));
        };
        let half = out / 2;
        let runs = [(0, half), (half, out)];
        let mut add = |id: &str, attributes: &[u64]| {
            ops.push(RegisteredSpec {
                id: id.to_string(),
                attributes: attributes.to_vec(),
            });
            graph.kinds.push(OpKindData::Continuous);
            ops.len() as u64 - 1
        };
        let parts = || {
            runs.iter()
                .map(|&run| IntervalsData { ranges: vec![run] })
                .collect::<Vec<_>>()
        };
        let products = (0..2)
            .map(|_| add("coral/matmul", &[places, half, inner, format]))
            .collect();
        let combine = add("coral/concat", &[places, half, half]);
        let rows = read
            .iter()
            .map(|&i| {
                add(
                    "coral/slice",
                    &[1, out * inner, runs[i].0 * inner, half * inner],
                )
            })
            .collect();
        let results = runs
            .iter()
            .map(|run| add("coral/slice", &[places, out, run.0, half]))
            .collect();
        graph.parts.push(PartUseData {
            op: whole,
            axis: AxisData::Output,
            extent: out,
            parts: parts(),
            ops: products,
            combine,
            in_axes: vec![None, Some(AxisData::Output)],
            in_slices: vec![None, Some(OpListData { ops: rows })],
            out_slices: Some(OpListData { ops: results }),
        });
        let mut rewrites: Vec<_> = graph.nodes.iter().map(|_| RewriteData::Identity).collect();
        rewrites[node] = RewriteData::Partition {
            axis: AxisData::Output,
            extent: out,
            parts: parts(),
        };
        let laws = [RegisteredSpec {
            id: "coral/partition".to_string(),
            attributes: vec![],
        }];
        let specs = GraphSpecs {
            ops: &ops,
            laws: &[],
            parts: &laws,
        };
        match check(&graph, &rewrites, &specs) {
            Ok(()) => Ok(()),
            Err(GraphRefusal::Library(LibraryRefusal::LawRefused(
                SpecKind::Partition,
                0,
                law,
                why,
            ))) => Err(format!("{law}: {why}")),
            Err(other) => Err(format!("{other:?}")),
        }
    }

    #[test]
    fn a_product_of_llama_in_two_halves_is_accepted() {
        assert_eq!(split([0, 1]), Ok(()));
    }

    /// Each half reads the rows of the other. The law refuses it, and says why.
    #[test]
    fn the_halves_exchanged_are_refused_by_the_law() {
        let why = "coral/partition: partition: an input's slices are not the parts' runs";
        assert_eq!(split([1, 0]), Err(why.to_string()));
    }
}
