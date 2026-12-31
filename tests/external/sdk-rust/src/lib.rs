//! A model's graph and a request in plain Rust, with a single Coral dependency.
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests {
    use coral::graph::{Kind, ModelGraph, NodeIxWire, Reach};
    use coral::request::{of_u32s, words, NamedTensorWire, RequestWire};

    #[test]
    fn a_graph_reads_only_nodes_that_are_there() -> Result<(), String> {
        let mut graph = ModelGraph::default();
        let token = graph.op_index("example/token", &[], Kind::ClientInput)?;
        let table = graph.op_index("example/table", &[16, 4], Kind::Weight)?;
        let lookup = graph.op_index("example/lookup", &[4], Kind::Continuous)?;
        let input = graph.node(token, &[], 1)?;
        let weights = graph.node(table, &[], 64)?;
        let reads = [(input, Reach::Now), (weights, Reach::Now)];
        let embedding = graph.node(lookup, &reads, 4)?;
        assert_eq!(graph.computed(), [embedding]);
        assert!(graph.lasts(weights) && !graph.lasts(input));

        let missing = NodeIxWire(9);
        assert!(graph.node(lookup, &[(missing, Reach::Now)], 4).is_err());
        assert!(graph
            .op_index("example/table", &[16, 4], Kind::Continuous)
            .is_err());
        Ok(())
    }

    #[test]
    fn a_request_holds_the_tokens_of_its_prompt() {
        let request = RequestWire {
            inputs: vec![NamedTensorWire {
                name: "prompt".into(),
                data: of_u32s(&[3, 1, 4]),
            }],
            params: vec![],
            rule: 0,
            label: 7,
        };
        let prompt = words(&request.inputs[0].data).map(Iterator::collect::<Vec<i128>>);
        assert_eq!(prompt, Some(vec![3, 1, 4]));
    }
}
