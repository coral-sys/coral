//! The reference models and an operator of Coral's standard library, used from outside.
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests {
    use coral::author::library::operator::{Named, OpSpec};
    use coral::model::{read_config, ConfigReader, ConfigValue, ModelError, ModelSpec, TokenFamily};
    use coral_std::models::deepseek2::DeepSeek;
    use coral_std::models::deepseek4::{DeepSeek4, WindowReads};
    use coral_std::models::diffusion::BlockDiffusion;
    use coral_std::models::gemma3::{Gemma3Pictures, Gemma3Window};
    use coral_std::models::llama31::Llama31;
    use coral_std::models::qwen36::{Qwen36, Qwen36Fp8};
    use coral_std::ops::dense::linear::Matmul;

    /// The published settings of Llama 3.1 8B that Coral reads: a file of ours, not Meta's.
    const LLAMA31_8B: &str = include_str!("llama31_8b.config.json");

    fn reader(json: &str) -> Result<ConfigReader, String> {
        read_config(json.as_bytes()).map_err(|e| e.what.to_string())
    }

    /// 32 layers of 7 products each, and the one that gives the logits. The operator takes the
    /// words of every one, and gives a result as long as the graph says.
    #[test]
    fn each_product_of_llama_is_the_operator_of_the_library() -> Result<(), String> {
        let model = Llama31
            .read(reader(LLAMA31_8B)?)
            .map_err(|e| format!("{e:?}"))?;
        assert_eq!(model.max_context_tokens, 131_072);
        let (graph, mut products) = (&model.graph, 0);
        for (node, spec) in graph.nodes.iter().map(|n| (n, &graph.ops[n.op])) {
            if spec.id != Matmul::id_exec() {
                continue;
            }
            products += 1;
            let lens: Vec<u64> = node
                .inputs
                .iter()
                .map(|(from, _)| graph.nodes[from.0 as usize].len)
                .collect();
            assert!(Matmul::check(&spec.attributes).is_some());
            assert_eq!(Matmul::out_len(&spec.attributes, &lens), Some(node.len));
        }
        assert_eq!(products, 32 * 7 + 1);
        Ok(())
    }

    /// The two packages name the same operator, so a program may take it from either.
    #[test]
    fn an_operator_of_one_package_is_the_operator_of_the_other() {
        let one: fn(Matmul) -> coral::author::library::Matmul = |x| x;
        let _ = one;
    }

    #[test]
    fn a_configuration_that_the_model_does_not_implement_is_refused() -> Result<(), String> {
        let other = LLAMA31_8B.replace("\"silu\"", "\"gelu\"");
        let refused = Llama31.read(reader(&other)?).err();
        let gelu = ConfigValue::Text("gelu".into());
        assert_eq!(
            refused,
            Some(ModelError::Unsupported("hidden_act".into(), gelu))
        );
        Ok(())
    }

    #[test]
    fn each_model_says_which_checkpoints_it_reads() {
        let deepseek4 = DeepSeek4 {
            longest: None,
            max_request_tokens: None,
            reads: WindowReads::AllSteps,
            chips: None,
            floats: false,
        };
        let models: [(&dyn ModelSpec, &str); 8] = [
            (&DeepSeek, "deepseek_v2"),
            (&deepseek4, "deepseek_v4"),
            (&BlockDiffusion, "block_diffusion"),
            (&Gemma3Window, "gemma3_text"),
            (&Gemma3Pictures, "gemma3"),
            (&Llama31, "llama"),
            (&Qwen36, "qwen3_5_moe"),
            (&Qwen36Fp8, "qwen3_5_moe"),
        ];
        for (model, reads) in models {
            assert!(model.model_types().contains(&reads), "{}", model.name());
        }
    }
}
