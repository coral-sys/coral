//! What a model's published code itself answers at tiny sizes, read from the files under
//! `tests/hardware/bench/reference` that `tiny_reference.py` there writes.

/// A prompt and the published code's greedy answer.
pub struct Published {
    /// The prompt.
    pub prompt: Vec<u32>,
    /// The next tokens.
    pub tokens: Vec<u32>,
    /// The logits of the row that chose the last token: that of the prompt and all tokens but the
    /// last.
    pub last: Vec<f64>,
}

const GEMMA3_ANSWERS: &str = include_str!("../../../hardware/bench/reference/tiny_gemma3.json");

const GEMMA3_WINDOW: &str =
    include_str!("../../../hardware/bench/reference/tiny_gemma3_window.json");

const DEEPSEEK: &str = include_str!("../../../hardware/bench/reference/tiny_deepseek.json");
const DEEPSEEK_DENSE: &str =
    include_str!("../../../hardware/bench/reference/tiny_deepseek_dense.json");

/// The answers of the tiny DeepSeek-V2-Lite with experts after its first layer, or, `dense`, of the
/// one without experts.
pub fn deepseek(dense: bool) -> Result<Vec<Published>, String> {
    read(if dense { DEEPSEEK_DENSE } else { DEEPSEEK })
}

/// The tiny Gemma 3's answers.
pub fn gemma3() -> Result<Vec<Published>, String> {
    read(GEMMA3_ANSWERS)
}

/// The small Gemma 3 with the published window and order of layers: its `config.json`, and one
/// token behind each of its prompts, which are the beginnings of one text.
pub fn gemma3_window() -> Result<(String, Vec<Published>), String> {
    let all: serde_json::Value = serde_json::from_str(GEMMA3_WINDOW).map_err(|e| e.to_string())?;
    Ok((all["config"].to_string(), read(GEMMA3_WINDOW)?))
}

fn read(file: &str) -> Result<Vec<Published>, String> {
    let all: serde_json::Value = serde_json::from_str(file).map_err(|e| e.to_string())?;
    let ids = |v: &serde_json::Value| -> Option<Vec<u32>> {
        v.as_array()?
            .iter()
            .map(|x| u32::try_from(x.as_u64()?).ok())
            .collect()
    };
    let case = |c: &serde_json::Value| {
        let last = c["last"]
            .as_array()?
            .iter()
            .map(serde_json::Value::as_f64)
            .collect::<Option<_>>()?;
        Some(Published {
            prompt: ids(&c["prompt"])?,
            tokens: ids(&c["tokens"])?,
            last,
        })
    };
    all["cases"]
        .as_array()
        .and_then(|c| c.iter().map(case).collect())
        .ok_or("a case that does not read".into())
}
