//! The two tiny models that the engine serves, each with its kernels, its made-up weights and what
//! its reference said. All of it is the outside models' own (`rwkv7/` and `mamba2/` beside this
//! folder).
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenModel;
use mamba2_run::Mamba;
use rwkv7_run::served::Tiny as Served;
use serde_json::Value;

/// A tiny model.
pub struct Tiny {
    /// Its name, for clients.
    pub name: &'static str,
    /// The model as a server takes it.
    pub model: fn() -> Result<TokenModel, String>,
    /// The catalog of the kernels for plans of these sizes.
    pub catalog: fn(&[BatchBucketWire]) -> KernelCatalogWire,
    /// The numbers of the tensor of this name.
    pub numbers: fn(&str, u64) -> Vec<f32>,
    reference: fn() -> Value,
}

/// The outside RWKV-7.
pub const RWKV7: Tiny = Tiny {
    name: "rwkv7-tiny",
    model: rwkv7_run::model,
    catalog: rwkv7_kernels::catalog,
    numbers: rwkv7_run::numbers,
    reference: rwkv7_run::reference,
};

/// The outside Mamba-2.
pub const MAMBA2: Tiny = Tiny {
    name: "mamba2-tiny",
    model: <Mamba as Served>::model,
    catalog: mamba2_kernels::catalog,
    numbers: <Mamba as Served>::numbers,
    reference: mamba2_run::reference,
};

/// A prompt, and the tokens after it by the reference: the same model in 64-bit Python, which knows
/// nothing of Coral.
#[derive(Clone, Debug)]
pub struct Case {
    /// The prompt.
    pub prompt: Vec<u32>,
    /// The tokens.
    pub tokens: Vec<u32>,
}

impl Case {
    /// The same prompt, asked for its first `n` tokens alone.
    pub fn first(&self, n: usize) -> Case {
        Case {
            prompt: self.prompt.clone(),
            tokens: self.tokens[..n].to_vec(),
        }
    }
}

impl Tiny {
    /// What the reference said.
    ///
    /// # Panics
    /// Where the reference's file is not as its program writes it.
    pub fn cases(&self) -> Vec<Case> {
        let ids = |v: &Value| {
            v.as_array()
                .expect("ids")
                .iter()
                .map(|x| x.as_u64().expect("an id") as u32)
                .collect()
        };
        let all = (self.reference)();
        let of = |c: &Value| Case {
            prompt: ids(&c["prompt"]),
            tokens: ids(&c["tokens"]),
        };
        all["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .map(of)
            .collect()
    }
}
