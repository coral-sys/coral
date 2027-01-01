//! The applications this tree serves, for the `coral` binary. [`SERVED`] are the targets
//! `coral serve` and `coral pin` run, each a value of its crate in `engines/<model>/<card>`; the
//! list holds no proof and no check.
#![forbid(unsafe_code)]

mod by_gpus;

pub use by_gpus::ByGpus;
use coral_server_startup::Application;
use coral_server_command::ServeTarget;

/// Every target `coral serve` can serve, in the order in which a refusal names them. An application
/// that no line here names is linked by no server of this crate.
///
/// **A target is listed here only when all three hold of the session that it starts**; a change of
/// this list needs the claim owner's review. An empty stand-in list and closed premise rows do not
/// say it: no list knows whether a proof speaks of the session that a target runs.
///
/// 1. The theorem about a running session is given where tokens enter a client's output:
///    `RunningSession::deliver_completed_tokens` (`runtime/serving/src/running/batch_session.rs`),
///    the one call that adds a token to a client's history (`lemma_client_tokens_come_by_judge`;
///    the client is handed it by `RunningSession::deliver_tokens`, which adds none), has it among
///    its `ensures` (`all_claimed`), by `CheckedExecution::claimed`, for the session type that this
///    server runs and every state that it can reach. A call in a test, a control, a witness, a
///    function that nothing served calls, or code that the served build leaves out is none.
/// 2. Every fact that the theorem needs is proved in verified code, all the way up to the function
///    that plain Rust calls. No function on that way `requires` an open fact, or gives it back as
///    the condition of a conclusion (`open ==> conclusion`, which verifies while the fact is
///    false); none is `external_body` or uses `assume` or `admit`; and none has a type parameter
///    bounded by a trait with a proof function that is not proved, which states a fact and proves
///    nothing. Only a premise whose row is `Trusted` may stay a condition.
/// 3. No plain Rust between that session and the frontend makes a promise of its own, which Verus
///    does not check: an `ensures` of a trait implemented in plain Rust, or a `requires` that a
///    plain caller owes. What a trust assumption names is excepted.
///
/// What a program holds of them stands elsewhere, for every target at once: [`openers`] takes
/// applications alone, whose sessions are made in the few files that the lint rule `session-makers`
/// names; those files can link no checked crate but a verified root (the layers) and hold no
/// session but a root's, of which the test `gate_stays` of coral-runtime-root-session counts the
/// claim's line at each call; no plain crate implements a trait of checked code
/// (`ghost-trait-impls`); and `tools/api_safety.py` and the lint rules `tcb-*` refuse
/// `external_body`, `assume` and `admit` outside the trusted places, and a `requires` that a plain
/// caller owes to a root. The rest is the reviewer's: a promise that holds only while a fact is
/// open, that the theorem speaks of every state that the server can reach, and what a trust
/// assumption excepts.
pub const SERVED: &[&dyn ServeTarget] = &openers([
    ListedTarget::ByGpus(&LLAMA_ON_MI210),
    ListedTarget::One(&coral_llama31_mi210::drafter::MI210_DRAFTER),
    ListedTarget::One(&coral_gemma3_mi210::MI210_GEMMA3),
    ListedTarget::One(&coral_gemma3_mi210::MI210_GEMMA3_PICTURES),
    ListedTarget::One(&coral_llama31_h100::H100),
    ListedTarget::One(&coral_deepseek2_h100::H100_DEEPSEEK),
    ListedTarget::One(&coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER),
    ListedTarget::One(&coral_qwen36_h100_fp8::H100_QWEN36_FP8),
    ListedTarget::One(&coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE),
    ListedTarget::One(&coral_deepseek4_h100::H100_DEEPSEEK4_DRAFTS),
    ListedTarget::One(&LLAMA_ON_TPU),
    ListedTarget::One(&LLAMA_ON_TPU_V6E),
]);

/// **The targets that were served and are not now**: no command of the `coral` binary knows them.
/// The page of each says since when, what was seen and what brings it back. Nothing of them is a
/// stand-in, and what the tests ask of a listed target they ask of these too, so that one comes
/// back by moving its line to [`SERVED`], and by its pages.
pub const WITHDRAWN: &[&dyn ServeTarget] = &[&coral_qwen36_h100::H100_QWEN36];

/// **The targets that are being built and were never served**: no command of the `coral` binary
/// knows them, but that of a build for tests (`src/main.rs`). Each says what it still has in the
/// place of a verified piece ([`ServeTarget::stand_ins`]), and leaves this list for [`SERVED`] when
/// nothing is left of that and the three points above hold of it.
pub const UNFINISHED: &[&dyn ServeTarget] = &[
    &GEMMA_ON_TPU,
    &GEMMA_PICTURES_ON_TPU,
    &DEEPSEEK2_ON_TPU,
    &DEEPSEEK4_ON_TPU,
];

/// Llama 3.1 on one MI210 and on two, as the target `mi210`.
const LLAMA_ON_MI210: ByGpus =
    ByGpus::new(&[&coral_llama31_mi210::MI210, &coral_llama31_mi210::MI210_TWO]);

/// Llama 3.1 on eight TPU chips by a plan of eight ranks, as the target `tpu`.
pub const LLAMA_ON_TPU: Application = coral_llama31_tpu::tpu();

/// The same model on eight v6e chips, with more and longer requests, as the target `tpu-v6e`.
pub const LLAMA_ON_TPU_V6E: Application = coral_llama31_tpu::tpu_v6e();

/// Gemma 3 27B, text, on the same chips in the same way, as the target `tpu-gemma3`. Unfinished:
/// none of its programs with the layers has run on the chips, and no word of it was judged.
pub const GEMMA_ON_TPU: Application = coral_gemma3_tpu::tpu_gemma3();
/// DeepSeek-V2-Lite-Chat there, as `tpu-deepseek2`. Unfinished: none of its answers is judged.
pub const DEEPSEEK2_ON_TPU: Application = coral_deepseek2_tpu::tpu_deepseek2();

/// It with the pictures of a request, as the target `tpu-gemma3-pictures`. Unfinished too.
pub const GEMMA_PICTURES_ON_TPU: Application = coral_gemma3_tpu::tpu_gemma3_pictures();

/// DeepSeek-V4-Flash on eight v6e chips, as the target `tpu-deepseek4`. Unfinished: none of its
/// programs has run on the chips, and no word of it was judged.
pub const DEEPSEEK4_ON_TPU: Application = coral_deepseek4_tpu::tpu_deepseek4();

/// A target of the list: an application, or several of one name that differ in their number of
/// GPUs.
#[derive(Clone, Copy)]
pub enum ListedTarget {
    /// One application.
    One(&'static Application),
    /// One for each number of GPUs.
    ByGpus(&'static ByGpus),
}

impl ListedTarget {
    const fn opener(self) -> &'static dyn ServeTarget {
        match self {
            ListedTarget::One(a) => {
                assert!(
                    cut_by_its_plan(a),
                    "a target whose plan does not cut the model over the parts of its card"
                );
                a
            }
            ListedTarget::ByGpus(all) => all,
        }
    }
}

/// **Whether the plan of `a` has a rank for each part of its card.** A card of several parts, as
/// eight chips that are one device, can also run a plan of one rank, whose programs cut the values
/// by themselves: no plan states that cut and nobody checks it, so no such target is served. On a
/// card of one part it is always so.
const fn cut_by_its_plan(a: &Application) -> bool {
    a.config.world.ranks == a.config.world.devices * a.card.most_ranks
}

/// The list as the command takes it, made of applications of the shared boot and of nothing else:
/// another `ServeTarget` could serve with no session of a verified root.
/// ```
/// const ONE: [&dyn coral_server_command::ServeTarget; 1] = coral_cli::openers([coral_cli::ListedTarget::One(&coral_llama31_mi210::MI210)]);
/// assert_eq!(ONE[0].name(), "mi210");
/// ```
/// One of another type is no element of it, whatever it implements:
/// ```compile_fail,E0308
/// fn own(other: &'static dyn coral_server_command::ServeTarget) {
///     coral_cli::openers([other]);
/// }
/// ```
pub const fn openers<const N: usize>(of: [ListedTarget; N]) -> [&'static dyn ServeTarget; N] {
    let mut list = [of[0].opener(); N];
    let mut i = 1;
    while i < N {
        list[i] = of[i].opener();
        i += 1;
    }
    list
}

#[cfg(test)]
mod tests;
