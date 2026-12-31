//! Coral's OpenAI-compatible HTTP frontend. Plain Rust: text is outside the claim, which is about
//! token ids. It reaches the engine only through
//! `coral_frontend_traits::{EngineClient, OutputStream}`: [`parse`] reads a request body, [`admit`]
//! makes the engine's request of it, [`text`] holds the tokenizer and chat template, [`picture`]
//! reads a chat's pictures, [`stop_text`] cuts a reply at its stop strings, [`render`] writes the
//! reply's bytes and decides how it ends, and [`transport`] is the HTTP server that runs them per
//! connection.
#![forbid(unsafe_code)]

pub mod admit;
pub mod byte_strings;
pub mod parse;
pub mod picture;
pub mod render;
pub mod stop_text;
pub mod text;
pub mod transport;

use coral_frontend_traits::{EngineClient, Frontend, Listen, ServeFault, Stopped, WakeOn};
use coral_runtime_requests::ModelInfo;
use std::task::Waker;
use transport::{Listening, NotListening};

/// **The OpenAI-compatible frontend**: the served checkpoint's text files, the decode rule it
/// serves (named by the composition root, which knows the rule's crate) and the transport's limits.
pub struct OpenAi {
    /// The checkpoint's `config.json`, tokenizer, chat template and generation config.
    pub text: admit::TextFiles,
    /// The decode rule it serves: its id in the deployment's table, and its reader of the
    /// vocabulary from its words.
    pub rule: admit::DecodeRule,
    /// The transport's limits.
    pub limits: transport::ServeLimits,
    /// Who `GET /v1/models` says owns the model: "coral", or what a test build says about itself.
    pub owner: String,
    /// **The switch for pictures**: how the model takes them, or `None`, and a chat with a picture
    /// is refused.
    pub pictures: Option<picture::PictureForm>,
}

impl OpenAi {
    /// Whether the text files load for the model `info` describes and agree with it; the error says
    /// what failed and why. The frontend prints nothing (library code returns what happened), so a
    /// server's binary calls this before [`Frontend::serve`] and prints the error, which `serve`
    /// can only report as a bare `ServeFault`.
    pub fn check(&self, info: &ModelInfo) -> Result<(), admit::TextLoadError> {
        admit::ServedModel::load(info, &self.text, self.rule)?
            .with_pictures(self.pictures)
            .map(drop)
    }

    /// Listens at `at` with this frontend's limits, for [`OpenAi::serve_on`]. A server's binary
    /// calls it before it says that it serves, and prints the error: an address that is taken, for
    /// example, which [`Frontend::serve`] can only report as a bare `ServeFault`. Call it once the
    /// devices and the engine have opened their files: it counts them, and [`Listening::limits`]
    /// says how many connections are left.
    pub fn listen(&self, at: &Listen) -> Result<Listening, NotListening> {
        transport::listen(at, self.limits)
    }

    /// Loads the served model (a file that does not load is a `ServeFault`; [`OpenAi::check`] says
    /// why), then serves on `on` until a signal.
    pub fn serve_on<E: EngineClient + 'static>(
        self,
        engine: E,
        on: Listening,
    ) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<Waker> + 'static,
    {
        let served = self.load(&engine)?;
        transport::serve(engine, served, on)
    }

    /// The served model, from what `engine` reports and the text files.
    fn load<E: EngineClient>(&self, engine: &E) -> Result<admit::ServedModel, ServeFault> {
        let served = admit::ServedModel::load(&engine.model_info(), &self.text, self.rule)
            .map_err(|_| ServeFault)?;
        let served = served
            .with_pictures(self.pictures)
            .map_err(|_| ServeFault)?;
        Ok(served.with_owner(self.owner.as_bytes()))
    }
}

impl Frontend for OpenAi {
    /// Loads the served model, then listens, then serves until a signal: no client can connect
    /// before the text files have loaded.
    fn serve<E: EngineClient + 'static>(self, engine: E, at: Listen) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<Waker> + 'static,
    {
        let served = self.load(&engine)?;
        let on = self.listen(&at).map_err(|_| ServeFault)?;
        transport::serve(engine, served, on)
    }
}
