//! The HTTP frontend of a served checkpoint, for targets, which may not depend on the frontend's
//! crate. The serving loop (`coral-server-worker`) knows no frontend.
use coral_frontend_openai::admit::TextFiles;
use coral_frontend_traits::{EngineClient, Frontend, Listen, ServeFault, Stopped, WakeOn};
use coral_frontend_openai::transport::{Listening, ServeLimits};
use coral_frontend_openai::OpenAi;
use coral_server_worker::{RequestQueue, ServedEngine};
pub use coral_frontend_openai::picture::{PictureForm, PictureSize};
pub use coral_frontend_openai::transport::READING_TAKES;
use std::task::Waker;
use std::time::Duration;

pub use coral_frontend_openai::admit::{ClientSettings, DecodeRule, RefusedRequest, RuleSettings};

/// **How a model takes pictures** ([`PictureForm`]), read from the words of the served decode rule:
/// they say which input the engine takes and at which positions. `None`: these words name no
/// picture. A target whose model takes no pictures has no such function, and its server refuses
/// every chat with a picture.
pub type PicturesOf = fn(&[u64]) -> Option<PictureForm>;

/// Reads a file of the checkpoint by its name. `None`: there is no such file. `Err`: it cannot be
/// read.
pub type ReadFile<'a> = dyn FnMut(&str) -> Result<Option<Vec<u8>>, String> + 'a;

/// The frontend of a served checkpoint, its text files checked against the served model. It does
/// not listen yet.
pub struct HttpFrontend(OpenAi);

/// A [`HttpFrontend`] that listens: a client can connect, and waits until it is served.
pub struct ListeningFrontend {
    web: OpenAi,
    on: Listening,
    address: String,
}

impl HttpFrontend {
    /// Lets at most `most` requests wait to be served, each for at most `long`. `None`: as many as
    /// the limit on connections leaves room for. A further request, and one that waited that long,
    /// is told that the server is busy.
    pub fn waiting(mut self, most: Option<usize>, long: Duration) -> Self {
        self.0.limits.max_waiting = most.unwrap_or(usize::MAX);
        self.0.limits.place_timeout = long;
        self
    }

    /// The registered id of the decode rule that it serves.
    #[cfg(test)]
    fn rule(&self) -> &'static str {
        self.0.rule.id
    }

    /// Listens at `at`. `Err`: why it cannot, for example because the address is taken.
    pub fn listen(self, at: Listen) -> Result<ListeningFrontend, String> {
        let on = self.0.listen(&at).map_err(|e| e.to_string())?;
        let [a, b, c, d] = at.host;
        let port = on
            .port()
            .map_err(|e| format!("the port it listens on: {e}"))?;
        Ok(ListeningFrontend {
            web: self.0,
            on,
            address: format!("{a}.{b}.{c}.{d}:{port}"),
        })
    }
}

impl ListeningFrontend {
    /// `a.b.c.d:port`. Where port 0 was asked for, this is the port that the system chose.
    pub fn address(&self) -> &str {
        &self.address
    }

    /// A text that says how many requests are served at once and how many more may wait. The
    /// process's limit on open files may have lowered both.
    pub fn room(&self) -> String {
        let (limits, most) = (self.on.limits(), self.on.most_waiting());
        let long = limits.place_timeout.as_secs();
        format!(
            "{} requests at once, and at most {most} more wait, each for {long} s",
            limits.max_requests
        )
    }
}

impl Frontend for ListeningFrontend {
    /// Serves on the socket that it already listens on, and ignores the address given here.
    fn serve<E: EngineClient + 'static>(self, engine: E, _: Listen) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<Waker> + 'static,
    {
        self.web.serve_on(engine, self.on)
    }
}

/// The OpenAI frontend over the checkpoint's text files, checked against the model that `engine`
/// serves. It serves as many requests at once as the engine does, and lets as many more
/// wait as the limit on connections leaves room for ([`HttpFrontend::waiting`] sets fewer).
///
/// - `rules`: the rules that the target can serve. The one that the deployment holds is served.
/// - `pictures`: how the model takes pictures. `None`: it takes none.
/// - `owner`: who owns the model, as `GET /v1/models` says.
/// - `read`: reads the checkpoint's files.
///
/// `Err`: the deployment holds none of `rules` or more than one, `pictures` is given and the
/// rule's words name no picture, a file cannot be read, there is no `config.json`, or the files
/// do not belong to the served model.
pub fn openai_frontend<Q: RequestQueue>(
    engine: &ServedEngine<Q>,
    rules: &[DecodeRule],
    pictures: Option<PicturesOf>,
    owner: &str,
    read: &mut ReadFile<'_>,
) -> Result<HttpFrontend, String> {
    let rule = held_rule(engine, rules)?;
    let pictures = pictures
        .map(|of| picture_form_of(engine, rule.id, of))
        .transpose()?;
    let template = read("chat_template.jinja")?
        .map(String::from_utf8)
        .transpose();
    let text = TextFiles {
        tokenizer: read("tokenizer.json")?,
        tokenizer_config: read("tokenizer_config.json")?,
        config: read("config.json")?.ok_or("the checkpoint has no config.json")?,
        generation_config: read("generation_config.json")?,
        chat_template: template.map_err(|_| "chat_template.jinja: not UTF-8")?,
    };
    let web = OpenAi {
        text,
        rule,
        limits: ServeLimits {
            max_requests: engine.most(),
            max_waiting: usize::MAX,
            ..ServeLimits::default()
        },
        owner: owner.into(),
        pictures,
    };
    web.check(&engine.model_info())
        .map_err(|e| format!("the checkpoint's text files: {e:?}"))?;
    Ok(HttpFrontend(web))
}

/// How the served model takes pictures, from the words of rule `id` in the deployment.
fn picture_form_of<Q: RequestQueue>(
    engine: &ServedEngine<Q>,
    id: &str,
    of: PicturesOf,
) -> Result<PictureForm, String> {
    let info = engine.model_info();
    let words = info.rules.iter().find(|r| r.id == id).map(|r| &r.words[..]);
    words.and_then(of).ok_or_else(|| {
        format!("the target takes pictures, and the deployment's decode rule {id} names none")
    })
}

/// The one rule of `rules` that the deployment holds. A request does not say which rule it
/// wants, so several are refused as well as none, and the refusal names them.
fn held_rule<Q: RequestQueue>(
    engine: &ServedEngine<Q>,
    rules: &[DecodeRule],
) -> Result<DecodeRule, String> {
    let held = engine.rules();
    let both: Vec<&DecodeRule> = rules.iter().filter(|r| held.contains(&r.id)).collect();
    if let [one] = both[..] {
        return Ok(*one);
    }
    let ids = |rules: &[&DecodeRule]| rules.iter().map(|r| r.id).collect::<Vec<_>>().join(", ");
    Err(format!(
        "one decode rule is served, and the deployment holds {} of those that the target lists: [{}] of [{}]; the deployment's are [{}]",
        both.len(),
        ids(&both),
        ids(&rules.iter().collect::<Vec<_>>()),
        held.join(", ")
    ))
}

#[cfg(test)]
mod tests;
