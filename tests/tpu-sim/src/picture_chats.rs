//! **Chats with pictures, held to the words of the separate program** ([`PictureChat`]), and the
//! order in which the chips had the programs that they need ([`picture_runs`]). It is all over any
//! small model whose server takes the small Gemma's pictures.
use crate::chips::{said, Programs};
use crate::client::{Running, WebReply};
use crate::gemma::model::pictures::{picture, small, Part, Sees, SMALL_VISION};
use crate::gemma::model::WordProgram;
use crate::pictures::{Said, AROUND};
use crate::small::SmallModel;
use crate::sure::sure_words;
use crate::texts::{all_of, Emitted};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::{ElementWire, ProgramWire};
use std::sync::{LazyLock, Mutex, PoisonError};

/// The rows, and the columns, of a small picture.
const SIDE: usize = SMALL_VISION.image;

/// The separate program without rounding and with it. The rows of a picture see what the published
/// model's see.
static TELLS: LazyLock<[WordProgram; 2]> =
    LazyLock::new(|| [false, true].map(|rounds| small(rounds, Sees::AsPublished)));

/// One message of a user, and the words behind it.
#[derive(Clone, Debug)]
pub struct PictureChat {
    /// What the user says.
    pub said: Vec<Said>,
    /// The words that are right.
    pub words: Vec<u32>,
}

/// The prompt that the frontend makes of `said`, and its pictures.
fn prompt(said: &[Said]) -> (Vec<Part>, Vec<Vec<u8>>) {
    let (mut parts, mut pictures) = (vec![], vec![]);
    let words = |of: &[u32]| of.iter().map(|w| Part::Word(*w)).collect::<Vec<_>>();
    for one in said {
        match one {
            Said::Words(all) => parts.extend(words(all)),
            Said::Picture(bytes) => {
                parts.extend(words(AROUND[0]));
                parts.push(Part::Picture(pictures.len()));
                parts.extend(words(AROUND[1]));
                pictures.push(bytes.clone());
            }
        }
    }
    (parts, pictures)
}

impl PictureChat {
    /// `said`, with the first `n` words behind it.
    ///
    /// # Errors
    /// It may not be asked of a server that rounds, and why.
    pub fn by(said: Vec<Said>, n: usize) -> Result<Self, String> {
        let (parts, pictures) = prompt(&said);
        let told = TELLS.each_ref().map(|p| p.told_with(&parts, &pictures, n));
        let words = sure_words(told, n)?;
        Ok(PictureChat { said, words })
    }

    /// The first chat of 300 that may be asked for `n` words: `shape` says how many words stand
    /// before each picture and behind the last, and the seed what they are and which pictures.
    ///
    /// # Panics
    /// None of them may.
    #[must_use]
    pub fn found(first: u64, shape: &[usize], n: usize) -> Self {
        let chat = |seed: u64| {
            let mut said = vec![];
            for (at, long) in shape.iter().enumerate() {
                if at > 0 {
                    said.push(Said::Picture(picture(seed * 8 + at as u64)));
                }
                let word = |i: usize| 32 + ((seed * 37 + (at * 50 + i) as u64 * 11) % 90) as u32;
                said.push(Said::Words((0..*long).map(word).collect()));
            }
            said
        };
        let mut why = String::new();
        let found = (first..first + 300).find_map(|seed| {
            let by = Self::by(chat(seed), n);
            by.map_err(|w| why = w).ok()
        });
        found.unwrap_or_else(|| panic!("none of 300 chats of {shape:?} may be asked: {why}"))
    }

    /// The same words of the user with other pictures, if that has other words.
    ///
    /// # Panics
    /// None of 300 has.
    #[must_use]
    pub fn with_other_pictures(&self) -> Self {
        let other = |seed: u64| {
            let mut n = 0;
            let mut said = self.said.clone();
            for one in &mut said {
                if let Said::Picture(bytes) = one {
                    n += 1;
                    *bytes = picture(5_000 + seed * 8 + n);
                }
            }
            Self::by(said, self.words.len()).ok()
        };
        let mut all = (0..300).filter_map(other);
        let found = all.find(|c| c.words != self.words);
        found.expect("another picture gives other words")
    }

    /// How many pictures it has.
    #[must_use]
    pub fn pictures(&self) -> usize {
        let is = |s: &&Said| matches!(s, Said::Picture(_));
        self.said.iter().filter(is).count()
    }
}

impl Running {
    /// The replies to all of `of`, asked at once, in that order and with whatever words.
    #[must_use]
    pub fn asked_chats(&self, of: &[PictureChat]) -> Vec<WebReply> {
        std::thread::scope(|s| {
            let ask = |c: &PictureChat| self.ask_chat(&c.said, SIDE, c.words.len());
            let asked: Vec<_> = of.iter().map(|c| s.spawn(move || ask(c))).collect();
            let got = asked.into_iter().map(|t| t.join().expect("a reply"));
            got.collect()
        })
    }

    /// Asks for `one` with words chosen by `settings`, fields of the request, and gives them.
    ///
    /// # Panics
    /// There is no answer.
    pub fn chosen(&self, one: &PictureChat, settings: &str) -> Vec<u32> {
        let reply = self.asks_drawing(one, settings);
        reply.words().unwrap_or_else(|| panic!("{}", reply.0))
    }

    /// The reply to `one` with words chosen by `settings`, whatever it is.
    pub fn asks_drawing(&self, one: &PictureChat, settings: &str) -> WebReply {
        self.ask_chat_by(&one.said, SIDE, one.words.len(), settings)
    }

    /// **Asks for all of `of` at once, and holds each answer to the separate program's words.**
    ///
    /// # Panics
    /// An answer is another one, or nothing was asked.
    pub fn right_chats(&self, of: &[PictureChat]) -> Vec<WebReply> {
        let replies = self.asked_chats(of);
        let mut held = 0;
        for (one, reply) in of.iter().zip(&replies) {
            let words = reply.words();
            assert_eq!(
                words.as_ref(),
                Some(&one.words),
                "{} pictures: {}",
                one.pictures(),
                reply.0
            );
            held += one.words.len();
        }
        let pictures: usize = of.iter().map(PictureChat::pictures).sum();
        println!(
            "held {} chats with {pictures} pictures, {held} words",
            replies.len()
        );
        assert!(held > 0 && pictures > 0, "nothing was asked");
        replies
    }
}

/// What a run had to do with pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureRun {
    /// It made a picture's rows of its bytes.
    Encodes,
    /// It read the rows that were kept.
    Reads,
}

/// The runs that the chips had since the first `from`, and had to do with pictures, in their order:
/// a program that takes bytes encodes, and one that takes an array of the kind that such a program
/// gives reads.
///
/// # Panics
/// The model `M` has no program of one of the two kinds.
#[must_use]
pub fn picture_runs<M: SmallModel, P: Programs>(from: usize) -> Vec<PictureRun> {
    let of = |name: &str| picture_run_of::<M>(name);
    let reads = |p: &Emitted| of(p.name) == Some(PictureRun::Reads);
    assert!(
        all_of::<M>().iter().any(reads),
        "no program of the model has to do with pictures"
    );
    let order = said::<P>().order();
    order[from..].iter().filter_map(|name| of(name)).collect()
}

/// What the program `name` of `M` has to do with pictures.
fn picture_run_of<M: SmallModel>(name: &str) -> Option<PictureRun> {
    let all = all_of::<M>();
    let takes_bytes = |p: &&Emitted| {
        let mut takes = p.wire.takes.iter();
        takes.any(|t| t.array.element == ElementWire::U8)
    };
    let encoders: Vec<&Emitted> = all.iter().filter(takes_bytes).collect();
    let kept: Vec<_> = (encoders.iter().flat_map(|p| &p.wire.gives))
        .map(|g| (g.array.element, &g.array.shape))
        .collect();
    if encoders.iter().any(|p| p.name == name) {
        return Some(PictureRun::Encodes);
    }
    let mut takes = all.iter().find(|p| p.name == name)?.wire.takes.iter();
    let reads = takes.any(|t| kept.contains(&(t.array.element, &t.array.shape)));
    reads.then_some(PictureRun::Reads)
}

/// How the words of a step were chosen, and whether a row of a picture was among its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HeadRun {
    /// The largest logit alone; else by each request's settings.
    pub greedy: bool,
    /// The step read a kept picture.
    pub picture: bool,
}

/// The heads that the chips ran since their first `from` runs, in their order: one ends each step.
#[must_use]
pub fn head_runs<M: SmallModel, P: Programs>(from: usize) -> Vec<HeadRun> {
    let all = all_of::<M>();
    let is = |name: &str, what: &str| {
        let own = all.iter().find(|p| p.name == name);
        own.is_some_and(|p| name.contains(what) || p.asked.iter().any(|a| a.contains(what)))
    };
    let (mut picture, mut runs) = (false, vec![]);
    for name in &said::<P>().order()[from..] {
        picture |= picture_run_of::<M>(name) == Some(PictureRun::Reads);
        if is(name, "heads_") {
            let greedy = is(name, "heads_greedy");
            runs.push(HeadRun { greedy, picture });
            picture = false;
        }
    }
    runs
}

/// **Holds what a store of one kept picture asks of the order**: `pictures` were encoded, each
/// once, and before the next one was, a step had read it.
///
/// # Panics
/// It was otherwise.
pub fn each_was_read_before_the_next(runs: &[PictureRun], pictures: usize) {
    use PictureRun::{Encodes, Reads};
    println!("runs with pictures: {runs:?}");
    let encoded = runs.iter().filter(|r| **r == Encodes).count();
    assert_eq!(encoded, pictures, "each picture is encoded once");
    assert_eq!(runs.first(), Some(&Encodes), "a step read what nobody made");
    assert_eq!(runs.last(), Some(&Reads), "the last picture was not read");
    let twice = runs.windows(2).any(|two| two == [Encodes, Encodes]);
    assert!(!twice, "a picture was written over before a step read it");
}

/// The bytes of each picture that chip 0 got, in their order, for [`TellPictures`].
static SENT: Mutex<Vec<Vec<u8>>> = Mutex::new(vec![]);

/// The programs as the emitter gives them, on chips that tell which pictures they got
/// ([`story`]).
pub struct TellPictures;

impl Programs for TellPictures {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        (p.wire.clone(), p.text.clone())
    }

    fn sent(chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if chip == 0 && of.element == Element::U8 {
            let mut sent = SENT.lock().unwrap_or_else(PoisonError::into_inner);
            sent.push(bytes.to_vec());
        }
        None
    }
}

/// **What the chips did since run `run` and step `step`, a line each**: which picture was encoded,
/// pictures having numbers in the order in which they came, and what each step had: how many rows
/// of a request, how long the request is behind them, and whether the step read the picture.
#[must_use]
pub fn story<M: SmallModel>(run: usize, step: usize) -> Vec<String> {
    let all = all_of::<M>();
    let (log, sent) = (said::<TellPictures>(), SENT.lock());
    let sent = sent.unwrap_or_else(PoisonError::into_inner);
    let (order, steps) = (log.order(), log.steps());
    let has = |name: &str, what: PictureRun| {
        let of = picture_run_of::<M>(name);
        of == Some(what)
    };
    let begins = |name: &str| {
        let own = all.iter().find(|p| p.name == name);
        own.is_some_and(|p| p.tables.iter().any(|t| t.0 == "tok"))
    };
    let (mut next, mut at) = (0, 0);
    let mut known: Vec<&Vec<u8>> = vec![];
    let mut lines = vec![];
    for (i, name) in order.iter().enumerate() {
        if has(name, PictureRun::Encodes) {
            let Some(bytes) = sent.get(next) else { break };
            next += 1;
            let number = known.iter().position(|k| *k == bytes);
            let number = number.unwrap_or_else(|| {
                known.push(bytes);
                known.len() - 1
            });
            if i >= run {
                lines.push(format!("ENCODES picture {number}"));
            }
        } else if begins(name) {
            if let Some(s) = steps.get(at).filter(|_| at >= step && i >= run) {
                let reads = has(name, PictureRun::Reads);
                let reads = if reads { "READS THE PICTURE, " } else { "" };
                let rows: Vec<_> = s
                    .requests
                    .iter()
                    .map(|r| format!("{}>{}", r.0, r.1))
                    .collect();
                lines.push(format!("step of {}: {reads}{}", s.size, rows.join(" ")));
            }
            at += 1;
        }
    }
    lines
}

/// The programs as the emitter gives them, on chips that get each picture with its light turned
/// round: **planted, another picture than the one that was sent.**
pub struct AnotherPicture;

impl Programs for AnotherPicture {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        (p.wire.clone(), p.text.clone())
    }

    fn sent(_: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        let is = of.element == Element::U8;
        is.then(|| bytes.iter().map(|b| 255 - b).collect())
    }
}
