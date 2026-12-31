//! What the walks go over ([`all`]), and for each rule a setting in which taking it away can be
//! heard ([`for_plant`]).
use crate::{next, plus, ModelAsked, HoldRule, ModelPlant, Setting, Text, EMPTY};

fn text(tokens: &[u8]) -> Text {
    tokens.iter().fold(EMPTY, |t, w| plus(t, *w))
}

/// Three requests: two with the same first page, and the next turn of the first one's chat.
fn chats(most: usize) -> Vec<ModelAsked> {
    let one = text(&[0, 0, 1]);
    let turn = plus(one, next(one));
    vec![
        ModelAsked { prompt: one, most },
        ModelAsked {
            prompt: text(&[0, 0, 0]),
            most,
        },
        ModelAsked {
            prompt: turn,
            most: 1,
        },
    ]
}

/// Two requests whose answers are long enough for a draft token.
fn long() -> Vec<ModelAsked> {
    vec![
        ModelAsked {
            prompt: text(&[0, 0, 1]),
            most: 3,
        },
        ModelAsked {
            prompt: text(&[0, 0, 0]),
            most: 3,
        },
    ]
}

/// Two requests that have a decode step in each of four records: a prompt of one token and one of
/// two, with answers of five and of four.
fn longer() -> Vec<ModelAsked> {
    vec![
        ModelAsked {
            prompt: text(&[0]),
            most: 5,
        },
        ModelAsked {
            prompt: text(&[0, 1]),
            most: 4,
        },
    ]
}

/// One with a long answer, and one with the same first page and another text after it.
fn beside() -> Vec<ModelAsked> {
    vec![
        ModelAsked {
            prompt: text(&[0, 0, 1]),
            most: 3,
        },
        ModelAsked {
            prompt: text(&[0, 0, 0]),
            most: 2,
        },
    ]
}

/// One that is quick to fail, and two with the same long prompt, whose first page is the first
/// one's too.
fn equal() -> Vec<ModelAsked> {
    let same = text(&[0, 0, 0, 0, 0]);
    vec![
        ModelAsked {
            prompt: text(&[0, 0, 1]),
            most: 2,
        },
        ModelAsked {
            prompt: same,
            most: 2,
        },
        ModelAsked {
            prompt: same,
            most: 1,
        },
    ]
}

/// Pages alone, one record at a time, every token from the host: the smallest form.
fn plain() -> Setting {
    Setting {
        name: "pages, words from the host",
        asked: chats(2),
        pages: 5,
        units: 0,
        depth: 1,
        feeds: false,
        drafts: false,
        hold: HoldRule::NoWait,
        faults: 1,
        stops: 1,
        leaves: 1,
        aborts: 1,
        plant: ModelPlant::None,
        by_value_alone: false,
    }
}

/// More than two records on their way, each row fed by the GPU: answers that are long enough for
/// one request to have a row in all of them.
fn deep(name: &'static str, depth: usize) -> Setting {
    Setting {
        name,
        depth,
        feeds: true,
        asked: long(),
        pages: 6,
        ..plain()
    }
}

/// The settings with every rule in its place.
pub fn all() -> Vec<Setting> {
    let states = |name, hold, depth| Setting {
        name,
        units: 4,
        hold,
        depth,
        leaves: 0,
        ..plain()
    };
    vec![
        plain(),
        Setting {
            name: "pages, two records",
            depth: 2,
            ..plain()
        },
        Setting {
            name: "pages, equal prompts",
            asked: equal(),
            pages: 7,
            leaves: 0,
            stops: 0,
            aborts: 0,
            ..plain()
        },
        Setting {
            name: "pages, drafts",
            drafts: true,
            asked: long(),
            pages: 6,
            ..plain()
        },
        Setting {
            name: "pages, words on the GPU",
            depth: 2,
            feeds: true,
            ..plain()
        },
        states("states, one record", HoldRule::NoWait, 1),
        states("states, Hold: nothing runs", HoldRule::NothingRuns, 2),
        states("states, Hold: own is over", HoldRule::OwnIsOver, 2),
        states("states, Hold: no wait", HoldRule::NoWait, 2),
        Setting {
            feeds: true,
            stops: 0,
            ..states("states, words on the GPU", HoldRule::NoWait, 2)
        },
        Setting {
            drafts: true,
            units: 5,
            asked: long(),
            pages: 6,
            ..states("states, drafts", HoldRule::NoWait, 1)
        },
        Setting {
            units: 3,
            ..states("states, three units", HoldRule::NoWait, 2)
        },
        Setting {
            units: 5,
            feeds: true,
            drafts: true,
            asked: long(),
            pages: 6,
            ..states("everything, two requests", HoldRule::NoWait, 2)
        },
        Setting {
            leaves: 1,
            feeds: true,
            ..states("everything but drafts", HoldRule::NoWait, 2)
        },
        deep("pages, three on the GPU", 3),
        deep("pages, four on the GPU", 4),
        Setting {
            asked: longer(),
            ..deep("pages, longer on the GPU, three", 3)
        },
        Setting {
            asked: longer(),
            ..deep("pages, longer on the GPU, four", 4)
        },
        Setting {
            asked: longer(),
            units: 4,
            hold: HoldRule::NoWait,
            ..deep("states, longer on the GPU, three", 3)
        },
        Setting {
            units: 4,
            hold: HoldRule::NoWait,
            leaves: 0,
            ..deep("states, three on the GPU", 3)
        },
        Setting {
            units: 4,
            hold: HoldRule::NoWait,
            leaves: 0,
            stops: 0,
            ..deep("states, four on the GPU", 4)
        },
    ]
}

/// A setting without the rule `p`, in which that can be heard.
pub fn for_plant(p: ModelPlant) -> Setting {
    let plain = || Setting {
        plant: p,
        ..plain()
    };
    let pages = Setting {
        depth: 2,
        ..plain()
    };
    let fed = Setting {
        feeds: true,
        ..pages.clone()
    };
    let states = Setting {
        units: 4,
        ..pages.clone()
    };
    match p {
        ModelPlant::MovesByAll => Setting {
            drafts: true,
            asked: long(),
            pages: 6,
            ..plain()
        },
        ModelPlant::SpareStays => Setting {
            drafts: true,
            units: 5,
            asked: long(),
            pages: 6,
            ..plain()
        },
        // Of two records on their way the older one is judged before the next one goes: only with
        // three is there a gap.
        ModelPlant::FedAcrossAGap => Setting {
            depth: 3,
            asked: long(),
            pages: 6,
            leaves: 0,
            faults: 0,
            ..fed
        },
        ModelPlant::StaleRequestSlot | ModelPlant::FedByNeighbour | ModelPlant::DroppedTells => fed,
        ModelPlant::HoldAfterWrite
        | ModelPlant::WritesTheKept
        | ModelPlant::UnitFreeEarly
        | ModelPlant::HoldInBlockBefore
        | ModelPlant::ReadsTheFresh
        | ModelPlant::StateByWords
        | ModelPlant::UnitTwice => states,
        ModelPlant::NoteDropped => Setting { units: 3, ..states },
        // The first request is still at work when the second one has filled a page after its first
        // page.
        ModelPlant::JoinsAnywhere => Setting {
            depth: 1,
            asked: equal(),
            pages: 7,
            leaves: 0,
            stops: 0,
            aborts: 0,
            ..plain()
        },
        ModelPlant::LaterPagesStay => Setting {
            depth: 1,
            asked: beside(),
            pages: 6,
            leaves: 0,
            aborts: 0,
            stops: 0,
            ..plain()
        },
        _ => pages,
    }
}
