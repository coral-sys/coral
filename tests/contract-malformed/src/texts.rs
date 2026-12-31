//! What a file of texts says.
use std::collections::BTreeMap;

/// A contract that has to be taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Honest {
    /// Its name among all files.
    pub name: String,
    /// The whole text: what it stands on, and itself.
    pub code: String,
    /// The contract, its row and the sizes that it is asked at.
    pub asks: Ask,
}

/// The contract that is asked, its row, and its sizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ask {
    /// The function.
    pub name: String,
    /// The row.
    pub row: u64,
    /// The sizes.
    pub sizes: Vec<i64>,
}

/// An edit of an honest text that has to be refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrongText {
    /// The recorded text that it stands for, `file/number`.
    pub of: String,
    /// The honest text that it changes.
    pub twin: String,
    /// The changed text.
    pub code: String,
    /// The contract, its row and the sizes that it is asked at.
    pub asks: Ask,
    /// Words of the refusal. With `rustc` in front, of an error of the compiler; with `form` in
    /// front, of an error of the attributes at a form that the language has and that does not
    /// belong there. With `start FILE: ` in front, of the answer that a start gives, which the test
    /// of that name in this crate shows.
    pub says: String,
}

/// A recorded text that says nothing wrong in the language of today: it is taken, and somebody says
/// why that is right.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Right {
    /// The recorded text.
    pub of: String,
    /// The text.
    pub code: String,
    /// The contract, its row and the sizes that it is asked at.
    pub asks: Ask,
    /// Why it is no fault.
    pub why: String,
}

/// A recorded text that the language has no words for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Left {
    /// The recorded text.
    pub of: String,
    /// Why.
    pub why: String,
}

/// Everything that the files say.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Texts {
    /// The honest texts.
    pub honest: Vec<Honest>,
    /// The faults.
    pub faults: Vec<WrongText>,
    /// What is no fault any more.
    pub right: Vec<Right>,
    /// What cannot be written.
    pub left: Vec<Left>,
}

/// Lines up to `end`.
fn block<'a>(lines: &mut impl Iterator<Item = (usize, &'a str)>) -> Result<String, String> {
    let mut out = String::new();
    for (_, line) in lines {
        if line == "end" {
            return Ok(out);
        }
        out += line;
        out.push('\n');
    }
    Err("a text without `end`".into())
}

fn asked(rest: &str) -> Result<Ask, String> {
    let mut words = rest.split(' ');
    let name = words.next().unwrap_or("").to_string();
    let row = words.next().and_then(|w| w.parse().ok());
    let sizes: Result<_, _> = words.map(str::parse).collect();
    match (row, sizes) {
        (Some(row), Ok(sizes)) if !name.is_empty() => Ok(Ask { name, row, sizes }),
        _ => Err(format!("`asks <contract> <row> <sizes>`: {rest}")),
    }
}

/// The edits below a head: lines that go, `- `, and what stands there then, `+ `. A `-` behind a
/// `+` begins the next edit.
fn edited(code: &str, edits: &[(String, String)]) -> Result<String, String> {
    let mut out = code.to_string();
    for (old, new) in edits {
        match out.matches(old.as_str()).count() {
            1 => out = out.replacen(old.as_str(), new, 1),
            n => return Err(format!("the text to change stands there {n} times: {old}")),
        }
    }
    if out == code {
        return Err("nothing is changed".into());
    }
    Ok(out)
}

/// Reads the files `all`, each its name and its text, in this order: a file may stand on what one
/// before it says.
///
/// ```text
/// piece copy
/// ..the parts, builds and types that several texts share..
/// end
/// text two_launches with copy
/// ..a contract..
/// end
/// asks c 0 8
/// text other of two_launches
/// - words that stand once in it
/// + what stands there then
/// fault facts/042f04 of two_launches
/// - words that stand once in it
/// + what stands there then
/// says words of the refusal
/// cannot facts/a3bfe0 why
/// right items/24f2aa of two_launches
/// - words that stand once in it
/// + what stands there then
/// for why it is taken, and nothing is wrong with it
/// ```
/// `+` alone takes the words out. `asks c 0 8` below a fault asks it at other sizes. A line that
/// begins with `#` between two blocks is a comment.
///
/// # Errors
/// A line of any other form, so that nothing is passed over.
pub fn texts(all: &[(String, String)]) -> Result<Texts, String> {
    let mut out = Texts::default();
    let mut pieces: BTreeMap<String, String> = BTreeMap::new();
    for (file, text) in all {
        let mut lines = text.lines().enumerate().peekable();
        while let Some((n, line)) = lines.next() {
            one(line, &mut lines, &mut pieces, &mut out)
                .map_err(|why| format!("{file}:{}: {why}", n + 1))?;
        }
    }
    Ok(out)
}

fn one<'a>(
    line: &str,
    lines: &mut std::iter::Peekable<impl Iterator<Item = (usize, &'a str)>>,
    pieces: &mut BTreeMap<String, String>,
    out: &mut Texts,
) -> Result<(), String> {
    let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
    match word {
        "" | "#" => Ok(()),
        "piece" => {
            let code = block(lines)?;
            match pieces.insert(rest.into(), code) {
                None => Ok(()),
                Some(_) => Err(format!("two pieces `{rest}`")),
            }
        }
        "cannot" => {
            let (of, why) = rest
                .split_once(' ')
                .ok_or("a text that cannot be written says why")?;
            out.left.push(Left {
                of: of.into(),
                why: why.into(),
            });
            Ok(())
        }
        "text" if !rest.contains(" of ") => {
            let (name, on) = rest.split_once(" with ").unwrap_or((rest, ""));
            let mut code = String::new();
            for piece in on.split(", ").filter(|p| !p.is_empty()) {
                code += pieces
                    .get(piece)
                    .ok_or(format!("no piece above is called `{piece}`"))?;
            }
            code += &block(lines)?;
            let asks = match lines.next().and_then(|l| l.1.strip_prefix("asks ")) {
                Some(rest) => asked(rest)?,
                None => return Err("a text says what is asked of it: `asks`".into()),
            };
            honest(
                out,
                Honest {
                    name: name.into(),
                    code,
                    asks,
                },
            )
        }
        "text" | "fault" | "right" => {
            let (name, twin) = rest
                .split_once(" of ")
                .ok_or("`fault <recorded text> of <honest text>`")?;
            let from = out
                .honest
                .iter()
                .find(|h| h.name == twin)
                .ok_or(format!("no text above is called `{twin}`"))?
                .clone();
            let mut asks = from.asks.clone();
            let mut edits: Vec<(String, String)> = vec![];
            let (mut plus, mut says) = (true, None);
            while let Some((_, line)) = lines.next_if(|l| {
                ["-", "+", "asks", "says", "for"].contains(&l.1.split(' ').next().unwrap_or(""))
            }) {
                let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
                match (word, edits.last_mut()) {
                    ("-", _) if plus => {
                        edits.push((rest.into(), String::new()));
                        plus = false;
                    }
                    ("-", Some(edit)) => edit.0 = format!("{}\n{rest}", edit.0),
                    ("+", Some(edit)) if !plus => {
                        edit.1 = rest.into();
                        plus = true;
                    }
                    ("+", Some(edit)) => edit.1 = format!("{}\n{rest}", edit.1),
                    ("asks", _) => asks = asked(rest)?,
                    ("says" | "for", _) if says.is_none() => says = Some(rest.to_string()),
                    _ => return Err(format!("no line of an edit here: {line}")),
                }
                if says.is_some() {
                    break;
                }
            }
            let right = line.starts_with("right");
            let code = if edits.is_empty() && (right || asks != from.asks) {
                from.code
            } else {
                edited(&from.code, &edits)?
            };
            if right {
                out.right.push(Right {
                    of: name.into(),
                    code,
                    asks,
                    why: says.ok_or("a text that is no fault says why: `for`")?,
                });
                return Ok(());
            }
            match (line.starts_with("fault"), says) {
                (true, Some(says)) => {
                    out.faults.push(WrongText {
                        of: name.into(),
                        twin: twin.into(),
                        code,
                        asks,
                        says,
                    });
                    Ok(())
                }
                (false, None) => honest(
                    out,
                    Honest {
                        name: name.into(),
                        code,
                        asks,
                    },
                ),
                (true, None) => Err("a fault says the words of its refusal: `says`".into()),
                (false, Some(_)) => Err("an honest text has no `says`".into()),
            }
        }
        _ => Err(format!("no line of a file of texts: {line}")),
    }
}

fn honest(out: &mut Texts, new: Honest) -> Result<(), String> {
    if out.honest.iter().any(|h| h.name == new.name) {
        return Err(format!("two texts `{}`", new.name));
    }
    out.honest.push(new);
    Ok(())
}
