//! What a file of planted faults says.

/// A change of a text that has to be refused.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct TextFault {
    /// The line that it begins at.
    pub line: usize,
    /// The contracts that have to refuse it.
    pub names: Vec<String>,
    /// The file of parts that is changed, by its name; none: the file of the contract itself.
    pub part: Option<String>,
    /// The text to change, which stands once in the file.
    pub old: String,
    /// What stands there then.
    pub new: String,
    /// An item that stands behind the text, for what the change names and the text has not.
    pub with: String,
    /// A captured size at whose 0 the changed text may be taken: what it says wrongly is said of
    /// nothing there.
    pub none_at: Option<String>,
    /// Words of the refusal.
    pub says: String,
}

/// The faults of the file `text`. One is
/// ```text
/// # a comment
/// fault norm
/// in part row
/// - the text to change, which stands once in the file
/// + what stands there then
/// with const ODD: usize = 65;
/// none at 0 of REQS
/// says words of the refusal
/// ```
/// with a comma between the contracts where several have to refuse it, without `in part` for a
/// change of the contract's own file, without `with` where the change names nothing new, without
/// `none at 0 of` where the text is refused at every size, and without `+` for one that takes the
/// text out. Of several lines, each has its sign and one blank.
///
/// # Errors
/// A line of any other form, so that no fault is passed over; and a file without a fault.
pub fn faults_in(text: &str) -> Result<Vec<TextFault>, String> {
    let (mut out, mut open) = (vec![], None::<TextFault>);
    for (n, line) in text.lines().enumerate() {
        let wrong = |why: &str| Err(format!("line {}: {why}: {line:?}", n + 1));
        if line != line.trim_end() {
            return wrong("a blank at the end of a line, which nobody sees");
        }
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let more = |text: &str| {
            if text.is_empty() {
                rest.to_string()
            } else {
                format!("{text}\n{rest}")
            }
        };
        match (word, &mut open) {
            ("" | "#", None) => {}
            ("fault", None) if !rest.is_empty() => {
                open = Some(TextFault {
                    line: n + 1,
                    names: rest.split(", ").map(String::from).collect(),
                    ..TextFault::default()
                });
            }
            ("in", Some(f)) if f.old.is_empty() && f.part.is_none() => match rest
                .strip_prefix("part ")
            {
                Some(of) => f.part = Some(of.into()),
                None => return wrong("only a part is changed for a contract: `in part <file>`"),
            },
            ("-", Some(f)) if f.new.is_empty() => f.old = more(&f.old),
            ("+", Some(f)) if !f.old.is_empty() => f.new = more(&f.new),
            ("with", Some(f)) if !f.new.is_empty() && !rest.is_empty() => f.with = more(&f.with),
            ("none", Some(f)) if !f.old.is_empty() && f.none_at.is_none() => {
                match rest.strip_prefix("at 0 of ") {
                    Some(size) if !size.is_empty() => f.none_at = Some(size.into()),
                    _ => return wrong("the size is not named: `none at 0 of REQS`"),
                }
            }
            ("says", Some(f)) if !f.old.is_empty() && !rest.is_empty() => {
                f.says = rest.into();
                out.extend(open.take());
            }
            _ => return wrong("no line of a fault here"),
        }
    }
    match open {
        Some(f) => Err(format!("line {}: a fault without `says`", f.line)),
        None if out.is_empty() => Err("no fault".into()),
        None => Ok(out),
    }
}
