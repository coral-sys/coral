//! What the contracts of a tree said, as a file: one line for each contract and each question. The
//! last line counts them, so a file that was cut is refused.
use crate::offers::Offers;
use crate::{ContractAnswer, AskedRow, SaidContract};

/// The first line.
const HEAD: &str = "contract answers 5";

/// Sizes with a comma between two.
fn joined(all: &[i64]) -> String {
    let all: Vec<String> = all.iter().map(i64::to_string).collect();
    all.join(",")
}

/// The text of `all`.
pub fn written(all: &[SaidContract]) -> String {
    let mut out = format!("{HEAD}\n");
    for s in all {
        let most = s.most.as_ref().map_or("none".into(), |m| joined(m));
        out += &format!("contract\t{}\t{}\t{most}\t{}\n", s.name, s.rows, s.text);
        for AskedRow { row, args, answer } in &s.asked {
            let args = joined(args);
            out += &match answer {
                None => format!("refused\t{row}\t{args}\n"),
                Some(ContractAnswer {
                    whole,
                    written,
                    data,
                    beside,
                }) => {
                    let (data, bytes) = data
                        .as_ref()
                        .map_or(("none", 0), |(data, bytes)| (data.as_str(), *bytes));
                    format!(
                        "answer\t{row}\t{args}\t{written}\t{data}\t{bytes}\t{beside}\t{whole}\n"
                    )
                }
            };
        }
        for ((row, args), built) in &s.offers {
            out += &format!("offers\t{row}\t{}\t{built}\n", joined(args));
        }
    }
    let asked: usize = all.iter().map(|s| s.asked.len() + s.offers.len()).sum();
    out += &format!("end\t{}\t{asked}\n", all.len());
    out
}

/// What `text` says, which [`written`] wrote.
///
/// # Errors
/// The first line that is none of [`written`]'s, or a file that was cut.
pub fn read(text: &str) -> Result<Vec<SaidContract>, String> {
    let mut lines = text.lines();
    if lines.next() != Some(HEAD) {
        return Err(format!("the file does not begin with `{HEAD}`"));
    }
    let (mut out, mut asked): (Vec<SaidContract>, usize) = (vec![], 0);
    let numbers = |args: &str| -> Result<Vec<i64>, String> {
        let all = args.split(',').filter(|a| !a.is_empty());
        all.map(|n| n.parse().map_err(|_| format!("`{n}` is no size")))
            .collect()
    };
    let number = |n: &str| n.parse::<u64>().map_err(|_| format!("`{n}` is no number"));
    for line in lines {
        let words: Vec<&str> = line.splitn(8, '\t').collect();
        let (row, args, answer) = match words[..] {
            ["contract", name, rows, most, text] => {
                out.push(SaidContract {
                    name: name.into(),
                    rows: number(rows)?,
                    text: text.into(),
                    most: (most != "none").then(|| numbers(most)).transpose()?,
                    asked: vec![],
                    offers: Offers::new(),
                });
                continue;
            }
            ["end", contracts, questions] => {
                let whole = number(contracts)? == out.len() as u64
                    && number(questions)? == asked as u64
                    && text.ends_with(&format!("{line}\n"));
                return if whole {
                    Ok(out)
                } else {
                    Err("the file does not have what its last line counts".into())
                };
            }
            ["offers", row, args, built] => {
                let last = out.last_mut().ok_or("an offer before any contract")?;
                let built = built
                    .parse()
                    .map_err(|_| format!("`{built}` is no yes or no"))?;
                last.offers.insert((number(row)?, numbers(args)?), built);
                asked += 1;
                continue;
            }
            ["refused", row, args] => (row, args, None),
            ["answer", row, args, written, data, bytes, beside, whole] => {
                let bytes = number(bytes)? as usize;
                let answer = ContractAnswer {
                    whole: whole.into(),
                    written: written.into(),
                    data: (data != "none").then(|| (data.into(), bytes)),
                    beside: beside.into(),
                };
                (row, args, Some(answer))
            }
            _ => return Err(format!("no line of an answer: {line:.80}")),
        };
        let last = out.last_mut().ok_or("an answer before any contract")?;
        last.asked.push(AskedRow {
            row: number(row)?,
            args: numbers(args)?,
            answer,
        });
        asked += 1;
    }
    Err("the file was cut: it has no last line".into())
}
