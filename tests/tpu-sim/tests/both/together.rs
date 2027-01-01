//! Prompts of the small twin of the server for eight v6e chips, and the look at their words.
use coral_tpu_sim::client::WebReply;
use coral_tpu_sim::small::TwinWhole;
use coral_tpu_sim::sure::Sure;

/// `n` prompts that may be asked for `words` words, of the lengths `lengths` in turn.
pub fn sures(first: u64, lengths: &[usize], n: usize, words: usize) -> Vec<Sure> {
    Sure::found::<TwinWhole>(first, lengths, n, words)
}

/// Holds that each of `of` has its words.
pub fn all_right(of: &[Sure], replies: &[WebReply]) {
    let right = of.iter().zip(replies);
    let right = right.filter(|(one, reply)| reply.words().as_ref() == Some(&one.words));
    assert_eq!((right.count(), replies.len()), (of.len(), of.len()));
}
