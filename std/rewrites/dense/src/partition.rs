//! The partition law: an op split across ranks computes what the whole op computes.
//!
//! - `attention`: the split of attention by heads, also of attention whose scores have another
//!   divisor.
//! - `attention_one_key`: the split of attention over one key head by its query heads, where each
//!   part reads every key.
//! - `attention_rows`: the split of attention by the rows of its queries, where each part reads
//!   every key.
//! - `by_rows`: the split of every op that makes its result row by row: `slice` and `concat` by
//!   rows, the sigmoid gate, the norms.
//! - `channels`: the split of an op that works channel by channel, with a run of every section of
//!   the row: the short convolution and its state.
//! - `columns`: the split of a slice by its columns, where each part has its run of every block of
//!   a row.
//! - `cuts`: core's three clauses for a partition, from one fact of the op's own and the facts of
//!   its slices and its combine.
//! - `division`: core's exactness and zero clauses for an output split, whichever numbers a part
//!   holds. Its definedness clause is `lemma_row_defined` in `cuts`.
//! - `entries`: the operators of an image encoder as ops that work row by row: the product by its
//!   rows, the layer norm, the sum, the GELU and a repeated run.
//! - `format`: what each op says of its number format, which all parts must share.
//! - `gated`: the split of a gated product by columns, whichever activation its gate has.
//! - `heads`: the split by heads of the gated delta rule: the step of a recurrent layer's state,
//!   and its read.
//! - `law`: [`law::Partition`], the check of one partition and the reason for each refusal.
//! - `laws`: [`laws::PartitionLaws`], the two laws as one list, and the server's descriptions of
//!   the operators that they add.
//! - `lookup`: the split of a look-up by the rows of its table, whose parts are added.
//! - `norm`: the two norms as ops that work row by row, where a row is a head and the weight is one
//!   head wide.
//! - `products`: the two splits of an op whose every row is one matrix times one vector: a matrix
//!   product, and the products of the experts.
//! - `reads`: core's statement for a split whose parts read each input whole or by runs of its
//!   rows, however many rows it has.
//! - `rotate`: the split of a rotation by heads.
//! - `runs`: the check that a partition's parts are consecutive runs of its axis, with the reason
//!   for each refusal.
//! - `section_law`: [`section_law::SectionPartition`], the law for splits whose rows are cut by
//!   sections.
//! - `section_product`: the split of a product by the sections of its row, where each part has its
//!   runs of the weight's rows.
//! - `section_rows`: the slices and the join of such a row, read from the op table.
//! - `sections`: the cut of a row `[q | k | v]` by a run of each section.
//! - `sliced`: the split of an op that reads every input sliced, each by its own division, from the
//!   op's own facts.
//! - `small_ops`: the slices, the concatenation and the sum, read from the op table.
//! - `split`: the mathematics of a split matrix product. An output split gives each part a run of
//!   the result (`lemma_rows_split`); a reduction split gives each part a partial sum
//!   (`lemma_cols_split`).
pub mod attention;
pub mod attention_one_key;
pub mod attention_rows;
pub mod by_rows;
pub mod channel_add;
pub mod channels;
pub mod columns;
pub mod cuts;
pub mod division;
pub mod entries;
pub mod format;
pub mod gated;
pub mod heads;
pub mod law;
pub mod laws;
pub mod lookup;
pub mod norm;
pub mod products;
pub mod reads;
pub mod rotate;
pub mod small_ops;
pub mod runs;
pub mod section_law;
pub mod section_product;
pub mod section_rows;
pub mod sections;
pub mod sliced;
pub mod split;
