# coral-gemma3-mi210-policy

## Role
What Gemma 3 27B decides of each step on two MI210s, with what was measured: who is read next, how many tokens a step takes, and how much of it a prompt gets beside answers. `mi210-gemma3` goes by `GemmaText`, `mi210-gemma3-pictures` by `GemmaPictures`.

It is a crate of its own so that a rule of the scheduling is built and tested without the kernels and plans of `engines/gemma3/mi210`, which names both. It opens nothing.

## Trust
Plain Rust, no proof. A wrong decision costs speed and never a token: the engine checks every step that is made from it.

## Entry points
`GemmaText`, `GemmaPictures`
