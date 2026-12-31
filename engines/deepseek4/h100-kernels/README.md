# coral-deepseek4-h100-kernels

## Role
Which kernels of the H100 DeepSeek-V4-Flash has for its four GPUs beside those of one GPU: the mixing of its copies, whole on each GPU or by rows, and the joins; and at which steps each. The card's crate (`std/kernels/h100`) says where a kernel is right and which builds it has.
The application (`engines/deepseek4/h100`) says the step sizes.

It is a crate beside the application since plan tests and tests on the pretend card take the same lists.

## Trust
Plain Rust, no proof. A list that lacks a contract is refused by the plan builder at the start.

## Entry points
`mixing::by_contract`, `mixing::SHARED_FROM`, `joins::by_contract`, `GPUS`
