# coral-deepseek4-h100-policy

## Role
What DeepSeek-V4-Flash decides of each step on four H100s: who is read next, and which steps the answers sit out while many prompts wait. Both targets of `engines/deepseek4/h100` go by it. The size of the largest step is said here too, since the policy counts in it, and the step sizes of both targets end with it.

It is a crate of its own so that a rule of the scheduling is built and tested without the kernels and plans of `engines/deepseek4/h100`. It opens nothing.

## Trust
Plain Rust, no proof. A wrong decision costs speed and never a token: the engine checks every step that is made from it.

## Entry points
`DeepSeek4Policy`, `LARGEST`
