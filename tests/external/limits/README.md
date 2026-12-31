# external-limits

## Role

Two known limits of what a plugin from outside can bring (Coral's architecture page "Platform and ecosystem" lists them), each shown by the refusal that names it. The tests take
the smallest token model of `coral-test-plans`, a table and a sampler, whose plans `verify_plan` accepts. Each changes one thing and compares the whole refusal.

| What an author may want to say | Refused today with |
|---|---|
| A window that reaches before a request's first step reads zeros (`GraphData::padding`), as a causal convolution does | `Unsupported("a padding stage")` |
| A kernel works on as many rows as a word in memory says (`ContractData::items`) | `Unsupported("a view, count or name that loads an index word (paged key/value memory, token tables)")` |

**A test that turns red here may be good news.** When a limit is lifted, its plan is accepted, or refused for another reason. Then turn the test round, so that it asks for an accepted plan, and take the
limit out of that page.

## What it does not show

- No node of the padded graph reads along the padded edge. The verifier refuses each graph that declares a padding, whether one is read or not, and looks no further.
- The word that counts the rows is the kernel's own input, for the smallest change. A real kernel would have a word that another one wrote. Neither is asked for: the count's form is refused.
- A refusal of this kind names no unit. That it comes from the count is known because the count alone was changed.

`tools/external_build.sh --test` runs them. Nothing here is proved, and no kernel runs.

## Trust

None: test code outside the claim.

## Entry points

`tests/refused.rs`; `Library`, what the plans are checked with.
