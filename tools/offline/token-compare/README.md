# coral-token-compare

## Role

`token-compare` holds the tokens of two runs against each other, and where they differ against a float32 reference of the same prompts: a tie where both tokens lie within its margin of the
reference's best, a fail, or not judged. `tests/hardware/bench/text_compare.py` and `crowd_check.py` call it with `--token-compare=BIN`.

## Trust

None: a tool by hand, outside the claim. No list of the server and no gate reads what it says.

## Entry points

- the program: `token-compare free REF RUN [OTHER|ref] [TIE]`, `token-compare forced REF FORCED [TIE]` (`src/main.rs`)
- `compare`, `compare_forced`: the judge
