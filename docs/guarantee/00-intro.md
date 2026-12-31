# Correctness of LLM serving: a design-independent specification

This document defines what it means for an LLM serving engine to be correct.
It names no engine, mechanism or proof structure: a design proves its own
theorem as an instance of this specification, and the instance fixes only
the parameters listed in [What is claimed](05-what-is-claimed.md).

**Summary.** A client of a serving engine observes a stream of events: its
request is received, outputs arrive, the stream ends with a cause. The
specification is generic over four parameters: the pinned reference model,
the type of its input positions (token ids, or placed inputs such as image
embeddings), the type of one output (a token, a block of tokens committed at once,
or a tensor) and the output rule (for text, the request's decode program).
It says that every observed output is the one the rule allows from *some*
evaluation of the reference on that request's own inputs, where the
evaluation may be restructured only by laws that are identities over the
reals, and each value the engine stores is related to the exact value of its
own operation on its own stored inputs by whatever relation the deployed
kernel satisfies (the claim quantifies over them). Every end of a stream has
an allowed cause; a request is refused only when it is received, for a
stated reason; any request may end in failure; the engine may stop the whole
run at any time, after which it sends no output. The statement is
conditional on a small, named trust base (section 5).

One statement covers autoregressive text models (one token per output),
block diffusion language models (a block of tokens per output) and
bidirectional encoders (one embedding tensor per request). Autoregressive references add one property,
causality (2.1), which is what makes streaming a prefix of the output and
reusing a cached prefix sound.

The statement is structural, not numerical: each output must be explained by
the computation the reference prescribes (its operations, on the request's
own data, composed as the reference composes them). How accurate
the numbers are is outside the claim. It names no bound for a result that a kernel
rounds, and it is said for every measure of an acceptable one
([What is proved](05c-what-is-proved.md)). A kernel has to pass a test against one such
measure by itself. A whole model was compared with float32, on test builds
([What is not claimed](05g-what-is-not-claimed.md)).
Like any observational statement, it says which computations could have
produced the outputs, not which instructions the engine executed. Section 8
compares it with bit-exact, tolerance-based and differential-testing
formulations.

**Reading guide.** [What is claimed](05-what-is-claimed.md) states the claim
informally with its parameters and today's status. Section 1 lists the three
requirements every later element is derived from. Sections 2 to 4 define the
reference semantics, the observations and the statement. Section 5 is the
trust base, section 6 what is out of scope, section 7 how the statement
extends to further features, and section 8 the alternatives. The appendix
maps the statement to its formal definitions in the code.

**Notation.** `h` is a history (a sequence of input positions, each a token
id or a placed input item); `p ++ y[..k]` is prompt `p` followed by the first
`k` outputs of stream `y`. `⟦op⟧` is the exact meaning of an operation. `⊥`
is the error value (section 2.2).
