# Import shim (build time only): the vendored mamba_ssm.py compares Triton's version at import (TRITON3, which picks
# its softplus definition). This parses dotted release numbers and compares them as integer tuples, which is all that
# comparison needs.


def parse(text):
    parts = []
    for p in str(text).split("+")[0].split("."):
        digits = "".join(c for c in p if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)
