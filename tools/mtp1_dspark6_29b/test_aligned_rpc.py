import pytest
from recheck_aligned import check_verifier


@pytest.mark.parametrize("issue", [None, "missing", "duplicate", "inactive", "fallback", "skew", "wrong", "off"])
def test_verify_calls(issue):
    before = [dict(rank=i, enabled=True, sampler="AlignedGreedy", aligned_calls=3, fallback_calls=1) for i in range(16)]
    after = [dict(row, aligned_calls=25) for row in reversed(before)]
    if issue == "missing":
        after.pop()
    elif issue:
        key, value = {
            "duplicate": ("rank", 0),
            "inactive": ("aligned_calls", 3),
            "fallback": ("fallback_calls", 2),
            "skew": ("aligned_calls", 24),
            "wrong": ("sampler", "RejectionSampler"),
            "off": ("enabled", False),
        }[issue]
        after[0][key] = value
    data = dict(verifier_before=before, verifier_after=after)
    if issue:
        with pytest.raises(RuntimeError):
            check_verifier("dspark", data)
    else:
        check_verifier("hybrid", data)
