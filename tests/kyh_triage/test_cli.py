import pytest

from kyh_triage import schema
from kyh_triage.cli import _RED_FLAG_SCALE, _TRIAGE_SCALE, _parse_args

_RESERVED_HEDGE_TOKENS = {"probably_yes", "unknown", "probably_no"}


def test_noisy_or_is_kernel_only_and_defaults_to_demo_data() -> None:
    # --noisy-or alone picks the kernel; it must NOT imply a data flag.
    args = _parse_args(["--noisy-or"])
    assert args.noisy_or is True
    assert args.ddxplus is False
    assert args.vinmec is False


def test_noisy_or_combines_with_a_data_flag() -> None:
    # Kernel axis is orthogonal to the data axis: both may be set together.
    args = _parse_args(["--ddxplus", "--noisy-or"])
    assert args.ddxplus is True
    assert args.noisy_or is True


def test_data_flags_remain_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        _parse_args(["--ddxplus", "--vinmec"])


def test_triage_scale_uses_reserved_hedge_tokens_only() -> None:
    tokens = {token for _label, token in _TRIAGE_SCALE}
    assert tokens == {"yes", "probably_yes", "unknown", "probably_no", "no"}


def test_reserved_hedge_tokens_never_appear_in_a_value_space() -> None:
    # architecture.md section 11: probably_yes/probably_no/unknown are answer-scale
    # tokens only, never valid Attribute.value_space members.
    assert not _RESERVED_HEDGE_TOKENS & set(schema.VALUE_SPACE)


def test_red_flag_scale_stays_strictly_binary() -> None:
    tokens = {token for _label, token in _RED_FLAG_SCALE}
    assert tokens == {"yes", "no"}
