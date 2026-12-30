"""Exercise category selection without invoking any orchestrators."""

import pytest

import run_all


def test_unknown_only_returns_usage_error(capsys):
    assert run_all.main(["--only", "basline", "--include", "typo"]) == 2
    err = capsys.readouterr().err
    assert "basline" in err
    assert "typo" in err
    assert "baselines" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["--only", "ntqr", "--only", "typo"],
        ["--include", "typo"],
        ["--all", "--include", "typo"],
        ["--only", "ntqr", "--include", "typo"],
    ],
)
def test_invalid_requests_rejected_even_with_valid_work(argv):
    with pytest.raises(ValueError, match="typo"):
        run_all.select_categories(run_all.parse_args(argv))


def test_valid_categories_keep_discovery_order_and_opt_in():
    def select(*argv):
        return run_all.select_categories(run_all.parse_args(list(argv)))

    assert select("--only", "ntqr", "--only", "baselines") == [
        "baselines",
        "ntqr",
    ]
    assert "llm" not in select()
    assert "llm" in select("--include", "llm")
    assert "manuscript" not in select("--all")
