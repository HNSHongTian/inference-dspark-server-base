import pytest
from check_pure_dspark import dump, read, summarize


def test_counter_diffs(tmp_path, capsys):
    modes = ["native", "aligned"]
    for m, n in zip(modes, [1, 2]):
        dump(tmp_path / f"{m}.json", [{"output": [1, 2, 3], "counts": [1, 7, n] + [1] * n + [0] * (7 - n)}])
    summarize(tmp_path, modes)
    result = read(tmp_path / "summary.json")
    assert result["native"]["AL"] == 2
    assert result["aligned"]["AL"] == 3
    assert result["aligned"]["same_output_diff_counts"] == [0]
    dump(tmp_path / "aligned.json", [{"output": [1, 2, 4], "counts": [1, 7, 1, 1, 0, 0, 0, 0, 0, 0]}])
    with pytest.raises(SystemExit):
        summarize(tmp_path, modes)
    assert read(tmp_path / "summary.json")["aligned"]["output_diff_vs_first"] == [0]
