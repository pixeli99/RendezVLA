from scripts.compare_runs import paired_bootstrap, success_rates


def test_reads_names_written_by_evaluate(tmp_path):
    for name in ("pick-3-1201-101010-SUCCESS", "pick-3-1201-101110-FAIL", "x-1201-101010-FAIL"):
        (tmp_path / f"{name}.mp4").touch()
    assert success_rates(tmp_path) == {"pick-3": 0.5, "x": 0.0}


def test_constant_gain_has_no_spread():
    a = [0.1, 0.5, 0.3]
    diff, low, high = paired_bootstrap(a, [x + 0.1 for x in a])
    assert abs(diff - 0.1) < 1e-9 and abs(low - 0.1) < 1e-9 and abs(high - 0.1) < 1e-9
