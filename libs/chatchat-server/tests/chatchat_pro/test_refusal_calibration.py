from chatchat_pro.retrieval.calibration import calibrate_threshold


def test_threshold_is_selected_from_dev_with_explicit_confusion() -> None:
    result = calibrate_threshold(
        [(0.9, True), (0.7, True), (0.1, False), (0.2, False)],
        max_false_accept_rate=0.15,
    )
    assert 0.2 < result.threshold <= 0.7
    assert result.false_accept_rate == 0.0
    assert result.false_refusal_rate == 0.0
    assert result.confusion == {
        "true_accept": 2,
        "true_refusal": 2,
        "false_accept": 0,
        "false_refusal": 0,
    }


def test_threshold_validation_rejects_empty_samples() -> None:
    try:
        calibrate_threshold([])
    except ValueError as exc:
        assert "requires" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected calibration to reject empty data")
