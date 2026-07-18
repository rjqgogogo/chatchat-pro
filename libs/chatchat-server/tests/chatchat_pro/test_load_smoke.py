from scripts.chatpro_load_smoke import percentile


def test_load_smoke_percentile_is_data_derived() -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    assert percentile(values, 0.50) == 3.0
    assert percentile(values, 0.95) == 4.0
    assert percentile([], 0.95) == 0.0
