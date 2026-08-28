from brainviz_study.lsl_smoke import SYNTHETIC_CHANNELS, synthetic_sample


def test_synthetic_sample_matches_channel_count() -> None:
    sample = synthetic_sample(timestamp=123.5, sample_index=7, srate=256.0)

    assert len(sample) == len(SYNTHETIC_CHANNELS)
    assert sample[0] == 123.5
    assert sample[1] == 7.0
    assert sample[2] == 0.0
