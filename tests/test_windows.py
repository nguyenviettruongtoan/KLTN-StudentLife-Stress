import numpy as np
import pandas as pd
from studentlife_stress.features.windows import make_samples


def test_history_and_future_do_not_overlap():
    days = pd.date_range("2013-04-01", periods=14)
    daily = pd.DataFrame({"uid": "u01", "day": days, "sensor": [1.] * 7 + [999.] * 7})
    stress = pd.DataFrame({"uid": "u01", "day": pd.to_datetime(["2013-04-08", "2013-04-09", "2013-04-10", "2013-04-12", "2013-04-15"]).tz_localize("America/New_York"), "severity": [3, 0, 0, 0, 4]})
    samples = make_samples(daily, stress)
    assert len(samples) == 1
    sample = samples.iloc[0]
    assert sample.label == "medium"
    assert sample.label_elevated_ratio == .25
    assert sample.label_observed_days == 4
    assert sample["sensor__7d_mean"] == 1.
    assert sample.history_observed_days == 7
