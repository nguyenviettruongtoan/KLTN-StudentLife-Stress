from pathlib import PureWindowsPath
from studentlife_stress.utils.io import path_order


def test_windows_paths_keep_original_linux_column_order():
    paths = [PureWindowsPath(name) for name in ['panas.csv', 'PerceivedStressScale.csv', 'PHQ-9.csv']]
    assert [p.name for p in path_order(paths)] == ['PHQ-9.csv', 'PerceivedStressScale.csv', 'panas.csv']
