"""StudentLife stress research pipeline."""
import os
from pathlib import Path
# Keep matplotlib's cache inside the workspace on Windows and Kaggle.
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2] / '.cache' / 'matplotlib'))
