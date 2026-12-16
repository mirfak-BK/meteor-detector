"""テストは日本語の表示で行う(表示の文字列を確かめるテストがあるため)。"""

import os

os.environ.setdefault("METEOR_LANG", "ja")
