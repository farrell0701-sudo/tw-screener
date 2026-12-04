import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M418


def main():
    return M418.main(parity=0, LO='2005-02-01', HI='2024-11-24', tag='M-418B', eras=[('2005–15', '2005-01-01', '2015-12-31'), ('2016–2024-11', '2016-01-01', '2024-11-24')])
