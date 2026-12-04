import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M404


def main():
    return M404.main(parity=0, confirm=True)
