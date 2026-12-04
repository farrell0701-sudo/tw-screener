# M-299B：M-299 的確認集（偶數代碼 2008-05～2015-12），定義與 M-299 相同，只測一次。
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M299


def main():
    return M299.main(parity=0, confirm=True)


if __name__ == '__main__':
    print(main()['summary'])
