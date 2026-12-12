"""仅在安装 service 依赖时收集服务测试，CI 单独运行本目录。"""

from importlib.util import find_spec

if find_spec("psycopg") is None:
    collect_ignore_glob = ["test_*.py"]
