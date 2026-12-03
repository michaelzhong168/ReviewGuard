"""验证安装后的包可以从公开包名导入。"""

import reviewguard


def test_reviewguard_package_is_importable():
    # 通过公开包名导入，确认项目骨架可以被 Python 加载。
    assert reviewguard.__name__ == "reviewguard"
