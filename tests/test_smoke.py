from importlib.metadata import PackageNotFoundError, version

from tr_callqa import __version__


def test_version_is_set() -> None:
    assert __version__ == "0.1.5"


def test_installed_package_version_matches() -> None:
    try:
        installed = version("tr-callqa")
    except PackageNotFoundError:
        return
    assert installed == __version__
