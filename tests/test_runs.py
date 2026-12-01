import pytest
from main import prepare_run


def test_incompatible_run_never_erases_files(tmp_path):
    prepare_run(tmp_path, {"pilot":True})
    file = tmp_path / "checkpoint.txt"
    file.write_text("preserve")
    with pytest.raises(ValueError):
        prepare_run(tmp_path, {"pilot":False})
    assert file.read_text() == "preserve"
    prepare_run(tmp_path, {"pilot":True})
