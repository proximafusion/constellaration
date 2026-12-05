from write_space_requirements import main, requirements

PYPROJECT = """
[project]
dependencies = ["numpy>=2.1.3,<2.3", "interpax>=0.3.16; python_version >= '3.11'"]
[project.optional-dependencies]
leaderboard = ["gradio>=6.17,<7"]
test = ["pytest"]
"""


def test_requirements_are_dependencies_plus_leaderboard_extra():
    assert requirements(PYPROJECT) == [
        "numpy>=2.1.3,<2.3",
        "interpax>=0.3.16; python_version >= '3.11'",
        "gradio>=6.17,<7",
    ]


def test_main_writes_requirements_txt(tmp_path):
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    main(tmp_path)
    assert (tmp_path / "requirements.txt").read_text().splitlines() == requirements(
        PYPROJECT
    )
