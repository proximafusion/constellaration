from leaderboard.display.formatting import make_results_link, make_user_link


def test_user_link_points_to_profile():
    html = make_user_link("alice")
    assert 'href="https://huggingface.co/alice"' in html
    assert ">alice</a>" in html


def test_user_link_blank_without_name():
    assert make_user_link("") == ""


def test_results_link_points_to_file_in_dataset():
    html = make_results_link("org/results", "a_results.json")
    assert (
        'href="https://huggingface.co/datasets/org/results/blob/main/a_results.json"'
        in html
    )
    assert ">link</a>" in html


def test_results_link_blank_without_path():
    assert make_results_link("org/results", "") == ""
