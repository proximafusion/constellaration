from ui.display.formatting import make_results_link, make_user_link


def test_user_link_points_to_profile():
    html = make_user_link("alice")
    assert 'href="https://huggingface.co/alice"' in html
    assert ">alice</a>" in html


def test_user_link_blank_without_name():
    assert make_user_link("") == ""


def test_results_link_points_to_row_in_dataset_viewer():
    html = make_results_link("org/results", "geometrical", "geometrical/1.0/t_a_eval0")
    assert (
        'href="https://huggingface.co/datasets/org/results/viewer/geometrical/train'
        '?q=geometrical/1.0/t_a_eval0"' in html
    )
    assert ">link</a>" in html


def test_results_link_blank_without_path():
    assert make_results_link("org/results", "geometrical", "") == ""
