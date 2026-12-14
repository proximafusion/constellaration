from ui.display.theme import CSS, LOGO_SVG, PLOT_CLASS, THEME, header_html


def test_header_renders_links_and_logo_link():
    html = header_html(
        "ConStellaration",
        "Leaderboard",
        logo_url="https://huggingface.co/proxima-fusion",
        links=[("Paper", "https://arxiv.org/abs/2506.19583")],
    )
    assert 'href="https://arxiv.org/abs/2506.19583"' in html
    assert ">Paper<" in html
    assert 'href="https://huggingface.co/proxima-fusion"' in html
    assert "ConStellaration" in html


def test_header_without_links_has_no_nav():
    assert "pf-links" not in header_html("a", "b")


def test_css_targets_generic_plot_class():
    assert PLOT_CLASS == "pf-plot"
    assert ".pf-plot" in CSS
    assert "#pareto-plot" not in CSS
    assert "pf-netron" not in CSS


def test_logo_and_theme_load():
    assert LOGO_SVG.lstrip().startswith("<svg")
    assert THEME is not None


def test_own_colours_class_opts_out_of_dark_recolouring():
    from ui.display.theme import PLOT_OWN_COLORS_CLASS

    assert f":not(.{PLOT_OWN_COLORS_CLASS})" in CSS
