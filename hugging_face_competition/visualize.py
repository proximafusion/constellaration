from constellaration.utils import visualization


def make_visual(boundary):
    vis = visualization.plot_surface(boundary)
    # div = vis.to_html(full_html=False)
    return vis
