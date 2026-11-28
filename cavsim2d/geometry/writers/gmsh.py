"""Primitives the models' ``.geo`` writers emit gmsh entities with.

A whole contour is written by :meth:`cavsim2d.geometry.Profile.write_geo`.
"""


def add_point(cav, pt, pt_indx):
    cav.write(f"\nPoint({pt_indx}) = {{{pt[0]}, {pt[1]}, 0, {0.005}}};")
    pt_indx += 1

    return pt_indx


def add_line(cav, pt_indx, curve_indx):
    cav.write(f"\nLine({curve_indx}) = {{{pt_indx - 2}, {pt_indx - 1}}};\n")
    curve_indx += 1
    return curve_indx


def add_bspline(cav, pt_indx, curve_indx, pts, n_cells=1):
    pts_indx_str = f'{pt_indx - 1}'

    for i in range(n_cells):
        for ii, pt in enumerate(pts):
            pts_indx_str += f', {pt_indx}'
            pt_indx = add_point(cav, pt, pt_indx)

        if i < n_cells-1:
            pts[:, 0] += pts[-1][0]

    cav.write(f"\nBSpline({curve_indx}) = {{{pts_indx_str}}};\n")

    curve_indx += 1
    return pt_indx, curve_indx


def add_bezierspline(cav, pt_indx, curve_indx, pts):
    pts_indx_str = f'{pt_indx - 1}'
    for ii, pt in enumerate(pts):
        pts_indx_str += f', {pt_indx}'
        pt_indx = add_point(cav, pt, pt_indx)

    cav.write(f"\nBezier({curve_indx}) = {{{pts_indx_str}}};\n")

    curve_indx += 1
    return pt_indx, curve_indx


def add_ellipse(cav, pt_indx, curve_indx, start_pt, center_pt, majax_pt, end_pt):
    start_pt_tag = pt_indx - 1

    # write center point
    cav.write(f"\nPoint({pt_indx}) = {{{center_pt[0]}, {center_pt[1]}, 0, {0.005}}};")
    center_pt_tag = pt_indx
    pt_indx += 1

    # write major axis point
    cav.write(f"\nPoint({pt_indx}) = {{{majax_pt[0]}, {majax_pt[1]}, 0, {0.005}}};")
    majax_pt_tag = pt_indx
    pt_indx += 1

    # write end point
    cav.write(f"\nPoint({pt_indx}) = {{{end_pt[0]}, {end_pt[1]}, 0, {0.005}}};")
    end_pt_tag = pt_indx
    pt_indx += 1

    cav.write(
        f"\nEllipse({curve_indx}) = {{{start_pt_tag}, {center_pt_tag}, {majax_pt_tag}, {end_pt_tag}}};\n")  # Ellipse(tag) = {start_point_tag, center_point_tag, major_axis_point_tag, end_point_tag};
    curve_indx += 1

    return pt_indx, curve_indx
