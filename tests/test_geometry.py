"""Shapes: how much there is of them, how far they reach, and what is seen of them from a side.

Everything the simulator says about a thing starts from these sums: its
weight, where it balances, how high it stands, and where a magnet or a
suction cup that comes down on it lands. Each is checked here against an
answer worked out another way.
"""
import math

import numpy as np
import pytest

from robotsim.geometry import (Element, bounds, cone_mesh, lowest_point, mass_properties, prism_mesh,
                               quat_from_rpy, quat_to_matrix, surface_along, top_surface, wedge_mesh)

RNG = np.random.default_rng(7)


def shapes():
    """One of each kind, each somewhere else and turned its own way."""
    turn = lambda: quat_from_rpy(*RNG.uniform(-math.pi, math.pi, 3))        # noqa: E731
    place = lambda: tuple(RNG.uniform(-0.05, 0.05, 3))                      # noqa: E731
    cone_v, cone_f = cone_mesh(0.03, 0.08)
    prism_v, prism_f = prism_mesh(0.04, 0.03, 6)
    wedge_v, wedge_f = wedge_mesh(0.10, 0.06, 0.04)
    return {
        "box": Element("box", (0.08, 0.05, 0.03), place(), turn()),
        "sphere": Element("sphere", (0.035,), place(), turn()),
        "cylinder": Element("cylinder", (0.025, 0.09), place(), turn()),
        "capsule": Element("capsule", (0.02, 0.06), place(), turn()),
        "cone": Element("mesh", (), place(), turn(), vertices=cone_v, faces=cone_f),
        "prism": Element("mesh", (), place(), turn(), vertices=prism_v, faces=prism_f),
        "wedge": Element("mesh", (), place(), turn(), vertices=wedge_v, faces=wedge_f),
    }


SHAPES = shapes()


def inside(e, points, slack=0.0):
    """Which points are in an element: worked out from what the shape is, not from the code under test."""
    local = (np.asarray(points) - np.asarray(e.position)) @ quat_to_matrix(e.rotation)
    if e.kind == "box":
        return np.all(np.abs(local) <= np.asarray(e.size) / 2 + slack, axis=1)
    if e.kind == "sphere":
        return np.linalg.norm(local, axis=1) <= e.size[0] + slack
    if e.kind == "cylinder":
        r, h = e.size
        return (np.hypot(local[:, 0], local[:, 1]) <= r + slack) & (np.abs(local[:, 2]) <= h / 2 + slack)
    if e.kind == "capsule":
        r, h = e.size
        on_axis = np.column_stack([np.zeros(len(local)), np.zeros(len(local)), np.clip(local[:, 2], -h / 2, h / 2)])
        return np.linalg.norm(local - on_axis, axis=1) <= r + slack
    v, f = e.vertices, e.faces
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return np.all(np.einsum("pfk,fk->pf", local[:, None, :] - a[None, :, :], normal) <= slack + 1e-12, axis=1)


def cloud(e, count=20000):
    """Random points in the box around an element."""
    low, high = bounds([e])
    return RNG.uniform(low - 0.01, high + 0.01, (count, 3))


# ------------------------------------------------------------ how much of it --
@pytest.mark.parametrize("name", list(SHAPES))
def test_volume_and_balance_point_match_a_count_of_points(name):
    e = SHAPES[name]
    points = cloud(e, 400000)
    low, high = bounds([e])
    within = inside(e, points)
    volume = within.mean() * float(np.prod(high - low + 0.02))
    props = mass_properties([e], [1000.0])
    assert props.volume == pytest.approx(volume, rel=0.02)
    assert props.mass == pytest.approx(1000.0 * props.volume)
    assert np.allclose(props.com, points[within].mean(axis=0), atol=0.0012)


@pytest.mark.parametrize("name", list(SHAPES))
def test_how_hard_it_is_to_turn_matches_a_count_of_points(name):
    e = SHAPES[name]
    points = cloud(e, 400000)
    solid = points[inside(e, points)]
    props = mass_properties([e], [1.0])
    arm = solid - props.com
    counted = (np.einsum("ij,ij->i", arm, arm).mean() * np.eye(3) - (arm[:, :, None] * arm[:, None, :]).mean(axis=0))
    assert np.allclose(props.inertia / props.mass, counted, atol=0.03 * float(np.trace(counted)))


def test_exact_volumes_and_a_hollow_ball():
    assert Element("box", (0.1, 0.2, 0.3)).volume() == pytest.approx(0.006)
    assert Element("sphere", (0.1,)).volume() == pytest.approx(4 / 3 * math.pi * 1e-3)
    assert Element("cylinder", (0.1, 0.2)).volume() == pytest.approx(math.pi * 0.002)
    assert Element("capsule", (0.1, 0.2)).volume() == pytest.approx(math.pi * 0.002 + 4 / 3 * math.pi * 1e-3)
    shell = Element("sphere", (0.1,), shell=0.01)
    assert shell.volume() == pytest.approx(4 / 3 * math.pi * (0.1 ** 3 - 0.09 ** 3))
    assert shell.unit_inertia()[0, 0] > Element("sphere", (0.1,)).unit_inertia()[0, 0], "its weight is further out"
    v, f = cone_mesh(0.05, 0.12, sides=28)
    base = 28 / 2 * 0.05 ** 2 * math.sin(2 * math.pi / 28)
    assert Element("mesh", vertices=v, faces=f).volume() == pytest.approx(base * 0.12 / 3)
    assert Element("tube", (0.05, 0.04, 0.1)).volume() == 0.0, "a tube is only drawn"


def test_two_materials_in_one_thing_balance_toward_the_heavy_one():
    head = Element("box", (0.04, 0.04, 0.04), (0.10, 0.0, 0.0))
    handle = Element("cylinder", (0.01, 0.20), (0.0, 0.0, 0.0), quat_from_rpy(0.0, math.pi / 2, 0.0))
    props = mass_properties([head, handle], [7850.0, 700.0])
    m_head, m_handle = 7850.0 * 0.04 ** 3, 700.0 * math.pi * 0.01 ** 2 * 0.20
    assert props.mass == pytest.approx(m_head + m_handle)
    assert props.com[0] == pytest.approx(0.10 * m_head / (m_head + m_handle)) and abs(props.com[1]) < 1e-12
    moments, _axes = props.principal()
    assert moments[0] < moments[1] and moments[1] == pytest.approx(moments[2], rel=0.01)


# -------------------------------------------------------------- how far it reaches --
@pytest.mark.parametrize("name", list(SHAPES))
def test_no_point_of_a_shape_lies_past_its_reach_and_some_point_lies_at_it(name):
    e = SHAPES[name]
    solid = cloud(e, 200000)
    solid = solid[inside(e, solid)]
    for direction in RNG.normal(size=(12, 3)):
        direction /= np.linalg.norm(direction)
        reach = e.support(direction)
        furthest = float(np.max(solid @ direction))
        assert furthest <= reach + 1e-9
        assert furthest > reach - 0.004, "nothing of it is anywhere near where it is said to reach"


def test_the_box_around_a_thing_and_its_lowest_point_when_turned():
    post = Element("cylinder", (0.02, 0.10), (0.0, 0.0, 0.05))
    foot = Element("box", (0.08, 0.06, 0.01), (0.0, 0.0, 0.005))
    low, high = bounds([post, foot])
    assert np.allclose(low, [-0.04, -0.03, 0.0]) and np.allclose(high, [0.04, 0.03, 0.10])
    assert lowest_point([post, foot]) == pytest.approx(0.0)
    on_its_side = quat_from_rpy(math.pi / 2, 0.0, 0.0)
    assert lowest_point([post, foot], on_its_side) == pytest.approx(-0.03)


# ------------------------------------------------- what is seen from a side --
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_surface_found_along_a_line_is_where_the_shape_ends(name):
    """The point that is given is on the shape, just past it the line is out of it, and a line
    said to miss it goes through none of it."""
    e = SHAPES[name]
    low, high = bounds([e])
    hits = 0
    for direction in RNG.normal(size=(6, 3)):
        direction /= np.linalg.norm(direction)
        origins = RNG.uniform(low - 0.01, high + 0.01, (300, 3))
        reach, which, normal = surface_along([e], origins, direction)
        met = np.isfinite(reach)
        hits += int(met.sum())
        assert np.all(which[met] == 0) and np.all(which[~met] == -1)
        ends = origins[met] + reach[met, None] * direction
        assert np.all(inside(e, ends, slack=1e-7)), "the point given is not on the shape"
        assert not np.any(inside(e, ends + 2e-4 * direction)), "the shape goes on past the point given"
        assert np.allclose(np.linalg.norm(normal, axis=1), 1.0)
        assert np.all(normal[met] @ direction > -1e-9), "the surface found faces away"
        for origin in origins[~met][:40]:
            along = origin + np.linspace(-0.3, 0.3, 601)[:, None] * direction
            assert not np.any(inside(e, along, slack=-2e-4)), "a line said to miss the shape goes through it"
    assert hits > 100


def test_from_above_the_highest_thing_under_a_point_is_what_is_met():
    plate = Element("box", (0.20, 0.20, 0.01), (0.0, 0.0, 0.005))
    knob = Element("sphere", (0.02,), (0.05, 0.0, 0.03))
    ghost = Element("box", (0.05, 0.05, 0.5), (-0.05, 0.0, 0.25), collide=False)
    height, which, normal = top_surface([plate, knob, ghost], [(0.05, 0.0), (0.05, 0.015), (-0.05, 0.0), (0.3, 0.0)])
    assert height[0] == pytest.approx(0.05) and which[0] == 1 and np.allclose(normal[0], [0, 0, 1])
    assert height[1] == pytest.approx(0.03 + math.sqrt(0.02 ** 2 - 0.015 ** 2)) and normal[1][1] == pytest.approx(0.75)
    assert height[2] == pytest.approx(0.01) and which[2] == 0, "what does not collide is not there"
    assert height[3] == -np.inf and which[3] == -1 and np.allclose(normal[3], [0, 0, 1])


def test_an_element_carried_along_keeps_its_shape():
    e = SHAPES["wedge"]
    turn, shift = quat_from_rpy(0.3, -0.8, 1.9), np.array([0.2, -0.1, 0.05])
    moved = e.moved(shift, turn)
    R = quat_to_matrix(turn)
    points = cloud(e, 5000)
    assert np.array_equal(inside(e, points), inside(moved, points @ R.T + shift))
    assert moved.volume() == pytest.approx(e.volume())


def test_an_unknown_kind_of_shape_is_refused():
    with pytest.raises(ValueError, match="Unknown element kind 'pyramid'"):
        Element("pyramid", (0.1,))
