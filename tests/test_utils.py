import numpy as np
import pytest
import utils


def test_normalize_non_zero():
    x = np.array([3.0, 4.0, 0.0])
    np.testing.assert_allclose(utils.normalize(x), np.array([0.6, 0.8, 0.0]))


def test_normalize_zero():
    x = np.array([0.0, 0.0, 0.0])
    res = utils.normalize(x)
    # Should return the same zero vector (no division by zero)
    assert np.all(res == x)


def test_create_ray():
    ray = utils.create_Ray([0, 0, 0], [0, 3, 4])
    np.testing.assert_allclose(ray['origin'], np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(ray['direction'], np.array([0.0, 3.0 / 5.0, 4.0 / 5.0]))


def test_rayAt():
    ray = {'origin': np.array([0.0, 0.0, 0.0]), 'direction': np.array([1.0, 0.0, 0.0])}
    assert np.allclose(utils.rayAt(ray, 2.0), np.array([2.0, 0.0, 0.0]))


def test_create_sphere_defaults():
    s = utils.create_Sphere([0, 0, 0], 1, 1)
    assert s['type'] == 'sphere'
    assert isinstance(s['center'], np.ndarray)
    assert isinstance(s['ambient'], np.ndarray)
    assert s['radius'] == 1.0
    assert s['index'] == 1


def test_create_plan_defaults():
    p = utils.create_Plan([0, 0, 0], [0, 0, 5], 2)
    assert p['type'] == 'plane'
    np.testing.assert_allclose(p['normal'], utils.normalize(np.array([0.0, 0.0, 5.0])))


def test_get_normal_sphere_plane():
    s = utils.create_Sphere([1, 0, 0], 1, 1)
    P = np.array([3.0, 0.0, 0.0])
    np.testing.assert_allclose(utils.get_Normal(s, P), np.array([1.0, 0.0, 0.0]))

    pl = utils.create_Plan([0, 0, 0], [0, 0, 1], 2)
    np.testing.assert_allclose(utils.get_Normal(pl, P), pl['normal'])


def test_intersect_sphere_hit_and_miss():
    ray = utils.create_Ray([0, 0, 0], [1, 0, 0])
    sph = utils.create_Sphere([5, 0, 0], 1, 1)
    t = utils.intersect_Sphere(ray, sph)
    assert pytest.approx(t, rel=1e-6) == 4.0

    sph2 = utils.create_Sphere([5, 10, 0], 1, 2)
    t2 = utils.intersect_Sphere(ray, sph2)
    assert t2 == np.inf


def test_intersect_sphere_tangent_and_behind():
    ray = utils.create_Ray([0, 0, 0], [1, 0, 0])
    sph = utils.create_Sphere([5, 1, 0], 1, 1)
    t = utils.intersect_Sphere(ray, sph)
    assert pytest.approx(t, rel=1e-6) == 5.0

    # intersections are behind the ray origin
    ray_back = utils.create_Ray([0, 0, 0], [-1, 0, 0])
    t_back = utils.intersect_Sphere(ray_back, utils.create_Sphere([5, 0, 0], 1, 1))
    assert t_back == np.inf


def test_intersect_plan():
    ray = utils.create_Ray([0, 0, 0], [0, 0, 1])
    plane = utils.create_Plan([0, 0, 5], [0, 0, 1], 1)
    t = utils.intersect_Plan(ray, plane)
    assert pytest.approx(t) == 5.0

    ray_parallel = utils.create_Ray([0, 0, 0], [1, 0, 0])
    assert utils.intersect_Plan(ray_parallel, plane) == np.inf

    # Ray pointing away from the plane (intersection behind the origin)
    ray_behind = utils.create_Ray([0, 0, 10], [0, 0, 1])
    assert utils.intersect_Plan(ray_behind, plane) == np.inf


def test_intersect_scene_unknown():
    ray = utils.create_Ray([0, 0, 0], [1, 0, 0])
    assert utils.intersect_Scene(ray, {'type': 'unknown'}) == np.inf


def test_eclairage_ambient_only_and_zero_light():
    obj = utils.create_Sphere([0, 0, 0], 1, 1, ambient=[0.2, 0.2, 0.2], diffuse=[0, 0, 0], specular=[0, 0, 0])
    light = {
        'position': np.array([0, 0, 10], float),
        'ambient': np.array([0.1, 0.1, 0.1]),
        'diffuse': np.array([0, 0, 0]),
        'specular': np.array([0, 0, 0]),
    }
    P = np.array([0.0, 0.0, 0.0])
    N = np.array([0.0, 0.0, 1.0])
    C = np.array([0.0, 0.0, 20.0])
    col = utils.eclairage(obj, light, P, N, C, 10)
    np.testing.assert_allclose(col, obj['ambient'] * light['ambient'])

    # light below causing dot_ln < 0 should return zero color
    light2 = {
        'position': np.array([0, 0, -10], float),
        'ambient': np.array([0.0, 0.0, 0.0]),
        'diffuse': np.array([1, 1, 1]),
        'specular': np.array([1, 1, 1]),
    }
    col2 = utils.eclairage(obj, light2, P, N, C, 10)
    np.testing.assert_allclose(col2, np.zeros(3))


def test_trace_ray_hit_and_miss():
    ray = utils.create_Ray([0, 0, 0], [1, 0, 0])
    sph = utils.create_Sphere([5, 0, 0], 1, 1, ambient=[0.1, 0.1, 0.1], diffuse=[0, 0, 0], specular=[0, 0, 0])
    scene = [sph]
    light = {
        'position': np.array([0, 0, 10], float),
        'ambient': np.array([0.1, 0.1, 0.1]),
        'diffuse': np.array([0, 0, 0]),
        'specular': np.array([0, 0, 0]),
    }
    C = np.array([0.0, 0.0, -10.0])

    res = utils.trace_ray(ray, scene, light, C, 10)
    assert res is not None
    obj_hit, P, N, col = res
    assert obj_hit is sph
    np.testing.assert_allclose(P, utils.rayAt(ray, 4.0))
    np.testing.assert_allclose(N, utils.normalize(P - sph['center']))
    assert col.shape == (3,)

    # miss
    ray_miss = utils.create_Ray([0, 0, 0], [0, 1, 0])
    assert utils.trace_ray(ray_miss, scene, light, C, 10) is None
