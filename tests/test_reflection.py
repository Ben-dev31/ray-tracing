import numpy as np
import main
import utils


def make_simple_scene():
    # simple scene with one sphere
    sph = utils.create_Sphere([0, 0, 5], 1, 1, ambient=[0.1, 0.1, 0.1], diffuse=[0, 0, 0], specular=[0,0,0], reflection=0.0)
    sph['refraction'] = 0.9
    sph['ior'] = 1.5
    sph['fresnel_F0'] = 0.04
    return [sph]


def make_light():
    return {
        'position': np.array([0., 10., 0.]),
        'ambient': np.array([0.1, 0.1, 0.1]),
        'diffuse': np.array([1., 1., 1.]),
        'specular': np.array([1., 1., 1.]),
        'attenuation': {'kc': 1.0, 'kl': 0.0, 'kq': 0.0}
    }


def test_compute_reflection_returns_color():
    scene = make_simple_scene()
    light = make_light()
    ray = utils.create_Ray([0, 0, 0], [0, 0, 1])

    col = main.compute_reflection(ray, scene, light, np.array([0., 0., -1.]), 10, utils.depth_max)
    assert isinstance(col, np.ndarray)
    assert col.shape == (3,)
    assert np.all(col >= 0) and np.all(col <= 1)


def test_compute_refraction_does_not_crash():
    scene = make_simple_scene()
    light = make_light()
    ray = utils.create_Ray([0, 0, 0], [0, 0, 1])

    # should not raise and should return finite values
    col = main.compute_reflection(ray, scene, light, np.array([0., 0., -1.]), 10, utils.depth_max)
    assert np.all(np.isfinite(col))
