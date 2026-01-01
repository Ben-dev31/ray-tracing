
import numpy as np

acne_eps = 1e-2
depth_max = 4

def normalize(x):
    norm = np.linalg.norm(x)
    if norm == 0:
        return x
    return x / norm

def create_Ray(O, D):
    ray = {
        'origin': np.array(O, dtype=float),
        'direction': normalize(np.array(D, dtype=float))
    }
    return ray

def rayAt(ray, t):
    return ray['origin'] + t * ray['direction']

def create_Sphere(C, R, i, ambient=[1, 0.5, 0],
                   diffuse=[1,0,0], specular = [1,1,1], reflection=1):
    return {
        'type': 'sphere',
        'center': np.array(C, dtype=float),
        'radius': float(R),
        'index': int(i),
        'ambient': np.array(ambient, dtype=float),
        'diffuse': np.array(diffuse, dtype=float),
        'specular': np.array(specular, dtype=float),
        'reflection': float(reflection)
    }


def create_Plan(P, n, i, ambient=[0.5, 0.5, 0.5], diffuse=[1,1,1], 
                specular=[1,1,1], reflection=0.0):
    return {
        'type': 'plane',
        'point': np.array(P, dtype=float),
        'normal': normalize(np.array(n, dtype=float)),
        'index': int(i),
        'ambient': np.array(ambient, dtype=float),
        'diffuse': np.array(diffuse, dtype=float),
        'specular': np.array(specular, dtype=float),
        'reflection': float(reflection)
    }


def get_Normal(obj, M):
    if obj['type'] == 'sphere':
        N = M - obj['center']
        return normalize(N)

    elif obj['type'] == 'plane':
        return obj['normal']

    else:
        raise ValueError("Type d'objet inconnu")

def intersect_Sphere(ray, sphere):
    O = ray['origin']
    D = ray['direction']
    C = sphere['center']
    R = sphere['radius']

    OC = O - C

    b = 2 * np.dot(D, OC)
    c = np.dot(OC, OC) - R * R

    delta = b * b - 4 * c

    if delta < 0:
        return np.inf

    sqrt_delta = np.sqrt(delta)

    t1 = (-b - sqrt_delta) / 2
    t2 = (-b + sqrt_delta) / 2

    if t1 > 0:
        return t1
    if t2 > 0:
        return t2

    return np.inf

def intersect_Plan(ray, plane):
    O = ray['origin']
    D = ray['direction']
    P = plane['point']
    n = plane['normal']

    denom = np.dot(D, n)

    if abs(denom) < 1e-6:
        return np.inf

    t = np.dot(P - O, n) / denom

    if t > 0:
        return t

    return np.inf

def intersect_Scene(ray, obj):
    if obj['type'] == 'sphere':
        return intersect_Sphere(ray, obj)
    elif obj['type'] == 'plane':
        return intersect_Plan(ray, obj)
    else:
        return np.inf


def Is_in_Shadow(obj, P, N, scene, light):
    # Direction vers la lumière
    l_dir = normalize(light['position'] - P)
    light_dist = np.linalg.norm(light['position'] - P)

    # Décalage anti-acné
    PE = P + acne_eps * N

    shadow_ray = create_Ray(PE, l_dir)

    for obj_test in scene:
        if obj_test['index'] != obj['index']:
            t = intersect_Scene(shadow_ray, obj_test)
            if t < light_dist:
                return True

    return False

def reflected_ray(dirRay, N):
    return normalize(dirRay - 2 * np.dot(dirRay, N) * N)


