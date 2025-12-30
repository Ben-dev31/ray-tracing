
import numpy as np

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

def create_Sphere(C, R, i, ambient=[1, 0.5, 0], diffuse=[1,0,0], specular = [1,1,1]):
    return {
        'type': 'sphere',
        'center': np.array(C, dtype=float),
        'radius': float(R),
        'index': int(i),
        'ambient': np.array(ambient, dtype=float),
        'diffuse': np.array(diffuse, dtype=float),
        'specular': np.array(specular, dtype=float)
    }


def create_Plan(P, n, i, ambient=[0.5, 0.5, 0.5], diffuse=[1,1,1], specular=[1,1,1]):
    return {
        'type': 'plane',
        'point': np.array(P, dtype=float),
        'normal': normalize(np.array(n, dtype=float)),
        'index': int(i),
        'ambient': np.array(ambient, dtype=float),
        'diffuse': np.array(diffuse, dtype=float),
        'specular': np.array(specular, dtype=float)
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

def trace_ray(ray, scene, light, C, materialShininess):
    t_min = np.inf
    obj_hit = None

    for obj in scene:
        t = intersect_Scene(ray, obj)
        if t < t_min:
            t_min = t
            obj_hit = obj

    if obj_hit is None:
        return None

    P = rayAt(ray, t_min)
    N = get_Normal(obj_hit, P)

    shadow = Is_in_Shadow(obj_hit, P, N, scene, light)

    if shadow:
        col_ray = obj_hit['ambient'] * light['ambient']
    else:
        col_ray = eclairage(obj_hit, light, P, N, C, materialShininess)

    return obj_hit, P, N, col_ray



def eclairage(obj, light, P, N, C, materialShininess):
    # Direction lumière
    l = normalize(light['position'] - P)

    # Direction caméra
    c = normalize(C - P)

    # Lambert
    dot_ln = np.dot(l, N)
    if dot_ln < 0:
        return np.zeros(3)

    ambient = obj['ambient'] * light['ambient']
    diffuse = obj['diffuse'] * light['diffuse'] * dot_ln

    # Blinn-Phong
    h = normalize(l + c)
    dot_hn = np.dot(h, N)
    if dot_hn < 0:
        specular = np.zeros(3)
    else:
        specular = obj['specular'] * light['specular'] * (dot_hn ** materialShininess)

    return np.clip(ambient + diffuse + specular, 0, 1)

acne_eps = 1e-4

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



if __name__ == "__main__":
    # Test
    ray = create_Ray([0, 0, 0], [1, 2, 3])
    sphere = create_Sphere([5, 5, 5], 2, 1)
    plan = create_Plan([0, 0, 5], [0, 0, 1], 2) 
    t_sphere = intersect_Sphere(ray, sphere)
    t_plan = intersect_Plan(ray, plan)
    print("Intersection Sphere at t =", t_sphere)
    print("Intersection Plan at t =", t_plan)
    
