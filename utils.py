
import imageio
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
        'reflection': float(reflection),
        'fresnel_F0': 0.5,
        'refraction': 0.,   # poids de la réfraction
        'ior': 1.5,           # indice de réfraction (verre ≈ 1.5)
        "texture": load_texture("textures/verre.jpg")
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
        'reflection': float(reflection),
        'fresnel_F0': 0.0,
        'refraction': 0.,   # poids de la réfraction
        'ior': 1.33 ,          # indice de réfraction (eau ≈ 1.33)
        "texture": load_texture("textures/plan2.jpg")
    }

def create_Cylinder(C, A, R, H, i,
                    ambient=[0.5, 0.5, 0.5], diffuse=[0.8,0,.7], specular=[1,1,1], reflection=0.5):
    return {
        'type': 'cylinder',
        'base': np.array(C, dtype=float),
        'axis': normalize(np.array(A, dtype=float)),
        'radius': float(R),
        'height': float(H),
        'index': int(i),
        'ambient': np.array(ambient),
        'diffuse': np.array(diffuse),
        'specular': np.array(specular),
        'reflection': float(reflection),
        'fresnel_F0': 0.6,
        'refraction': 0.9,   # poids de la réfraction
        'ior': 1.,           # indice de réfraction (air ≈ 1.5)
        
    }
def create_Triangle(P1, P2, P3, i,
                    ambient=[0.5, 0.5, 0.5], diffuse=[0,1,0.0], specular=[1,1,1], reflection=0.5):
    return {
        'type': 'triangle',
        'p1': np.array(P1, dtype=float),
        'p2': np.array(P2, dtype=float),
        'p3': np.array(P3, dtype=float),
        'index': int(i),
        'ambient': np.array(ambient),
        'diffuse': np.array(diffuse),
        'specular': np.array(specular),
        'reflection': float(reflection),
        'fresnel_F0': 0.04,
        'refraction': 0.9,   # poids de la réfraction
        'ior': 1.5           # indice de réfraction (verre ≈ 1.5)
    }

def generate_ray(i, j, camera):
    W = camera['img_width']
    H = camera['img_height']
    w = camera['viewport_width']
    h = camera['viewport_height']
    f = camera['focal_length']
    C = camera['position']

    # Coordonnées écran (centrées)
    x = (i / W - 0.5) * w
    y = (j / H - 0.5) * h

    # Point sur le plan image
    P = np.array([x, y, f])

    # Direction du rayon
    D = normalize(P - C)

    return create_Ray(C, D)



def get_Normal(obj, M):
    if obj['type'] == 'sphere':
        N = M - obj['center']
        return normalize(N)

    elif obj['type'] == 'plane':
        return obj['normal']

    elif obj['type'] == 'cylinder':
        return normal_Cylinder(obj, M)
    elif obj['type'] == 'triangle':
        return normal_Triangle(obj)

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

def normal_Cylinder(cyl, P):
    C = cyl['base']
    A = cyl['axis']
    CP = P - C
    proj = np.dot(CP, A) * A
    N = CP - proj
    return normalize(N)


def intersect_Cylinder(ray, cyl):
    O = ray['origin']
    D = ray['direction']
    C = cyl['base']
    A = cyl['axis']
    R = cyl['radius']
    H = cyl['height']

    OC = O - C

    d_perp = D - np.dot(D, A) * A
    oc_perp = OC - np.dot(OC, A) * A

    a = np.dot(d_perp, d_perp)
    b = 2 * np.dot(d_perp, oc_perp)
    c = np.dot(oc_perp, oc_perp) - R*R

    disc = b*b - 4*a*c
    if disc < 0:
        return np.inf

    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)

    for t in [t1, t2]:
        if t > 1e-4:
            P = O + t*D
            h = np.dot(P - C, A)
            if 0 <= h <= H:
                return t

    return np.inf

def intersect_Triangle(ray, tri):
    O = ray['origin']
    D = ray['direction']
    p1, p2, p3 = tri['p1'], tri['p2'], tri['p3']

    e1 = p2 - p1
    e2 = p3 - p1

    h = np.cross(D, e2)
    a = np.dot(e1, h)
    if abs(a) < 1e-6:
        return np.inf

    f = 1 / a
    s = O - p1
    u = f * np.dot(s, h)
    if u < 0 or u > 1:
        return np.inf

    q = np.cross(s, e1)
    v = f * np.dot(D, q)
    if v < 0 or u + v > 1:
        return np.inf

    t = f * np.dot(e2, q)
    return t if t > 1e-4 else np.inf

def normal_Triangle(tri):
    N = np.cross(tri['p2'] - tri['p1'],
                 tri['p3'] - tri['p1'])
    return normalize(N)


def intersect_Scene(ray, obj):
    if obj['type'] == 'sphere':
        return intersect_Sphere(ray, obj)
    elif obj['type'] == 'plane':
        return intersect_Plan(ray, obj)
    elif obj['type'] == 'cylinder':
        return intersect_Cylinder(ray, obj)
    elif obj['type'] == 'triangle':
        return intersect_Triangle(ray, obj)
    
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

def fresnel_schlick(N, V, F0):
    cos_theta = np.clip(np.dot(N, V), 0.0, 1.0)
    return F0 + (1 - F0) * (1 - cos_theta)**5

def light_attenuation(light, P):
    d = np.linalg.norm(light['position'] - P)
    kc = light['attenuation']['kc']
    kl = light['attenuation']['kl']
    kq = light['attenuation']['kq']
    return 1.0 / (kc + kl*d + kq*d*d)

def refract(I, N, eta):
    # I : direction incidente (normalisée)
    # N : normale (normalisée)
    # eta = n1 / n2

    cosi = np.clip(-np.dot(N, I), -1.0, 1.0)
    sint2 = eta * eta * (1.0 - cosi * cosi)

    if sint2 > 1.0:
        return None  # Réflexion totale interne

    cost = np.sqrt(1.0 - sint2)
    return normalize(eta * I + (eta * cosi - cost) * N)

def compute_refracted_ray(ray, obj, P, N):
    I = ray['direction']
    n1 = 1.0          # air
    n2 = obj['ior']   # matériau

    if np.dot(I, N) > 0:
        # Rayon sortant
        N = -N
        eta = n2 / n1
    else:
        # Rayon entrant
        eta = n1 / n2

    T = refract(I, N, eta)
    return T


# Wrappers pour compatibilité des tests (exposent les fonctions définies dans main.py)
def eclairage(obj, light, P, N, C, materialShininess):
    import main
    # Ensure attenuation key exists to keep backward compatibility with tests
    if 'attenuation' not in light:
        light = dict(light)
        light['attenuation'] = {'kc': 1.0, 'kl': 0.0, 'kq': 0.0}
    return main.eclairage(obj, light, P, N, C, materialShininess)


def trace_ray(ray, scene, light, C, materialShininess):
    import main
    # Ensure attenuation exists for compatibility
    if 'attenuation' not in light:
        light = dict(light)
        light['attenuation'] = {'kc': 1.0, 'kl': 0.0, 'kq': 0.0}
    return main.trace_ray(ray, scene, light, C, materialShininess)

def sphere_uv(P, sphere):
    p = normalize(P - sphere['center'])
    u = 0.5 + np.arctan2(p[2], p[0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(p[1]) / np.pi
    return u, v

def plane_uv(P, scale=1.0):
    u = (P[0] * scale) % 1.0
    v = (P[2] * scale) % 1.0
    return u, v

def sample_texture(texture, u, v):
    h, w, _ = texture.shape
    x = int(u * (w - 1))
    y = int((1 - v) * (h - 1))
    return texture[y, x]

def load_texture(path):
    img = imageio.imread(path).astype(np.float32) / 255.0
    return img
