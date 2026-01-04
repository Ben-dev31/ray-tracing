
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from utils import *
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import time



def eclairage(obj, light, P, N, C, materialShininess):
    # Direction lumière
    l = normalize(light['position'] - P)

    # Direction caméra
    c = normalize(C - P)

    # Lambert
    dot_ln = np.dot(l, N)
    if dot_ln < 0:
        return np.zeros(3)

    atten = light_attenuation(light, P)
    ambient = obj['ambient'] * light['ambient']

    if obj.get('texture') is not None:
        if obj['type'] == 'sphere':
            u, v = sphere_uv(P, obj)
        elif obj['type'] == 'plane':
            u, v = plane_uv(P, scale=1.0)
       
        kd = sample_texture(obj['texture'], u, v)
    else:
        kd = obj['diffuse']

    diffuse = kd * light['diffuse'] * dot_ln * atten



    # Blinn-Phong
    h = normalize(l + c)
    dot_hn = np.dot(h, N)
    if dot_hn < 0:
        specular = np.zeros(3)
    else:
        V = normalize(C - P)
        F = fresnel_schlick(N, V, obj['fresnel_F0'])

        specular = obj['specular']* light['specular']* (dot_hn ** materialShininess)* F* atten
        

    return np.clip(ambient + diffuse + specular, 0, 1)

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


def compute_reflection(rayTest, scene, light, C, materialShininess, depth_max):
    col = np.zeros(3)
    coef = 1.0
    ray = rayTest

    for _ in range(depth_max):
        res = trace_ray(ray, scene, light, C, materialShininess)
        if res is None:
            break

        obj, P, N, col_ray = res

        # flux entrant pour cette intersection
        local_coef = coef
        col += local_coef * col_ray

        # Fresnel (proportion réfléchie)
        V = normalize(-ray['direction'])
        F = fresnel_schlick(N, V, obj['fresnel_F0'])

        # coefficient pour la réflexion (suite des rebonds)
        reflection_coef = local_coef * obj.get('reflection', 0.0) * F
        # coefficient pour la transmission (réfraction)
        transmission_coef = local_coef * obj.get('refraction', 0.0) * (1.0 - F)

        # Réfraction (si présente)
        if obj.get('refraction', 0) > 0:
            T = compute_refracted_ray(ray, obj, P, N)
            if T is not None:
                # Choisir le sens de l'offset anti-acné selon entrée/sortie
                if np.dot(ray['direction'], N) < 0:
                    PE = P - acne_eps * N
                else:
                    PE = P + acne_eps * N

                refr_ray = create_Ray(PE, T)

                col_refr = compute_reflection(refr_ray, scene, light, C, materialShininess, depth_max - 1)

                col += transmission_coef * col_refr

        # Mettre à jour le coefficient pour les rebonds réfléchis
        coef = reflection_coef

        if coef < 1e-3:
            break

        # Décalage anti-acné pour le rayon réfléchi
        PE = P + acne_eps * N
        new_dir = reflected_ray(ray['direction'], N)
        ray = create_Ray(PE, new_dir)

    return np.clip(col, 0, 1)


# taille de l'image 
w, h = 800, 700
# nombre d'itérations

img = np.zeros((h, w, 3))

scene = [
    create_Sphere([0, 0.01, 1], 0.2, 1, ambient=[1, 0.5, 0], reflection=0.5),
    create_Plan([0, -0.5, 1], [0, 1, 0], 2, ambient=[1, 1, 0.95], reflection=0.01),
    create_Cylinder([0.5, -0.1, 1], [0, 1, 0], 0.2, 0.4, 3, ambient=[0.2, 0.5, 1], reflection=0.3),
    create_Triangle([-0.5,-0.1,0.6], [-0.3,0.4,0.6], [-0.2,-0.1,0.6], 4, ambient=[0., 1, 0.1], reflection=0.)
]

Light = {
    'position': np.array([3., 3., 0.]),
    'ambient': np.array([30/100, 30/100, 30/100]),
    'diffuse': np.array([1., 1., 1.]),
    'specular': np.array([1., 1., 1.]),
    'attenuation': {
        'kc': 1.0,
        'kl': 0.9,
        'kq': 0.8
    }
}


camera = {
    'position': np.array([0., 0., 0.]),
    'focal_length': 1.0,
    'viewport_width': 2.0,
    'viewport_height': 2.0,
    'img_width': w,
    'img_height': h
}


materialShininess = 50


C = np.array([0., 0.1, 1.1])
Q = np.array([0.5,0.3,0]) # Orientation de la caméra
r = float(w) / h # rapport d’aspect
# coordonnées de l’écran : x0, y0, x1, y1.
S = (-1.,-1. / r , 1., 1. / r )



def render_with_antialiasing(scene, camera, light):
    img = np.zeros((h, w, 3))

    samples = [
        (0.25, 0.25),
        (0.75, 0.25),
        (0.25, 0.75),
        (0.75, 0.75)
    ]

    for j in tqdm(range(h), desc="Frame rendering"):
        for i in range(w):
            col = np.zeros(3)

            for dx, dy in samples:
                ray = generate_ray(i + dx, j + dy, camera)
                col += compute_reflection(
                    ray, scene, light, camera['position'],
                    materialShininess, depth_max
                )

            img[h - j - 1, i] = col / len(samples)
    return img

def orbit_camera(center, radius, angle):
    x = center[0] + radius * np.cos(angle)
    z = center[2] + radius * np.sin(angle)
    y = center[1]
    return np.array([x, y, z])


def render_row(args):
    j, scene, camera, light, materialShininess, depth_max = args

    w = camera['img_width']
    h = camera['img_height']

    row = np.zeros((w, 3))

    samples = [
        (0.25, 0.25),
        (0.75, 0.25),
        (0.25, 0.75),
        (0.75, 0.75)
    ]

    for i in range(w):
        col = np.zeros(3)

        for dx, dy in samples:
            ray = generate_ray(i + dx, j + dy, camera)
            col += compute_reflection(
                ray, scene, light, camera['position'],
                materialShininess, depth_max
            )

        row[i] = col / len(samples)

    return j, row


def render_no_antialiasing(scene, light, camera):
    img = np.zeros((h, w, 3))

    # Itérer de la même façon que pour l'anticrénelage et appliquer un flip vertical
    for j in range(h):
        for i in range(w):
            ray = generate_ray(i, j, camera)
            col = compute_reflection(ray, scene, light, camera['position'], materialShininess, depth_max)
            img[h - j - 1, i] = col

    return np.clip(img, 0, 1)

def render_scene(scene, light, camera, antialiasing=True):
    if antialiasing:
        return render_with_antialiasing(scene, camera, light)
    else:
        return render_no_antialiasing(scene, light, camera)

def render_with_antialiasing_mp(scene, camera, light):
    h = camera['img_height']
    w = camera['img_width']
    img = np.zeros((h, w, 3))

    args = [
        (j, scene, camera, light, materialShininess, depth_max)
        for j in range(h)
    ]

    with Pool(processes=cpu_count()) as pool:
        for j, row in tqdm(
            pool.imap_unordered(render_row, args),
            total=h,
            desc="Rendering (MP)"
        ):
            img[h - j - 1] = row

    return np.clip(img, 0, 1)

def render_scene_pm(scene, light, camera, antialiasing=True, multiprocess=True):
    if antialiasing:
        if multiprocess:
            return render_with_antialiasing_mp(scene, camera, light)
        else:
            return render_with_antialiasing(scene, camera, light)
    else:
        return render_no_antialiasing(scene, light, camera)



if __name__ == "__main__":
    frames = []
    N = 30
    Camera = camera.copy()
    for k in range(N):
        print(f'Rendering frame {k+1}/{N}')
        theta = 2 * np.pi * k / N
        C = orbit_camera(center=np.array([0,0,0]), radius=6.0, angle=theta)
        Camera['position'] = C
        img = render_scene_pm(scene, Light, Camera, antialiasing=True, multiprocess=True)

        frames.append((img * 255).astype(np.uint8))

    for frame in frames:
        plt.imshow(frame)
        plt.axis('off')
        plt.savefig(f'frame_{frames.index(frame):03d}.png', bbox_inches='tight', pad_inches=0)
    imageio.mimwrite('animation.gif', frames, fps=20)


