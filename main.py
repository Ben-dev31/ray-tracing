
import numpy as np
import matplotlib.pyplot as plt
import random as rd
from utils import *
from tqdm import tqdm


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
        col += coef * col_ray

        coef *= obj['reflection']
        if coef < 1e-3:
            break

        # Décalage anti-acné
        PE = P + acne_eps * N
        new_dir = reflected_ray(ray['direction'], N)
        ray = create_Ray(PE, new_dir)

    return np.clip(col, 0, 1)


# taille de l'image 
w, h = 800, 700
# nombre d'itérations

img = np.zeros((h, w, 3))

scene = [
    create_Sphere([0, 0.01, 0], 0.2, 1, ambient=[1, 0.5, 0], reflection=0.5),
    create_Plan([0, -0.5, 0], [0, 1, 0], 2, ambient=[1, 1, 0.95], reflection=0.01),
    create_Cylinder([0.5, -0.1, 0.], [0, 1, 0], 0.2, 0.4, 3, ambient=[0.2, 0.5, 1], reflection=0.3),
    create_Triangle([-0.4,0,0.5], [-0.2,0.4,0.5], [-0.1,0,0.5], 4, ambient=[0., 1, 0.1], reflection=0.)
]

Light = {
    'position': np.array([5., 5., 0.1]),
    'ambient': np.array([10/100, 5/100, 5/100]),
    'diffuse': np.array([1., 1., 1.]),
    'specular': np.array([1., 1., 1.])
}

materialShininess = 50


C = np.array([0., 0.1, 1.1])
Q = np.array([0.5,0.3,0]) # Orientation de la caméra
r = float(w) / h # rapport d’aspect
# coordonnées de l’écran : x0, y0, x1, y1.
S = (-1.,-1. / r , 1., 1. / r )

for i, x in tqdm(enumerate(np.linspace(S[0], S[2], w)), total=w, desc="Rendering"):
    if i % 10 == 0:
        pass
        #print(i / float(w) * 100, "%")
    for j, y in enumerate(np.linspace(S[1], S[3], h)):
        pixel = np.array([x, y, 0])
        ray_dir = pixel - C
        ray = create_Ray(C, ray_dir)

        color = compute_reflection(ray, scene, Light, C, materialShininess, depth_max)
        img[h - j - 1, i] = color

if __name__ == "__main__":
    plt.imshow(img)
    plt.axis('off')
    plt.savefig("triangle.png", bbox_inches='tight', pad_inches=0)
    plt.show()