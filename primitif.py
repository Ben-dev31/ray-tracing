
import numpy as np
import matplotlib.pyplot as plt
import random as rd
from utils import *


def trace_ray(ray, scene):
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
    col_ray = obj_hit['ambient']

    return obj_hit, P, N, col_ray


# taille de l'image 
w, h = 800, 800
# nombre d'itérations

img = np.zeros((h, w, 3))

scene = [
    create_Sphere([0, 0, 0], 0.5, 1, ambient=[1, 0.5, 0]),
    create_Plan([0, -0.5, 0], [0, 1, 0], 2, ambient=[0.5, 0.5, 0.5])
]

C = np.array([0., 0.1, 1.1])
Q = np.array([0,0.3,0]) # Orientation de la caméra
r = float(w) / h # rapport d’aspect
# coordonnées de l’écran : x0, y0, x1, y1.
S = (-1.,-1. / r , 1., 1. / r )

for i, x in enumerate(np.linspace(S[0], S[2], w)):
    if i % 10 == 0:
        pass
        #print(i / float(w) * 100, "%")
    for j, y in enumerate(np.linspace(S[1], S[3], h)):
        pixel = np.array([x, y, 0])
        ray_dir = pixel - C
        ray = create_Ray(C, ray_dir)

        res = trace_ray(ray, scene)
        if res is not None:
            _, _, _, color = res
            img[h - j - 1, i] = np.clip(color, 0, 1)


if __name__ == "__main__":
    plt.imshow(img)
    plt.axis('off')
    #plt.savefig("primitive.png", bbox_inches='tight', pad_inches=0)
    plt.show()