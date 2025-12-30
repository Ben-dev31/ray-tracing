
import numpy as np
import matplotlib.pyplot as plt
import random as rd
from utils import *


# taille de l'image 
w, h = 800, 800
# nombre d'itérations

img = np.zeros((h, w, 3))

scene = [
    create_Sphere([0, 0, 0], 0.5, 1, ambient=[1, 0.5, 0]),
    create_Plan([0, -0.5, 0], [0, 1, 0], 2, ambient=[0.5, 0.5, 0.5])
]

Light = {
    'position': np.array([-5., 5., 2.]),
    'ambient': np.array([10/100, 5/100, 5/100]),
    'diffuse': np.array([1., 1., 1.]),
    'specular': np.array([1., 1., 1.])
}

materialShininess = 50
acne_eps = 1e-4


C = np.array([0., 0.1, 1.1])
Q = np.array([0.5,0.3,0]) # Orientation de la caméra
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

        res = trace_ray(ray, scene, Light, C, materialShininess)
        if res is not None:
            _, _, _, color = res
            img[h - j - 1, i] = np.clip(color, 0, 1)


if __name__ == "__main__":
    plt.imshow(img)
    plt.axis('off')
    plt.show()