import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def render_tile(args):
    """Compute a rectangular tile.
    args = (x0,x1,y0,y1,scene,camera,light,materialShininess,depth_max)
    Returns (x0,x1,y0,y1,tile_array)
    """
    x0, x1, y0, y1, scene, camera, light, materialShininess, depth_max = args

    # local imports to keep this function pickle-friendly for multiprocessing
    import utils
    import main

    tile_h = y1 - y0
    tile_w = x1 - x0
    tile = np.zeros((tile_h, tile_w, 3), dtype=float)

    for j in range(y0, y1):
        for i in range(x0, x1):
            # sample at pixel center
            ray = utils.generate_ray(i + 0.5, j + 0.5, camera)
            col = main.compute_reflection(ray, scene, light, camera['position'], materialShininess, depth_max)
            tile[j - y0, i - x0] = col

    return (x0, x1, y0, y1, tile)


def render_with_multiprocessing(scene, camera, light, tile_size=32, num_workers=None, materialShininess=50, depth_max=None):
    import utils

    if depth_max is None:
        depth_max = utils.depth_max

    W = camera['img_width']
    H = camera['img_height']

    # Prepare tiles
    tasks = []
    for y in range(0, H, tile_size):
        y1 = min(H, y + tile_size)
        for x in range(0, W, tile_size):
            x1 = min(W, x + tile_size)
            tasks.append((x, x1, y, y1, scene, camera, light, materialShininess, depth_max))

    img = np.zeros((H, W, 3), dtype=float)

    start = time.time()
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(render_tile, t) for t in tasks]
        for fut in as_completed(futures):
            x0, x1, y0, y1, tile = fut.result()
            img[y0:y1, x0:x1] = tile
    end = time.time()
    print(f"[render_mp] multiprocessing render time: {end - start:.3f}s")

    return np.clip(img, 0, 1)


def render_single_thread_tiles(scene, camera, light, tile_size=32, materialShininess=50, depth_max=None):
    import utils

    if depth_max is None:
        depth_max = utils.depth_max

    W = camera['img_width']
    H = camera['img_height']

    img = np.zeros((H, W, 3), dtype=float)

    start = time.time()
    for y in range(0, H, tile_size):
        y1 = min(H, y + tile_size)
        for x in range(0, W, tile_size):
            x1 = min(W, x + tile_size)
            _, _, _, _, tile = render_tile((x, x1, y, y1, scene, camera, light, materialShininess, depth_max))
            img[y:y1, x:x1] = tile
    end = time.time()
    print(f"[render_mp] single-thread render time: {end - start:.3f}s")

    return np.clip(img, 0, 1)


if __name__ == "__main__":
    # simple benchmark run (small resolution)
    import animation
    import utils
    import matplotlib.pyplot as plt
    cam = animation.camera.copy()

    # small test resolution for quick benchmark
    cam = cam.copy()
    cam['img_width'] = 320
    cam['img_height'] = 200

    #print("Starting single-thread run...")
    #img_single = render_single_thread_tiles(animation.scene, cam, animation.Light, tile_size=32, materialShininess=animation.materialShininess)

    print("Starting multi-process run...")
    img_mp = render_with_multiprocessing(animation.scene, cam, animation.Light, tile_size=32, num_workers=None, materialShininess=animation.materialShininess)

    # Quick correctness check
    #diff = np.max(np.abs(img_single - img_mp))
    #print(f"Max absolute difference between single and multi: {diff}")
    
    plt.imshow(img_mp)