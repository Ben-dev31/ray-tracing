import time
from render_mp import render_single_thread_tiles, render_with_multiprocessing
import animation

# use a small resolution for quick benchmarks
cam = animation.camera.copy()
cam['img_width'] = 320
cam['img_height'] = 200

print("Benchmark: single-threaded")
start = time.time()
img_single = render_single_thread_tiles(animation.scene, cam, animation.Light, tile_size=32, materialShininess=animation.materialShininess)
print(f"Single-threaded: {time.time() - start:.3f}s")

print("Benchmark: multi-process")
start = time.time()
img_mp = render_with_multiprocessing(animation.scene, cam, animation.Light, tile_size=32, num_workers=None, materialShininess=animation.materialShininess)
print(f"Multi-process: {time.time() - start:.3f}s")

# show a quick comparison
import numpy as np
print('Max abs difference:', np.max(np.abs(img_single - img_mp)))
