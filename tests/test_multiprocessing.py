import numpy as np
import render_mp
import animation


def test_multi_matches_single_small():
    cam = animation.camera.copy()
    cam['img_width'] = 160
    cam['img_height'] = 120

    img_single = render_mp.render_single_thread_tiles(animation.scene, cam, animation.Light, tile_size=32, materialShininess=animation.materialShininess)
    img_mp = render_mp.render_with_multiprocessing(animation.scene, cam, animation.Light, tile_size=32, num_workers=2, materialShininess=animation.materialShininess)

    assert img_single.shape == (cam['img_height'], cam['img_width'], 3)
    assert img_mp.shape == img_single.shape
    # ensure results are numerically close
    assert np.allclose(img_single, img_mp, atol=1e-6)
