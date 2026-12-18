"""Procedural PBR-style 2D textures for the MuJoCo 'Reality vs. Brain' Flight Dojo."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def generate_dojo_textures(asset_dir: Path) -> dict[str, Path]:
    """Generate deterministic textures for rocky yard, shipping container, crates, and tactical grid."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Dusty/rocky construction-yard ground with damp concrete/puddle patches
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / h
    # Multi-octave smooth spatial noise via FFT filtering
    white = rng.standard_normal((h, w))
    freqs = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.fftfreq(w)[None, :] ** 2
    low = np.real(np.fft.ifft2(np.fft.fft2(white) / (1.0 + 380.0 * freqs)))
    mid = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) / (1.0 + 45.0 * freqs)))
    fine = rng.standard_normal((h, w)) * 0.035

    low = (low - low.min()) / (np.ptp(low) + 1e-8)
    mid = (mid - mid.min()) / (np.ptp(mid) + 1e-8)

    # Warm sandy dirt blended with cool damp slate/concrete patches (like screenshot left panel)
    dirt_rgb = np.array([154.0, 128.0, 102.0])
    stone_rgb = np.array([122.0, 124.0, 122.0])
    dark_earth = np.array([92.0, 76.0, 60.0])

    blend_stone = np.clip((low - 0.42) * 2.6, 0.0, 1.0)[..., None]
    base = (1.0 - blend_stone) * dirt_rgb + blend_stone * stone_rgb
    base = base * (0.80 + 0.36 * mid[..., None]) + fine[..., None] * 255.0
    # Subtle pebble speckles
    pebbles = rng.random((h, w)) > 0.985
    base[pebbles] = dark_earth
    ground_img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    ground_path = asset_dir / "rocky_yard_ground.png"
    ground_img.save(ground_path)

    # 2. Corrugated dark-green industrial shipping container texture (square for cube mapping)
    ch, cw = 256, 256
    cy, cx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    rib_wave = np.sin(2.0 * np.pi * cx / 12.0)
    shade = 0.78 + 0.22 * np.sign(rib_wave) * (np.abs(rib_wave) ** 0.45)
    grime = 0.90 + 0.10 * np.sin(2.0 * np.pi * cy / ch) + rng.normal(0.0, 0.025, (ch, cw))
    green_base = np.array([44.0, 86.0, 60.0])  # Industrial container forest green
    cont = green_base[None, None, :] * (shade * grime)[..., None]
    # Top/bottom steel frame rails & subtle rust wear at base
    cont[:12, :, :] = np.array([36.0, 68.0, 48.0])
    cont[-16:, :, :] = np.array([68.0, 62.0, 52.0])
    cont_path = asset_dir / "shipping_container.png"
    Image.fromarray(np.clip(cont, 0, 255).astype(np.uint8)).save(cont_path)

    # 3. Industrial wooden shipping crate with slats and corner framing
    wh, ww = 256, 256
    wy, wx = np.mgrid[0:wh, 0:ww].astype(np.float32)
    grain = 0.90 + 0.10 * np.sin(wx * 0.35 + 2.5 * np.sin(wy * 0.05)) + rng.normal(0.0, 0.03, (wh, ww))
    wood = np.array([162.0, 121.0, 76.0])[None, None, :] * grain[..., None]
    crate_img = Image.fromarray(np.clip(wood, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(crate_img)
    # Plank seams
    for y_seam in range(32, wh, 32):
        draw.line([(0, y_seam), (ww, y_seam)], fill=(88, 62, 36), width=3)
    # Outer frame + diagonal brace
    border = 18
    draw.rectangle([0, 0, ww - 1, wh - 1], outline=(108, 78, 46), width=border)
    draw.line([(border, border), (ww - border, wh - border)], fill=(118, 86, 52), width=14)
    draw.line([(border, border), (ww - border, wh - border)], fill=(82, 58, 34), width=2)
    crate_path = asset_dir / "wooden_crate.png"
    crate_img.save(crate_path)

    # 4. Dark tactical grid texture for 'WHAT THE CRAZYFLIE KNOWS' floor
    gh, gw = 256, 256
    grid_arr = np.zeros((gh, gw, 3), dtype=np.uint8)
    grid_arr[:, :] = np.array([11, 20, 31], dtype=np.uint8)
    g_img = Image.fromarray(grid_arr)
    g_draw = ImageDraw.Draw(g_img)
    # Subgrid every 32 px, major line at border
    for k in range(0, gw, 32):
        col = (34, 72, 98) if k == 0 else (20, 42, 60)
        w_ln = 2 if k == 0 else 1
        g_draw.line([(k, 0), (k, gh)], fill=col, width=w_ln)
        g_draw.line([(0, k), (gw, k)], fill=col, width=w_ln)
    grid_path = asset_dir / "tactical_grid.png"
    g_img.save(grid_path)

    return {
        "ground": ground_path,
        "container": cont_path,
        "crate": crate_path,
        "tactical_grid": grid_path,
    }
