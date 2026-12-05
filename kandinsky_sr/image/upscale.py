"""The reference's tiled one-step pipeline (KandinskyImageSRPipeline.__call__) on ComfyUI's model management and a
stock FLUX VAE: LQ tiles of tile_size / factor with replicate padding up to one tile, bicubic to tile_size, VAE
encode, one transformer step, corrected = lq - t * prediction, VAE decode, boundary-aware Hann blend, crop."""
import functools
import logging
import threading
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

from ..kernels import fused
from . import vae_fast

from tqdm import tqdm

log = logging.getLogger("KandinskySR")

CREATIVITY_TIMESTEPS = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


class _DeduplicateDynamicVramLog(logging.Filter):
    """Показывает сообщение 'prepared for dynamic VRAM loading' один раз на модель и скрывает повторы на тайлах."""
    def __init__(self):
        super().__init__()
        self.seen = set()
        self.last_record = None
        self.last_result = True
        self._lock = threading.Lock()

    def filter(self, record):
        with self._lock:
            if record is self.last_record:
                return self.last_result
            self.last_record = record
            msg = record.getMessage()

            # Заглушаем спам в консоли, особенно от aimdo в режиме kernels=fast
            if "hostbuf_grow" in msg:
                self.last_result = False
                return False
            if any(phrase in msg for phrase in ("prepared for dynamic VRAM loading", "0 models unloaded")):
                if msg in self.seen:
                    self.last_result = False
                    return False
                self.seen.add(msg)

            self.last_result = True
            return True

    def __enter__(self):
        root = logging.getLogger()
        root.addFilter(self)
        for h in root.handlers:
            h.addFilter(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        root = logging.getLogger()
        root.removeFilter(self)
        for h in root.handlers:
            h.removeFilter(self)
        return False


def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def tile_grid(height, width, factor, tile_size=1024, overlap=0.25):
    """LQ tile side, and the tops and lefts of the tiles on the image padded to at least one tile."""
    lq_tile = tile_size // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    return lq_tile, tile_positions(max(height, lq_tile), lq_tile, stride), tile_positions(max(width, lq_tile), lq_tile, stride)


def hann(length, start, end, device):
    w = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(length, device=device) / length)
    if start:
        w[: length // 2] = 1.0
    if end:
        w[length // 2:] = 1.0
    return w


def window(size, top, bottom, left, right, device):
    """The reference's boundary_aware_window: a Hann window whose halves at the image border are flat."""
    return hann(size, top, bottom, device)[:, None] * hann(size, left, right, device)[None, :]


def estimate_memory(tile_batch, tile_size=1024):
    """Peak activation memory of one bf16 transformer call: 252 / 484 / 964 / 1924 MiB for 1 / 2 / 4 / 8 tiles of
    4,096 tokens, measured on an RTX 3090, plus room for the tile's latents and prediction."""
    return tile_batch * (tile_size // 16) ** 2 * 62 * 1024 + 256 * 2**20


@functools.cache
def _fast_available(device):
    if not fused.available(device):
        log.warning("Kandinsky Image SR: kernels=fast needs CUDA and Triton; running the exact ops on %s", device)
        return False
    return True


def upscale_image(model, vae, image, factor, timestep, tile_batch=1, progress=None, kernels="exact", stitch="pixels"):
    """image: [H, W, 3] float in [0, 1] on the CPU. Returns [H * factor, W * factor, 3] float32 on the CPU.
    kernels: "exact" (the reference's ops, the stock VAE calls) or "fast" (fused kernels where the device runs them, and
    vae_fast's encode and float16 decode)."""
    patcher = model.patcher
    device = patcher.load_device
    fast = kernels == "fast" and _fast_available(device)
    dit = patcher.model
    t_index = model.timestep_index(timestep)
    tile_size, scaling = model.tile_size, model.scaling_factor
    height, width = image.shape[:2]

    # contiguous NCHW as in the reference: CPU bicubic takes another kernel (other rounding) on a channels-last view
    pixels = image.movedim(-1, 0).unsqueeze(0).float().clamp(0.0, 1.0).contiguous()
    lq_tile, tops, lefts = tile_grid(height, width, factor, tile_size, model.overlap)

    if stitch == "latent":
        # Выравниваем координатную сетку под шаг латента FLUX VAE (8 пикселей на выходе)
        align = 8 // factor
        tops = [t - (t % align) for t in tops]
        lefts = [l - (l % align) for l in lefts]
        req_h = max(lq_tile, tops[-1] + lq_tile)
        req_w = max(lq_tile, lefts[-1] + lq_tile)
        req_h += (align - req_h % align) % align
        req_w += (align - req_w % align) % align
        pad_h, pad_w = max(0, req_h - height), max(0, req_w - width)
    else:
        pad_h, pad_w = max(0, lq_tile - height), max(0, lq_tile - width)

    if pad_h or pad_w:
        pixels = F.pad(pixels, (0, pad_w, 0, pad_h), mode="replicate")

    out_h, out_w = pixels.shape[-2] * factor, pixels.shape[-1] * factor

    if stitch == "latent":
        lat_tile = tile_size // 8
        accumulator = torch.zeros(1, 16, out_h // 8, out_w // 8, device=device)
        weights = torch.zeros(1, 1, out_h // 8, out_w // 8, device=device)
    else:
        accumulator = torch.zeros(1, 3, out_h, out_w, device=device)
        weights = torch.zeros(1, 1, out_h, out_w, device=device)

    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]
    transformer_options = {"prefetch_dynamic_vbars": patcher.is_dynamic()}
    # both models once per image with the larger of the transformer's and the VAE decode's working memory; the VAE's
    # own calls below then find it loaded
    vae_decode = vae.memory_used_decode((tile_batch, 16, tile_size // 8, tile_size // 8), vae.vae_dtype)
    comfy.model_management.load_models_gpu(
        [patcher, vae.patcher],
        memory_required=max(estimate_memory(tile_batch, tile_size), vae_decode)
    )

    pbar = tqdm(total=len(cells), desc="Kandinsky ImageSR", unit="tile", dynamic_ncols=True)
    try:
        for start in range(0, len(cells), tile_batch):
            comfy.model_management.throw_exception_if_processing_interrupted()
            chunk = cells[start:start + tile_batch]
            tiles = [F.interpolate(pixels[:, :, tops[r]:tops[r] + lq_tile, lefts[c]:lefts[c] + lq_tile], size=(tile_size, tile_size),
                                   mode="bicubic", align_corners=False) for r, c in chunk]
            tiles = torch.cat(tiles).clamp(0.0, 1.0)
            if fast:
                lq = vae_fast.encode(vae, tiles.to(vae.device)).to(device) * scaling
            else:
                lq = vae.encode(tiles.movedim(1, -1)).to(device).float() * scaling

            with comfy.model_management.cuda_device_context(device):
                prediction = dit(lq.to(dit.dtype), t_index, fast, transformer_options=transformer_options).float()
            corrected = lq - timestep * prediction

            if stitch == "latent":
                lat_chunk = corrected / scaling
                for i, (r, c) in enumerate(chunk):
                    w = window(lat_tile, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1, device)[None, None]
                    top, left = (tops[r] * factor) // 8, (lefts[c] * factor) // 8
                    accumulator[:, :, top:top + lat_tile, left:left + lat_tile] += lat_chunk[i:i + 1] * w
                    weights[:, :, top:top + lat_tile, left:left + lat_tile] += w
            else:
                if fast:
                    decoded = vae_fast.decode(vae, (corrected / scaling).to(vae.device)).to(device)
                else:
                    decoded = vae.decode(corrected / scaling).to(device).movedim(-1, 1)

                for i, (r, c) in enumerate(chunk):
                    w = window(tile_size, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1, device)[None, None]
                    top, left = tops[r] * factor, lefts[c] * factor
                    accumulator[:, :, top:top + tile_size, left:left + tile_size] += decoded[i:i + 1] * w
                    weights[:, :, top:top + tile_size, left:left + tile_size] += w

            if progress is not None:
                progress.update(len(chunk))
            pbar.update(len(chunk))
    finally:
        pbar.close()

    merged = accumulator / weights.clamp_min(1e-6)

    if stitch == "latent":
        lat_h, lat_w = merged.shape[-2], merged.shape[-1]
        d_tile = 128       # 128 в латентах = 1024x1024 в пикселях
        d_overlap = 16     # 128 пикселей перекрытия для бесшовной склейки
        d_step = d_tile - d_overlap

        d_tops = list(range(0, max(1, lat_h - d_tile + 1), d_step))
        if not d_tops or d_tops[-1] + d_tile < lat_h:
            d_tops.append(max(0, lat_h - d_tile))
        d_tops = sorted(list(set(d_tops)))

        d_lefts = list(range(0, max(1, lat_w - d_tile + 1), d_step))
        if not d_lefts or d_lefts[-1] + d_tile < lat_w:
            d_lefts.append(max(0, lat_w - d_tile))
        d_lefts = sorted(list(set(d_lefts)))

        rgb_acc = torch.zeros(1, 3, lat_h * 8, lat_w * 8, device=device)
        rgb_w = torch.zeros(1, 1, lat_h * 8, lat_w * 8, device=device)
        px_tile = d_tile * 8

        vae_cells = [(r, top, c, left) for r, top in enumerate(d_tops) for c, left in enumerate(d_lefts)]
        vae_pbar = tqdm(total=len(vae_cells), desc="Kandinsky VAE Decode", unit="tile", dynamic_ncols=True)
        try:
            for r, top, c, left in vae_cells:
                comfy.model_management.throw_exception_if_processing_interrupted()
                th = min(d_tile, lat_h - top)
                tw = min(d_tile, lat_w - left)
                sub_lat = merged[:, :, top:top + th, left:left + tw]

                if fast:
                    dec = vae_fast.decode(vae, sub_lat.to(vae.device)).to(device)
                else:
                    dec = vae.decode(sub_lat).to(device).movedim(-1, 1)

                w = window(px_tile, r == 0, r == len(d_tops) - 1, c == 0, c == len(d_lefts) - 1, device)[None, None]
                w = w[:, :, :th * 8, :tw * 8]
                rgb_acc[:, :, top * 8:(top + th) * 8, left * 8:(left + tw) * 8] += dec * w
                rgb_w[:, :, top * 8:(top + th) * 8, left * 8:(left + tw) * 8] += w
                vae_pbar.update(1)
        finally:
            vae_pbar.close()

        out = (rgb_acc / rgb_w.clamp_min(1e-6))[:, :, :height * factor, :width * factor]

        # Локальный перенос цвета и контраста
        ref = pixels[:, :, :height, :width].to(device)
        blur_h, blur_w = max(1, height // 16), max(1, width // 16)
        ref_low = F.interpolate(F.interpolate(ref, size=(blur_h, blur_w), mode="area"), size=(height * factor, width * factor), mode="bilinear", align_corners=False)
        out_low = F.interpolate(F.interpolate(out, size=(blur_h, blur_w), mode="area"), size=(height * factor, width * factor), mode="bilinear", align_corners=False)
        out = (out - out_low + ref_low).clamp(0.0, 1.0)
    else:
        out = merged[:, :, :height * factor, :width * factor]

    return out[0].movedim(0, -1).cpu()


def upscale(model, vae, images, factor, creativity=4, tile_batch=1, kernels="exact", stitch="pixels"):
    """images: IMAGE [B, H, W, 3]. creativity 0-8 picks the factor's calibrated timestep (4 is the release default)."""
    timestep = CREATIVITY_TIMESTEPS[factor][creativity]
    lq_tile, tops, lefts = tile_grid(images.shape[1], images.shape[2], factor, model.tile_size, model.overlap)
    progress = comfy.utils.ProgressBar(images.shape[0] * len(tops) * len(lefts))
    with _DeduplicateDynamicVramLog():
        results = list()
        for image in images:
            results.append(upscale_image(model, vae, image, factor, timestep, tile_batch, progress, kernels, stitch))
        return torch.stack(results)
