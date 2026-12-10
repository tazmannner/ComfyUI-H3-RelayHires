"""Low-RAM fused RelayVSR Flash decoder + GPU area downscaler.

Stock VSRDecode allocates the entire x2/x4 video at full 2688x1536 (17.9 GB float32 for 15 s)
in host RAM before ImageScale allocates another 9.0 GB at 1920x1088. On long 1 MP full-stack
graphs (Pass 1 + De-Rope + FaceDetail + RelayVSR), that extra 18 GB spikes host RAM past 92 GB.

H3VSRDecodeResize runs RelayFlash's exact keyframe decode_frame loop, performs the area resize
immediately on GPU per frame, and streams directly into one contiguous (T, H, W, 3) CPU buffer
via HostWriter — cutting ~18 GB of host RAM and ~4-6 s of CPU resize with bit-identical pixels.
"""
import logging

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_prefetch
import comfy.utils
from comfy.ldm.wan.model_vsr import relay_keyframes

log = logging.getLogger("H3RelayHires")


class H3VSRDecodeResize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "samples": ("LATENT",),
                "images": ("IMAGE", {"tooltip": "The same low-quality video given to RelayVSRConditioning."}),
                "detail": ("FLOAT", {
                    "default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Detail blend added on top of bicubic upscale (0.75 recommended for 1 MP anime).",
                }),
                "width": ("INT", {
                    "default": 1920, "min": 0, "max": 8192, "step": 16,
                    "tooltip": "Target output width (0 = keep native x2/x4 RelayVSR width).",
                }),
                "height": ("INT", {
                    "default": 1088, "min": 0, "max": 8192, "step": 16,
                    "tooltip": "Target output height (0 = keep native x2/x4 RelayVSR height).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "H3RelayHires"
    DESCRIPTION = (
        "Low-RAM fused RelayVSR Flash decoder + GPU area resize: decodes each frame and resizes on GPU "
        "before streaming to host RAM, saving ~18 GB RAM on 15 s 1 MP -> 1920 clips."
    )

    @torch.inference_mode()
    def decode(self, vae, samples, images, detail=0.75, width=1920, height=1088):
        vae.throw_exception_if_invalid()
        samples_in = samples["samples"]
        fsm = vae.first_stage_model

        # Fallback if a non-RelayFlash VAE is passed
        if not (hasattr(fsm, "decode_frame") and hasattr(fsm, "prepare_condition") and hasattr(fsm, "decode_output_shape")):
            decoded = vae.decode(samples_in, vae_options={"lq_images": images, "detail": detail})
            decoded = decoded.reshape(-1, *decoded.shape[-3:])
            if width > 0 and height > 0 and (decoded.shape[1] != height or decoded.shape[2] != width):
                out = torch.empty((decoded.shape[0], height, width, decoded.shape[3]), dtype=decoded.dtype)
                for s in range(0, decoded.shape[0], 32):
                    e = min(decoded.shape[0], s + 32)
                    c = decoded[s:e].to(mm.get_torch_device()).movedim(-1, 1)
                    c = F.interpolate(c.float(), size=(height, width), mode="area").movedim(1, -1)
                    out[s:e] = c.to(out.dtype).cpu()
                return (out,)
            return (decoded,)

        b, _, _, lat_h, lat_w = samples_in.shape
        frames, lq_h, lq_w = images.shape[:3]
        _, _, _, full_h, full_w = fsm.decode_output_shape(samples_in.shape, lq_images=images, detail=detail)
        out_h = height if height > 0 else full_h
        out_w = width if width > 0 else full_w
        need_resize = (out_h != full_h or out_w != full_w)

        with mm.cuda_device_context(vae.device):
            memory_used = vae.memory_used_decode(samples_in.shape, vae.vae_dtype)
            with comfy.model_prefetch.pause_malloc_graph():
                mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
                out = torch.empty(
                    (b, frames, out_h, out_w, 3),
                    device=vae.output_device,
                    dtype=vae.vae_output_dtype(),
                )

            device = vae.device
            x = samples_in.to(device=device, dtype=vae.vae_dtype)
            depth = len(fsm.backbone.blocks)
            keyframes = relay_keyframes(frames)
            freqs = fsm.grid_rope(0, lat_h, lat_w, device)
            freqs_past = fsm.grid_rope(-1, lat_h, lat_w, device)
            pbar = comfy.utils.ProgressBar(frames)

            with mm.HostWriter(device, out, (b, out_h, out_w, 3)) as writer, comfy.utils.model_trange(
                frames, desc=f"H3VSRDecodeResize ({out_w}x{out_h})", unit="frame"
            ) as console:
                start = fsm.prepare_condition(x[:, :, 0], freqs)
                for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
                    mm.throw_exception_if_processing_interrupted()
                    end = fsm.prepare_condition(x[:, :, min(window + 1, len(keyframes) - 1)], freqs)
                    condition = list(zip(start, end))
                    history = [None] * depth
                    lr_window = images[first:last + 1].to(device=device)[..., :3].movedim(-1, 1) * 2.0 - 1.0
                    lr_window = F.pad(
                        lr_window,
                        (0, lat_w * fsm.latent_stride - lq_w, 0, lat_h * fsm.latent_stride - lq_h),
                        mode="replicate",
                    )
                    for i, frame in enumerate(range(first, last + 1)):
                        decoded, history = fsm.decode_frame(
                            lr_window[i:i + 1].expand(b, -1, -1, -1),
                            x.dtype, freqs, freqs_past, condition, history, detail,
                        )
                        if window == 0 or frame > first:
                            img = decoded[..., :full_h, :full_w].add_(1.0).div_(2.0).clamp_(0.0, 1.0)
                            if need_resize:
                                img = F.interpolate(img.float(), size=(out_h, out_w), mode="area")
                            writer.write(out[:, frame], img.movedim(1, -1).to(out.dtype))
                            pbar.update(1)
                            console.update(1)
                    start = end

        return (out.reshape(-1, out_h, out_w, 3),)


NODE_CLASS_MAPPINGS = {"H3VSRDecodeResize": H3VSRDecodeResize}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3VSRDecodeResize": "H3 VSR Decode + Resize (Low-RAM GPU Area -> 1920)"
}
