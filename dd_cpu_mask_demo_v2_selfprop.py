import os
import numpy as np
import torch
from PIL import Image
import cv2

from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor


# ----------------------------
# Attention collector (stores BOTH cross and self attention)
# ----------------------------
class AttnStoreProcessor(AttnProcessor):
    """
    Stores:
    - cross-attn probs when encoder_hidden_states is not None: [BH, Q, K]
    - self-attn probs when encoder_hidden_states is None:     [BH, Q, Q]
    """
    def __init__(self, cross_list, self_list):
        super().__init__()
        self.cross_list = cross_list
        self.self_list = self_list

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        query = attn.to_q(hidden_states)

        is_cross = encoder_hidden_states is not None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attn_probs = attn.get_attention_scores(query, key, attention_mask)

        if is_cross:
            self.cross_list.append(attn_probs.detach().cpu())
        else:
            self.self_list.append(attn_probs.detach().cpu())

        hidden_states = torch.bmm(attn_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def get_tokens(pipe, prompt):
    ids = pipe.tokenizer(prompt, return_tensors="pt").input_ids[0]
    decoded = [pipe.tokenizer.decode([t]).strip() for t in ids]
    return decoded


def find_token_indices(decoded_tokens, class_words):
    out = {}
    for w in class_words:
        idxs = []
        for i, tok in enumerate(decoded_tokens):
            if w.lower() in tok.lower():
                idxs.append(i)
        out[w] = idxs
    return out


def mode_q_tensors(attn_list):
    """Pick tensors with the most common Q."""
    q_sizes = [a.shape[1] for a in attn_list]
    uniq, cnt = np.unique(np.array(q_sizes), return_counts=True)
    q_mode = int(uniq[np.argmax(cnt)])
    filtered = [a for a in attn_list if a.shape[1] == q_mode]
    return q_mode, filtered


def cross_attn_heat(cross_list, token_indices, out_h, out_w):
    """
    Build cross-attn heatmap in [0,1] for specific tokens.
    Uses mode-Q tensors only.
    """
    if len(token_indices) == 0:
        raise ValueError("token_indices is empty")

    q_mode, filtered = mode_q_tensors(cross_list)
    # print for debug
    print("Cross: Using Q mode:", q_mode, "Num tensors:", len(filtered), "/", len(cross_list))

    maps = []
    for attn in filtered:
        # [BH, Q, K] -> select tokens -> [BH, Q]
        a = attn[:, :, token_indices].mean(dim=2)
        a = a.mean(dim=0)  # avg heads -> [Q]
        a = a - a.min()
        if a.max() > 1e-8:
            a = a / a.max()
        maps.append(a.numpy())

    a_mean = np.mean(np.stack(maps, axis=0), axis=0)  # [Q]
    side = int(np.sqrt(a_mean.shape[0]))
    a2d = a_mean.reshape(side, side)

    heat = cv2.resize(a2d, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    return heat, a2d  # return both upsampled heat and low-res seed (side x side)


def self_attn_matrix(self_list):
    """
    Return averaged self-attn matrix S: [Q, Q] using mode-Q tensors only.
    """
    q_mode, filtered = mode_q_tensors(self_list)
    print("Self:  Using Q mode:", q_mode, "Num tensors:", len(filtered), "/", len(self_list))

    # Average over layers and heads
    mats = []
    for attn in filtered:
        # attn: [BH, Q, Q] -> avg heads -> [Q, Q]
        m = attn.mean(dim=0).numpy()
        mats.append(m)

    S = np.mean(np.stack(mats, axis=0), axis=0)  # [Q, Q]
    # Row-normalize to make it like transition matrix
    S = S / (S.sum(axis=1, keepdims=True) + 1e-8)
    return S


def propagate(seed_2d, S, steps=2):
    """
    seed_2d: [side, side] in [0,1]
    S: [Q, Q] row-normalized (Q = side*side)
    Do a few random-walk steps: v <- S @ v
    """
    side = seed_2d.shape[0]
    v = seed_2d.reshape(-1).astype(np.float32)

    # normalize seed
    v = v - v.min()
    if v.max() > 1e-8:
        v = v / v.max()

    for _ in range(steps):
        v = S @ v
        # re-normalize to keep contrast
        v = v - v.min()
        if v.max() > 1e-8:
            v = v / v.max()

    return v.reshape(side, side)


def make_overlay(img_pil, color_mask):
    img_np = np.array(img_pil.convert("RGB"))
    overlay = (0.6 * img_np + 0.4 * color_mask).astype(np.uint8)
    return Image.fromarray(overlay)


def colorize_mask(mask, num_classes):
    """
    mask: [H,W] with labels 0..num_classes, 255 for uncertain
    """
    H, W = mask.shape
    color = np.zeros((H, W, 3), dtype=np.uint8)
    # simple palette
    if num_classes >= 1: color[mask == 1] = (255, 0, 0)
    if num_classes >= 2: color[mask == 2] = (0, 255, 0)
    if num_classes >= 3: color[mask == 3] = (0, 0, 255)
    color[mask == 255] = (128, 128, 128)
    return color


def main():
    os.makedirs("out_dd_v2", exist_ok=True)

    model_id = "runwayml/stable-diffusion-v1-5"
    prompt = "a photo of a cat sitting on a sofa; cat sofa"
    class_words = ["cat", "sofa"]

    H = W = 384
    steps = 15
    guidance = 7.5

    # thresholds
    uncertain_thr = 0.35  
    prop_steps = 2        

    cross_store = []
    self_store = []

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False
    ).to("cpu")

    pipe.enable_attention_slicing()

    procs = {name: AttnStoreProcessor(cross_store, self_store) for name in pipe.unet.attn_processors.keys()}
    pipe.unet.set_attn_processor(procs)

    decoded = get_tokens(pipe, prompt)
    print("Decoded tokens:", decoded)
    token_map = find_token_indices(decoded, class_words)
    print("Token indices:", token_map)

    img = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=H,
        width=W
    ).images[0]
    img.save("out_dd_v2/gen.png")
    print("Saved out_dd_v2/gen.png")

    # Build cross heats and low-res seeds
    heats_v1 = {}
    seeds_lr = {}
    for c in class_words:
        idxs = token_map[c]
        if len(idxs) == 0:
            print(f"[WARN] '{c}' not found in tokens")
            continue
        heat, seed_lr = cross_attn_heat(cross_store, idxs, H, W)
        heats_v1[c] = heat
        seeds_lr[c] = seed_lr
        Image.fromarray((heat * 255).astype(np.uint8)).save(f"out_dd_v2/heat_v1_{c}.png")

    # V1 mask (cross-only)
    classes = list(heats_v1.keys())
    stack_v1 = np.stack([heats_v1[c] for c in classes], axis=0)
    pred_v1 = np.argmax(stack_v1, axis=0)
    conf_v1 = np.max(stack_v1, axis=0)
    mask_v1 = (pred_v1 + 1).astype(np.uint8)
    mask_v1[conf_v1 < uncertain_thr] = 255
    Image.fromarray(mask_v1).save("out_dd_v2/mask_v1_raw.png")
    color_v1 = colorize_mask(mask_v1, len(classes))
    Image.fromarray(color_v1).save("out_dd_v2/mask_v1_color.png")
    make_overlay(img, color_v1).save("out_dd_v2/overlay_v1.png")
    print("Saved out_dd_v2/overlay_v1.png (cross-only)")

    # V2: self-attn propagation
    S = self_attn_matrix(self_store)

    heats_v2 = {}
    for c in classes:
        seed_lr = seeds_lr[c]  # [side, side]
        side = seed_lr.shape[0]
        if side * side != S.shape[0]:
           
            print(f"[WARN] Q mismatch for class {c}: seed side {side} vs S Q {S.shape[0]}. Skipping self-prop.")
            heats_v2[c] = heats_v1[c]
            continue

        prop_lr = propagate(seed_lr, S, steps=prop_steps)  # [side, side] in [0,1]
        prop_up = cv2.resize(prop_lr, (W, H), interpolation=cv2.INTER_CUBIC)
        prop_up = np.clip(prop_up, 0, 1)

        heat2 = prop_up * heats_v1[c]
        heat2 = heat2 - heat2.min()
        if heat2.max() > 1e-8:
            heat2 = heat2 / heat2.max()

        heats_v2[c] = heat2
        Image.fromarray((prop_up * 255).astype(np.uint8)).save(f"out_dd_v2/prop_{c}.png")
        Image.fromarray((heat2 * 255).astype(np.uint8)).save(f"out_dd_v2/heat_v2_{c}.png")

    stack_v2 = np.stack([heats_v2[c] for c in classes], axis=0)
    pred_v2 = np.argmax(stack_v2, axis=0)
    conf_v2 = np.max(stack_v2, axis=0)
    mask_v2 = (pred_v2 + 1).astype(np.uint8)
    mask_v2[conf_v2 < uncertain_thr] = 255

    Image.fromarray(mask_v2).save("out_dd_v2/mask_v2_raw.png")
    color_v2 = colorize_mask(mask_v2, len(classes))
    Image.fromarray(color_v2).save("out_dd_v2/mask_v2_color.png")
    make_overlay(img, color_v2).save("out_dd_v2/overlay_v2.png")
    print("Saved out_dd_v2/overlay_v2.png (cross + self-prop)")


if __name__ == "__main__":
    main()