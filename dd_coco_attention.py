import os
import numpy as np
import torch
from PIL import Image
import cv2

from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor


# ----------------------------
# Attention collector (cross + self)
# ----------------------------
class AttnStoreProcessor(AttnProcessor):
    """
    Stores:
    - cross-attn: [BH, Q, K] when encoder_hidden_states is not None
    - self-attn:  [BH, Q, Q] when encoder_hidden_states is None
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


# ----------------------------
# Preprocess: letterbox (keep aspect ratio) to target x target
# ----------------------------
def letterbox_image_and_mask(img_pil, mask_np, bboxes, target=384):
    """
    img_pil: PIL RGB
    mask_np: HxW uint8 (0..K)
    bboxes: list of (class_index, x1,y1,x2,y2) in original image coords
    Returns:
      img_lb: PIL RGB (target,target)
      mask_lb: (target,target) uint8
      bboxes_lb: list of scaled+shifted bboxes in letterboxed coords
    """
    W, H = img_pil.size
    scale = target / max(W, H)
    new_w = int(round(W * scale))
    new_h = int(round(H * scale))

    # resize
    img_rs = img_pil.resize((new_w, new_h), resample=Image.BILINEAR)
    mask_rs = cv2.resize(mask_np, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # pad
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2

    canvas = Image.new("RGB", (target, target), (0, 0, 0))
    canvas.paste(img_rs, (pad_x, pad_y))

    mask_canvas = np.zeros((target, target), dtype=np.uint8)
    mask_canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = mask_rs

    # transform bboxes
    bboxes_lb = []
    for cls, x1, y1, x2, y2 in bboxes:
        x1n = int(round(x1 * scale)) + pad_x
        y1n = int(round(y1 * scale)) + pad_y
        x2n = int(round(x2 * scale)) + pad_x
        y2n = int(round(y2 * scale)) + pad_y

        x1n = max(0, min(target, x1n))
        y1n = max(0, min(target, y1n))
        x2n = max(0, min(target, x2n))
        y2n = max(0, min(target, y2n))

        if x2n > x1n and y2n > y1n:
            bboxes_lb.append((cls, x1n, y1n, x2n, y2n))

    return canvas, mask_canvas, bboxes_lb


# ----------------------------
# Token helpers
# ----------------------------
def get_decoded_tokens(pipe, prompt):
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


# ----------------------------
# Choose a COMMON Q for cross & self (so propagation matches)
# ----------------------------
def pick_common_q_mode(cross_list, self_list):
    cross_q = np.array([a.shape[1] for a in cross_list], dtype=np.int64)  # Q for [BH,Q,K]
    self_q  = np.array([a.shape[1] for a in self_list], dtype=np.int64)   # Q for [BH,Q,Q]

    uq_c, cnt_c = np.unique(cross_q, return_counts=True)
    uq_s, cnt_s = np.unique(self_q, return_counts=True)

    set_c = {int(q): int(c) for q, c in zip(uq_c, cnt_c)}
    set_s = {int(q): int(c) for q, c in zip(uq_s, cnt_s)}

    common = sorted(list(set(set_c.keys()) & set(set_s.keys())))
    if len(common) == 0:
        # fallback: just use cross mode and self mode separately (will skip prop)
        return None

    # choose q maximizing (count_cross + count_self)
    best_q = max(common, key=lambda q: set_c[q] + set_s[q])
    return int(best_q)

def filter_by_q(attn_list, q_mode):
    return [a for a in attn_list if a.shape[1] == q_mode]


# ----------------------------
# Build cross heat (seed) and self matrix
# ----------------------------
def build_cross_seed_and_heat(cross_list_q, token_indices, target=384):
    # cross_list_q: list of [BH,Q,K] all same Q
    maps = []
    for attn in cross_list_q:
        a = attn[:, :, token_indices].mean(dim=2)  # [BH,Q]
        a = a.mean(dim=0)                          # [Q]
        a = a - a.min()
        if a.max() > 1e-8:
            a = a / a.max()
        maps.append(a.numpy())

    a_mean = np.mean(np.stack(maps, axis=0), axis=0)  # [Q]
    side = int(np.sqrt(a_mean.shape[0]))
    seed_lr = a_mean.reshape(side, side)              # low-res seed

    heat = cv2.resize(seed_lr, (target, target), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    return seed_lr, heat

def build_self_matrix(self_list_q):
    mats = []
    for attn in self_list_q:
        m = attn.mean(dim=0).numpy()  # [Q,Q] avg heads
        mats.append(m)
    S = np.mean(np.stack(mats, axis=0), axis=0)       # [Q,Q]
    S = S / (S.sum(axis=1, keepdims=True) + 1e-8)     # row-normalize
    return S

def propagate(seed_lr, S, steps=2):
    side = seed_lr.shape[0]
    v = seed_lr.reshape(-1).astype(np.float32)
    v = v - v.min()
    if v.max() > 1e-8:
        v = v / v.max()
    for _ in range(steps):
        v = S @ v
        v = v - v.min()
        if v.max() > 1e-8:
            v = v / v.max()
    return v.reshape(side, side)


# ----------------------------
# LG-DD: bbox clipping on heatmaps
# ----------------------------
def bbox_union_masks(bboxes, num_classes, target=384):
    # returns dict cls -> binary mask (target,target)
    unions = {c: np.zeros((target, target), dtype=np.uint8) for c in range(1, num_classes+1)}
    for cls, x1, y1, x2, y2 in bboxes:
        if cls in unions:
            unions[cls][y1:y2, x1:x2] = 1
    return unions


# ----------------------------
# Core: image-conditioned attention extraction
# ----------------------------
def _prepare_pipe(model_id="runwayml/stable-diffusion-v1-5"):
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cpu")
    pipe.enable_attention_slicing()
    return pipe


def _extract_attn_from_image(pipe, img_pil_384, prompt, seed=0, t_index=15):
    """
    Run a single UNet forward on a noised latent of the given image.
    Stores cross & self attention via processors.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    cross_store, self_store = [], []
    procs = {name: AttnStoreProcessor(cross_store, self_store) for name in pipe.unet.attn_processors.keys()}
    pipe.unet.set_attn_processor(procs)

    # encode image -> latent
    img = np.array(img_pil_384.convert("RGB")).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
    img = 2.0 * img - 1.0  # [-1,1]

    with torch.no_grad():
        latents = pipe.vae.encode(img).latent_dist.sample()
        latents = latents * pipe.vae.config.scaling_factor  # [1,4,h,w]

        # pick a timestep and add noise
        pipe.scheduler.set_timesteps(50)
        t = pipe.scheduler.timesteps[min(t_index, len(pipe.scheduler.timesteps)-1)]
        noise = torch.randn_like(latents)
        noisy_latents = pipe.scheduler.add_noise(latents, noise, t)

        # text encoder
        text_in = pipe.tokenizer(prompt, return_tensors="pt", padding="max_length",
                                 truncation=True, max_length=pipe.tokenizer.model_max_length)
        text_emb = pipe.text_encoder(text_in.input_ids)[0]

        # UNet forward (this triggers attention processors)
        _ = pipe.unet(noisy_latents, t, encoder_hidden_states=text_emb).sample

    return cross_store, self_store


def predict_dd_mask_from_image(
    img_pil_384,
    prompt,
    class_words,
    pipe=None,
    target=384,
    prop_steps=2,
    uncertain_thr=0.35,
    seed=0
):
    """
    Returns:
      mask (target,target) in {0..K} plus 255 as ignore
      debug dict with heatmaps
    """
    if pipe is None:
        pipe = _prepare_pipe()

    decoded = get_decoded_tokens(pipe, prompt)
    token_map = find_token_indices(decoded, class_words)

    cross_store, self_store = _extract_attn_from_image(pipe, img_pil_384, prompt, seed=seed)

    q_mode = pick_common_q_mode(cross_store, self_store)
    debug = {"q_mode": q_mode, "token_map": token_map, "decoded_tokens": decoded}

    if q_mode is None:
        # fallback: cross-only mode
        # choose cross mode q
        q_sizes = [a.shape[1] for a in cross_store]
        uq, cnt = np.unique(np.array(q_sizes), return_counts=True)
        q_mode_cross = int(uq[np.argmax(cnt)])
        cross_q = filter_by_q(cross_store, q_mode_cross)
        debug["q_mode_cross_only"] = q_mode_cross

        heats = []
        for w in class_words:
            idxs = token_map[w]
            seed_lr, heat = build_cross_seed_and_heat(cross_q, idxs, target=target)
            heats.append(heat)
        stack = np.stack(heats, axis=0)
        pred = np.argmax(stack, axis=0) + 1
        conf = np.max(stack, axis=0)
        mask = pred.astype(np.uint8)
        mask[conf < uncertain_thr] = 255
        return mask, debug

    # common Q
    cross_q = filter_by_q(cross_store, q_mode)
    self_q  = filter_by_q(self_store, q_mode)
    debug["num_cross"] = len(cross_q)
    debug["num_self"] = len(self_q)

    S = build_self_matrix(self_q)

    heats = []
    for w in class_words:
        idxs = token_map[w]
        seed_lr, heat_cross = build_cross_seed_and_heat(cross_q, idxs, target=target)
        seed_prop_lr = propagate(seed_lr, S, steps=prop_steps)
        heat_prop = cv2.resize(seed_prop_lr, (target, target), interpolation=cv2.INTER_CUBIC)
        heat_prop = np.clip(heat_prop, 0, 1)

        # fuse (simple): keep semantic alignment from cross, expand with self
        heat = heat_prop * heat_cross
        heat = heat - heat.min()
        if heat.max() > 1e-8:
            heat = heat / heat.max()

        heats.append(heat)

    stack = np.stack(heats, axis=0)          # [K,H,W]
    pred = np.argmax(stack, axis=0) + 1      # 1..K
    conf = np.max(stack, axis=0)

    mask = pred.astype(np.uint8)
    mask[conf < uncertain_thr] = 255         # ignore
    return mask, debug


def predict_lgdd_mask_from_image(
    img_pil_384,
    prompt,
    class_words,
    bboxes_384,
    pipe=None,
    target=384,
    prop_steps=2,
    uncertain_thr=0.35,
    seed=0
):
    """
    LG-DD = DD + bbox clipping (layout guidance during mask extraction).
    """
    dd_mask, debug = predict_dd_mask_from_image(
        img_pil_384, prompt, class_words, pipe=pipe, target=target,
        prop_steps=prop_steps, uncertain_thr=uncertain_thr, seed=seed
    )

    # We need to clip class heatmaps; simplest CPU approach:
    # reconstruct per-class mask by clipping dd_mask's pixels outside union boxes -> ignore.
    # (更嚴格做法是 clip heatmap 再 argmax，但 CPU 版先做這個可跑版本)

    K = len(class_words)
    unions = bbox_union_masks(bboxes_384, num_classes=K, target=target)

    lg_mask = dd_mask.copy()
    for cls in range(1, K+1):
        outside = (unions[cls] == 0)
        lg_mask[(lg_mask == cls) & outside] = 255  # ignore pixels predicted as cls but outside layout

    return lg_mask, debug