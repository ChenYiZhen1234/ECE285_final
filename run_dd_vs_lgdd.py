import os
import numpy as np
from PIL import Image

from coco_utils import COCOLoader
from eval_utils import compute_miou, compute_per_class_iou
from dd_coco_attention import (
    letterbox_image_and_mask,
    _prepare_pipe,
    predict_dd_mask_from_image,
    predict_lgdd_mask_from_image
)


coco_root = r"C:\Users\User\Desktop\碩士要加油\26winter\285\final\coco2017"


class_names = ["cat", "couch"]   
class_words = ["cat", "couch"]   

TARGET = 384
N = 30                
PROP_STEPS = 2
UNCERTAIN_THR = 0.35
SEED = 0

os.makedirs("out_coco_eval", exist_ok=True)

loader = COCOLoader(coco_root)
cat_ids = loader.get_category_ids(class_names)
image_ids = loader.get_image_ids(cat_ids, max_images=N, require_all=True)

pipe = _prepare_pipe() 

dd_scores, lgdd_scores = [], []
num_classes = len(class_words)

# per-class accumulators (skip None)
dd_perclass = {c: [] for c in range(1, num_classes + 1)}
lg_perclass = {c: [] for c in range(1, num_classes + 1)}

for idx, img_id in enumerate(image_ids):
    img_path, gt_mask, bboxes = loader.load_image_and_gt(img_id, cat_ids)

    img_pil = Image.open(img_path).convert("RGB")
    img_lb, gt_lb, bboxes_lb = letterbox_image_and_mask(img_pil, gt_mask, bboxes, target=TARGET)

    print(f"[{idx+1}] img_id={img_id}  GT unique values:", np.unique(gt_lb))

    color_gt = np.zeros((TARGET, TARGET, 3), dtype=np.uint8)
    if num_classes >= 1:
        color_gt[gt_lb == 1] = (255, 0, 0)   # class1 -> red
    if num_classes >= 2:
        color_gt[gt_lb == 2] = (0, 255, 0)   # class2 -> green
    Image.fromarray(color_gt).save(f"out_coco_eval/{idx:03d}_gt_vis.png")

    prompt = "a photo; " + " ".join(class_words)

    dd_mask, _ = predict_dd_mask_from_image(
        img_lb, prompt, class_words,
        pipe=pipe, target=TARGET,
        prop_steps=PROP_STEPS,
        uncertain_thr=UNCERTAIN_THR,
        seed=SEED + idx
    )

    lg_mask, _ = predict_lgdd_mask_from_image(
        img_lb, prompt, class_words,
        bboxes_lb,
        pipe=pipe, target=TARGET,
        prop_steps=PROP_STEPS,
        uncertain_thr=UNCERTAIN_THR,
        seed=SEED + idx
    )

    dd_miou = compute_miou(dd_mask, gt_lb, num_classes=num_classes, ignore_label=255)
    lg_miou = compute_miou(lg_mask, gt_lb, num_classes=num_classes, ignore_label=255)

    dd_scores.append(dd_miou)
    lgdd_scores.append(lg_miou)

    dd_iou = compute_per_class_iou(dd_mask, gt_lb, num_classes=num_classes, ignore_label=255)
    lg_iou = compute_per_class_iou(lg_mask, gt_lb, num_classes=num_classes, ignore_label=255)

    for c in range(1, num_classes + 1):
        if dd_iou[c] is not None:
            dd_perclass[c].append(dd_iou[c])
        if lg_iou[c] is not None:
            lg_perclass[c].append(lg_iou[c])

    # save debug artifacts
    img_lb.save(f"out_coco_eval/{idx:03d}_img.png")
    Image.fromarray(gt_lb).save(f"out_coco_eval/{idx:03d}_gt_raw.png")   # raw (class indexes)
    
    color_dd = np.zeros((TARGET, TARGET, 3), dtype=np.uint8)
    color_dd[dd_mask == 1] = (255, 0, 0)     # cat -> red
    color_dd[dd_mask == 2] = (0, 255, 0)     # couch -> green
    color_dd[dd_mask == 255] = (128, 128, 128)  # ignore -> gray
    Image.fromarray(color_dd).save(f"out_coco_eval/{idx:03d}_dd_vis.png")

    color_lg = np.zeros((TARGET, TARGET, 3), dtype=np.uint8)
    color_lg[lg_mask == 1] = (255, 0, 0)
    color_lg[lg_mask == 2] = (0, 255, 0)
    color_lg[lg_mask == 255] = (128, 128, 128)
    Image.fromarray(color_lg).save(f"out_coco_eval/{idx:03d}_lgdd_vis.png")

    Image.fromarray(dd_mask).save(f"out_coco_eval/{idx:03d}_dd_raw.png")
    Image.fromarray(lg_mask).save(f"out_coco_eval/{idx:03d}_lgdd_raw.png")

    print(f"[{idx+1}/{len(image_ids)}] img_id={img_id} DD mIoU={dd_miou:.4f}  LG-DD mIoU={lg_miou:.4f}")

print("==== Summary ====")
print("DD   mean mIoU:", float(np.mean(dd_scores)))
print("LGDD mean mIoU:", float(np.mean(lgdd_scores)))

print("\nPer-class IoU (mean over valid images):")
for i, name in enumerate(class_words, start=1):
    dd_mean = float(np.mean(dd_perclass[i])) if len(dd_perclass[i]) > 0 else float("nan")
    lg_mean = float(np.mean(lg_perclass[i])) if len(lg_perclass[i]) > 0 else float("nan")
    print(f"  class {i} ({name:5s})  DD IoU={dd_mean:.4f}   LG-DD IoU={lg_mean:.4f}   (n={len(dd_perclass[i])})")