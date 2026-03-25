import numpy as np

def compute_per_class_iou(pred, gt, num_classes, ignore_label=255):
    """
    Only evaluate class c on images where GT actually contains class c.
    Returns:
      iou_dict: {class_id: iou or None (if GT has no pixels of that class)}
    """
    iou_dict = {}
    valid = (gt != ignore_label)

    for c in range(1, num_classes + 1):
        pred_c = (pred == c)
        gt_c = (gt == c)

        gt_area = (gt_c & valid).sum()
        if gt_area == 0:
            iou_dict[c] = None
            continue

        intersection = (pred_c & gt_c) & valid
        union = (pred_c | gt_c) & valid

        iou_dict[c] = float(intersection.sum() / (union.sum() + 1e-8))

    return iou_dict


def compute_miou(pred, gt, num_classes, ignore_label=255):
    """
    mIoU averaged over classes that exist in GT for this image.
    """
    iou_dict = compute_per_class_iou(pred, gt, num_classes, ignore_label=ignore_label)
    ious = [v for v in iou_dict.values() if v is not None]
    return float(np.mean(ious)) if len(ious) > 0 else 0.0