import os
import numpy as np
from pycocotools.coco import COCO


class COCOLoader:
    def __init__(self, coco_root):
        ann_file = os.path.join(coco_root, "annotations", "instances_val2017.json")
        self.coco = COCO(ann_file)
        self.img_dir = os.path.join(coco_root, "val2017")

    def get_category_ids(self, class_names):
        return self.coco.getCatIds(catNms=class_names)

    def get_image_ids(self, cat_ids, max_images=10, require_all=True):
        """
        require_all=True  -> image must contain ALL categories in cat_ids (intersection)
        require_all=False -> image contains ANY category in cat_ids (union)
        """
        if len(cat_ids) == 0:
            return []

        if not require_all:
            img_ids = set()
            for cid in cat_ids:
                img_ids.update(self.coco.getImgIds(catIds=[cid]))
            img_ids = list(img_ids)
            return img_ids[:max_images]

        # intersection
        sets = []
        for cid in cat_ids:
            sets.append(set(self.coco.getImgIds(catIds=[cid])))

        inter = set.intersection(*sets) if len(sets) > 0 else set()
        inter = list(inter)
        return inter[:max_images]

    def load_image_and_gt(self, img_id, cat_ids):
        """
        Returns:
          img_path: path to COCO val image
          gt_mask: HxW uint8 semantic mask (0=bg, 1..K classes in the order of cat_ids)
          bboxes: list of (class_index, x1,y1,x2,y2) in original image coordinates
        """
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.img_dir, img_info["file_name"])
        H, W = img_info["height"], img_info["width"]

        gt_mask = np.zeros((H, W), dtype=np.uint8)

        ann_ids = self.coco.getAnnIds(imgIds=[img_id], catIds=cat_ids)
        anns = self.coco.loadAnns(ann_ids)

        # semantic GT
        for ann in anns:
            cid = ann["category_id"]
            class_index = cat_ids.index(cid) + 1  # 1..K
            m = self.coco.annToMask(ann)
            gt_mask[m == 1] = class_index

        # bboxes
        bboxes = []
        for ann in anns:
            x, y, w, h = ann["bbox"]  # COCO: [x,y,w,h]
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            cid = ann["category_id"]
            class_index = cat_ids.index(cid) + 1
            bboxes.append((class_index, x1, y1, x2, y2))

        return img_path, gt_mask, bboxes