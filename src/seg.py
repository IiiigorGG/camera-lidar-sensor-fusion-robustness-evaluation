import cv2
import numpy as np
import torch
import torch.nn.functional as F

VOC_NAMES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
             "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
             "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

CITYSCAPES_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
                    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
                    "truck", "bus", "train", "motorcycle", "bicycle"]


class VocDeepLab:
    def __init__(self, device):
        from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
        self.device = device
        self.names = VOC_NAMES
        self.weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=self.weights).eval().to(device)

    @torch.no_grad()
    def __call__(self, image_bgr):
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = self.weights.transforms()(torch.from_numpy(rgb).permute(2, 0, 1))
        out = self.model(x.unsqueeze(0).to(self.device))["out"]
        probs = F.interpolate(out.softmax(1), size=(h, w), mode="bilinear", align_corners=False)
        return probs[0].cpu().numpy()


class CityscapesSegformer:
    def __init__(self, device, model_name="nvidia/segformer-b2-finetuned-cityscapes-1024-1024"):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.device = device
        self.names = CITYSCAPES_NAMES
        self.proc = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).eval().to(device)

    @torch.no_grad()
    def __call__(self, image_bgr):
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        logits = self.model(**inp).logits
        probs = F.interpolate(logits.softmax(1), size=(h, w), mode="bilinear", align_corners=False)
        return probs[0].cpu().numpy()


class MaskRCNNCars:
    def __init__(self, device, score_thresh=0.5):
        from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
        self.device = device
        self.names = ["background", "car"]
        self.score_thresh = score_thresh
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        self.car_id = weights.meta["categories"].index("car")
        self.model = maskrcnn_resnet50_fpn(weights=weights).eval().to(device)

    @torch.no_grad()
    def car_map_and_boxes(self, image_bgr):
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([t])[0]
        car_map = torch.zeros((h, w), device=self.device)
        keep = (out["labels"] == self.car_id) & (out["scores"] >= self.score_thresh)
        for m, s in zip(out["masks"][keep], out["scores"][keep]):
            car_map = torch.maximum(car_map, m[0] * s)
        cars = out["labels"] == self.car_id
        boxes = out["boxes"][cars].cpu().numpy().astype(np.float32)
        scores = out["scores"][cars].cpu().numpy().astype(np.float32)
        return car_map.cpu().numpy(), boxes, scores

    def __call__(self, image_bgr):
        car = self.car_map_and_boxes(image_bgr)[0]
        return np.stack([1.0 - car, car]).astype(np.float32)


def make_segmenter(kind, device):
    if kind == "voc":
        return VocDeepLab(device)
    if kind == "cityscapes":
        return CityscapesSegformer(device)
    if kind == "cityscapes_b5":
        return CityscapesSegformer(device, "nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    return MaskRCNNCars(device)
