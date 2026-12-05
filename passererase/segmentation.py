"""LoopSeg-L person instances in original image coordinates."""
import sys

from .types import Person


class Segmenter:
    def __init__(self, source, weights, device):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from loopdvr.build import build_model, load_config
        from loopdvr.inference import predict_image

        self.predict_image = predict_image
        self.config = load_config(source / "configs/loopseg/loopseg-l.yaml")
        self.model = build_model(self.config, weights, device)

    def predict(self, image):
        prediction = self.predict_image(self.model, self.config, image, threshold=0.25)
        keep = prediction["labels"] == 0
        masks = prediction["masks"][keep, 0].cpu().numpy()
        boxes = prediction["boxes"][keep].cpu().numpy()
        scores = prediction["scores"][keep].cpu().numpy()
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, image.width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, image.height)
        indices = sorted((i for i, mask in enumerate(masks) if mask.any()), key=lambda i: tuple(boxes[i, :2]))
        return [Person(j, boxes[i], masks[i], float(scores[i])) for j, i in enumerate(indices, 1)]

    def close(self):
        self.model = None
