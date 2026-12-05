"""Export a job's intermediate images as they become available."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class StageWriter:
    def __init__(self, directory, on_stage):
        self.directory = Path(directory)
        self.on_stage = on_stage

    def save(self, name, image):
        path = self.directory / f"{name}.png"
        temporary = path.with_suffix(".tmp")
        try:
            image.save(temporary, format="PNG")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        self.on_stage(name, path)

    def people(self, image, people, decision=None):
        colors = {"subject": (35, 195, 105), "bystander": (225, 65, 65), "uncertain": (235, 175, 35)}
        roles = {}
        if decision is not None:
            for key, ids in (("subject", decision.subjects), ("bystander", decision.bystanders),
                             ("uncertain", decision.uncertain)):
                roles.update(dict.fromkeys(ids, key))

        overlay = np.array(image)
        annotations = []
        for person in people:
            role = roles.get(person.id)
            color = colors[role] if role else (50, 160, 245)
            mask = person.mask
            overlay[mask] = 0.7 * overlay[mask] + 0.3 * np.asarray(color)
            annotations.append((person, color))

        canvas = Image.fromarray(overlay)
        draw = ImageDraw.Draw(canvas)
        size = max(16, round(min(image.size) / 35))
        font = ImageFont.load_default(size=size)
        for person, color in annotations:
            x1, y1, x2, y2 = map(float, person.box)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, size // 10))
            label = str(person.id)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            w, h = right - left + 8, bottom - top + 8
            x, y = max(0, min(x1, image.width - w)), max(0, min(y1, image.height - h))
            draw.rectangle((x, y, x+w, y+h), fill=color)
            draw.text((x+4-left, y+4-top), label, font=font, fill="white")
        self.save("segmentation" if decision is None else "roles", canvas)

    def alpha(self, alpha):
        self.save("alpha", Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))

    def foreground(self, foreground, alpha):
        image = Image.fromarray(np.rint(foreground * 255).astype(np.uint8))
        image.putalpha(Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))
        self.save("foreground", image)

    def skip_repair(self):
        for name in ("alpha", "foreground", "background"):
            self.on_stage(name, None)
