"""Inclusive xyxy coordinates used by the TWiX association pipeline."""
class Box:
    def __init__(self, coordinates):
        self.coordinates = coordinates
        self.xmin, self.ymin, self.xmax, self.ymax = coordinates
        self.width = self.xmax - self.xmin + 1
        self.height = self.ymax - self.ymin + 1
        if self.width < 1 or self.height < 1:
            raise ValueError("Invalid box")
