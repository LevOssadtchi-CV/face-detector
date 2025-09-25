import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class FacesDataset(Dataset):
    """
    Ожидает структуру:
    faces_dataset/
      images/
        train/
        val/
      labels/
        train/
        val/
    Формат меток YOLO (нормированные): class x_center y_center width height
    Возвращает: (image_tensor, target_tensor) где target_tensor shape = (1, 13, 13)
    Значение в ячейке = доля площади ячейки, покрытой bbox'ом (сумма по всем bbox, затем clamp(0,1))
    """
    def __init__(self, root='faces_dataset', split='train', img_size=416, grid_size=13, transform=None):
        super().__init__()
        self.root = root
        self.split = split
        self.img_dir = os.path.join(root, 'images', split)
        self.lbl_dir = os.path.join(root, 'labels', split)
        self.img_size = img_size
        self.grid_size = grid_size
        self.cell_w = img_size / grid_size
        self.cell_h = img_size / grid_size

        self.images = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        self.transform = transform or T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            # Можно добавить Normalize при желании
        ])

    def __len__(self):
        return len(self.images)

    def _read_yolo_labels(self, txt_path, img_w, img_h):
        """
        Возвращает список bbox в координатах пикселей: (x_min, y_min, x_max, y_max)
        """
        bboxes = []
        if not os.path.exists(txt_path):
            return bboxes
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                # class_id = int(parts[0])  # всегда 0
                xc = float(parts[1]) * img_w
                yc = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                x_min = xc - w / 2.0
                y_min = yc - h / 2.0
                x_max = xc + w / 2.0
                y_max = yc + h / 2.0
                # ensure within image
                x_min = max(0.0, x_min)
                y_min = max(0.0, y_min)
                x_max = min(img_w, x_max)
                y_max = min(img_h, y_max)
                if x_max > x_min and y_max > y_min:
                    bboxes.append((x_min, y_min, x_max, y_max))
        return bboxes

    @staticmethod
    def _rect_intersection_area(a, b):
        # a and b are (x1,y1,x2,y2)
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return (x2 - x1) * (y2 - y1)

    def _bboxes_to_grid(self, bboxes, img_w, img_h):
        """
        Возвращает матрицу (grid_size, grid_size) со значениями площади пересечения / площади ячейки.
        """
        grid = [[0.0 for _ in range(self.grid_size)] for __ in range(self.grid_size)]
        cell_w = img_w / self.grid_size
        cell_h = img_h / self.grid_size
        cell_area = cell_w * cell_h

        for bbox in bboxes:
            for gy in range(self.grid_size):
                for gx in range(self.grid_size):
                    # координаты ячейки в пикселях
                    cx_min = gx * cell_w
                    cy_min = gy * cell_h
                    cx_max = cx_min + cell_w
                    cy_max = cy_min + cell_h
                    cell_rect = (cx_min, cy_min, cx_max, cy_max)
                    inter_area = self._rect_intersection_area(bbox, cell_rect)
                    if inter_area > 0:
                        grid[gy][gx] += inter_area / cell_area

        # clamp to [0,1]
        import math
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                grid[gy][gx] = min(1.0, grid[gy][gx])
        return grid

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.lbl_dir, label_name)

        # открываем оригинал, но преобразим размер в transform (чтобы надо было знать img_w/img_h для bbox пересчёта)
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size

        # читаем bbox'ы (в пикселях оригинала), но нам нужно, чтобы bbox были в координатах TARGET image size (self.img_size)
        bboxes = self._read_yolo_labels(label_path, orig_w, orig_h)

        # resize image with same aspect to target size (we use PIL.Resize which keeps aspect by default when given size tuple)
        img_resized = img.resize((self.img_size, self.img_size))
        # scale bboxes to new size
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h
        bboxes_rescaled = []
        for (x1, y1, x2, y2) in bboxes:
            bboxes_rescaled.append((x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y))

        grid = self._bboxes_to_grid(bboxes_rescaled, self.img_size, self.img_size)
        # to tensor shape (1, grid, grid)
        import torch
        target = torch.tensor(grid, dtype=torch.float32).unsqueeze(0)  # 1 x G x G

        image_tensor = self.transform(img_resized)
        return image_tensor, target

if __name__ == "__main__":
    # quick sanity check
    ds = FacesDataset(root='faces_dataset', split='train')
    print(len(ds))
    x, y = ds[0]
    print(x.shape, y.shape, y.max(), y.min())
