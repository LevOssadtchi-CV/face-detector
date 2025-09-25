import cv2
import torch
import numpy as np
import argparse

from model import SmallGridNet

def preprocess_frame(frame, img_size=416):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype('float32') / 255.0
    img = np.transpose(img, (2,0,1))
    img = np.expand_dims(img, 0)
    return torch.from_numpy(img)

def draw_grid_overlay_rect(frame, probs, alpha_scale=1.0):
    h, w = frame.shape[:2]
    G = probs.shape[0]
    cell_h = h / G
    cell_w = w / G
    overlay = frame.copy().astype('float32') / 255.0
    for gy in range(G):
        for gx in range(G):
            p = float(probs[gy, gx])
            if p <= 1e-6:
                continue
            x1 = int(gx * cell_w)
            y1 = int(gy * cell_h)
            x2 = int((gx+1) * cell_w)
            y2 = int((gy+1) * cell_h)
            alpha = np.clip(p * alpha_scale, 0.0, 1.0)
            overlay[y1:y2, x1:x2, :] = overlay[y1:y2, x1:x2, :] * (1 - alpha) + alpha * 1.0
    out = (overlay * 255.0).astype('uint8')
    return out

def draw_grid_overlay_circle(frame, probs, radius_scale=30):
    """
    Красные кружочки, радиус пропорционален предсказанию.
    radius_scale — максимальный радиус в пикселях, если prob=1.
    """
    h, w = frame.shape[:2]
    G = probs.shape[0]
    cell_h = h / G
    cell_w = w / G
    out = frame.copy()
    for gy in range(G):
        for gx in range(G):
            p = float(probs[gy, gx])
            if p <= 1e-6:
                continue
            cx = int((gx + 0.5) * cell_w)
            cy = int((gy + 0.5) * cell_h)
            radius = int(p * radius_scale)
            cv2.circle(out, (cx, cy), radius, (0,0,255), thickness=-1)  # BGR red
    return out

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SmallGridNet()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    img_size = args.img_size
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            inp = preprocess_frame(frame, img_size=img_size)
            inp = inp.to(device)
            logits = model(inp)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            if probs.shape != (13,13):
                probs = probs.reshape(13,13)

            if args.vis_type == 'circle':
                out = draw_grid_overlay_circle(frame, probs, radius_scale=args.radius_scale)
            else:
                out = draw_grid_overlay_rect(frame, probs, alpha_scale=args.alpha)

            cv2.imshow('pred', out)
            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--img_size', type=int, default=416)
    parser.add_argument('--alpha', type=float, default=1.0, help='scale factor for rectangle overlay')
    parser.add_argument('--radius_scale', type=float, default=30.0, help='max radius for circle overlay')
    parser.add_argument('--vis_type', type=str, choices=['rect', 'circle'], default='circle', help='type of visualization')
    args = parser.parse_args()
    main(args)
