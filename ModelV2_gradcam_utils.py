
import numpy as np, cv2, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    build = models.mobilenet_v3_large if ck["model_name"] == "large" else models.mobilenet_v3_small
    m = build(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(ck["class_names"]))
    m.load_state_dict(ck["model_state"])
    return m.to(device).eval(), ck

def make_transform(img_size, mean, std):
    return transforms.Compose([transforms.Resize((img_size, img_size)),
                               transforms.ToTensor(),
                               transforms.Normalize(mean, std)])

def gradcam(model, x, class_idx=None):
    """Grad-CAM pada keluaran lapisan konvolusi terakhir (model.features), x: (1,3,H,W)."""
    model.eval()
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        feats = model.features(x)                      # (1, 960, 7, 7) untuk Large
        feats.retain_grad()
        logits = model.classifier(torch.flatten(model.avgpool(feats), 1))
        probs = torch.softmax(logits, 1)
        if class_idx is None:
            class_idx = int(probs.argmax(1))
        model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()                # gradien skor kelas thd feature map
    w = feats.grad.mean(dim=(2, 3), keepdim=True)      # bobot per kanal
    cam = torch.relu((w * feats).sum(1)).squeeze(0).detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, class_idx, probs.detach().cpu().numpy()[0]

def overlay(pil_img, cam, alpha=0.4):
    img = np.asarray(pil_img.convert("RGB"))
    H, W = img.shape[:2]
    heat = np.clip(cv2.resize(cam, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1)
    heat_c = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET),
                          cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, heat_c, alpha, 0), heat_c

def predict_with_cam(model, pil_img, tf, class_names, device, class_idx=None):
    img = pil_img.convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    cam, idx, probs = gradcam(model, x, class_idx)
    shown = img.resize((x.shape[-1], x.shape[-2]))
    over, heat = overlay(shown, cam)
    return {"label": class_names[idx], "confidence": float(probs[idx]),
            "probs": probs.tolist(), "overlay": over, "heatmap": heat, "cam": cam}
