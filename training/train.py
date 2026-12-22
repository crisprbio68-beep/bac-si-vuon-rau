"""Huấn luyện mô hình nhận diện bệnh cây (MobileNetV3-Large, chạy được trên CPU).
Dữ liệu: thư mục DATA/<nhan>/*.jpg. Xuất: plant_disease.onnx + labels.json + report.json
"""
import os, json, random, time, argparse
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--data', default='/home/user/data/unified')
p.add_argument('--out', default='/home/user/work/model/out')
p.add_argument('--weights', default='/home/user/work/weights/mobilenet_v3_large-5c1a4163.pth')
p.add_argument('--epochs', type=int, default=4)
a = p.parse_args()
torch.set_num_threads(os.cpu_count()); torch.manual_seed(0); os.makedirs(a.out, exist_ok=True)

labels = sorted(os.listdir(a.data))
items = {'train': [], 'val': [], 'test': []}
for i, l in enumerate(labels):
    fs = sorted(os.listdir(os.path.join(a.data, l))); random.Random(i).shuffle(fs)
    n = len(fs); nv = nt = max(1, n // 10)
    for j, f in enumerate(fs):
        s = 'test' if j < nt else 'val' if j < nt + nv else 'train'
        items[s].append((os.path.join(a.data, l, f), i))

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomRotation(20), T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])
class DS(Dataset):
    def __init__(s, it, tf): s.it, s.tf = it, tf
    def __len__(s): return len(s.it)
    def __getitem__(s, k): pth, y = s.it[k]; return s.tf(Image.open(pth).convert('RGB')), y

# cân bằng lớp bằng trọng số loss
counts = torch.bincount(torch.tensor([y for _, y in items['train']]), minlength=len(labels)).float()
wts = (counts.sum() / (len(labels) * counts))

m = models.mobilenet_v3_large(); m.load_state_dict(torch.load(a.weights))
m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(labels))
dl = DataLoader(DS(items['train'], tf_train), batch_size=48, shuffle=True, num_workers=3)
def evaluate(split):
    m.eval(); conf = torch.zeros(len(labels), len(labels), dtype=torch.long)
    with torch.no_grad():
        for x, y in DataLoader(DS(items[split], tf_eval), batch_size=96, num_workers=3):
            pr = m(x).argmax(1)
            for t, q in zip(y, pr): conf[t, q] += 1
    return conf
lossf = nn.CrossEntropyLoss(weight=wts, label_smoothing=0.1)
# giai đoạn 1: chỉ huấn luyện đầu phân loại; giai đoạn 2: tinh chỉnh toàn mạng
for ep in range(a.epochs):
    full = ep > 0
    for n_, prm in m.named_parameters(): prm.requires_grad = full or n_.startswith('classifier')
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-3 if not full else 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]['lr'], total_steps=len(dl))
    m.train(); t0 = time.time(); tot = 0
    for k, (x, y) in enumerate(dl):
        opt.zero_grad(); l = lossf(m(x), y); l.backward(); opt.step(); sched.step(); tot += l.item()
        if k % 50 == 0: print(f'ep{ep} {k}/{len(dl)} loss {l.item():.3f} {time.time()-t0:.0f}s', flush=True)
    c = evaluate('val'); print(f'ep{ep} val acc {c.diag().sum().item()/c.sum().item():.4f}', flush=True)

c = evaluate('test')
rep = {'test_acc': c.diag().sum().item() / c.sum().item(), 'n_train': len(items['train']), 'n_test': len(items['test']),
       'per_class': {labels[i]: {'recall': round(c[i, i].item() / max(1, c[i].sum().item()), 4), 'n': c[i].sum().item()} for i in range(len(labels))},
       'confusion': c.tolist(), 'labels': labels}
print(json.dumps({k: rep[k] for k in ['test_acc', 'per_class']}, ensure_ascii=False, indent=1))
json.dump(rep, open(f'{a.out}/report.json', 'w'), ensure_ascii=False, indent=1)
json.dump(labels, open(f'{a.out}/labels.json', 'w'), ensure_ascii=False)
m.eval(); torch.save(m.state_dict(), f'{a.out}/model.pt')
torch.onnx.export(m, torch.randn(1, 3, 224, 224), f'{a.out}/plant_disease.onnx', input_names=['image'], output_names=['logits'],
                  dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17, dynamo=False)
print('saved')
