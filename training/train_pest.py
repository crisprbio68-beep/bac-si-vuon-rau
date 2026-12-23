"""Huấn luyện mô hình nhận diện sâu, côn trùng (MobileNetV3-Large, chạy được trên CPU).
Vào: list.tsv gồm <đường dẫn>\t<nhãn>\t<split>, split = train|val|test|<tên bộ kiểm tra ngoài>.
Các ảnh của cùng một lần quan sát iNaturalist luôn nằm trong cùng một split.
Mô hình đang dùng: 7 vòng, rồi thêm ảnh lá đậu, dưa chuột, họ cải không có sâu và chạy tiếp --init pest.pt --epochs 2 --lr 2e-4.
Xuất: pest.onnx (trọng số float16, tự đổi về float32 khi chạy), pest_labels.json, report_pest.json
"""
import os, json, time, argparse, collections
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--list', required=True); p.add_argument('--out', required=True); p.add_argument('--weights', required=True)
p.add_argument('--epochs', type=int, default=7); p.add_argument('--init', help='pest.pt để tinh chỉnh tiếp'); p.add_argument('--lr', type=float, default=5e-4)
a = p.parse_args()
torch.set_num_threads(4); torch.manual_seed(0); os.makedirs(a.out, exist_ok=True)
items = collections.defaultdict(list)
rows = [l.rstrip('\n').split('\t') for l in open(a.list)]
labels = sorted({r[1] for r in rows if r[2] == 'train'}); L = {l: i for i, l in enumerate(labels)}
for f, l, s in rows: items[s].append((f, L[l]))
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(0.3),
                      T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])  # giống hệt cách ứng dụng cắt ảnh
class DS(Dataset):
    def __init__(s, it, tf): s.it, s.tf = it, tf
    def __len__(s): return len(s.it)
    def __getitem__(s, k): f, y = s.it[k]; return s.tf(Image.open(f).convert('RGB')), y
m = models.mobilenet_v3_large(); m.load_state_dict(torch.load(a.weights))
m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(labels))
if a.init: m.load_state_dict(torch.load(a.init))
m = m.to(memory_format=torch.channels_last)
def predict(split):
    m.eval(); P, Y = [], []
    with torch.inference_mode():
        for x, y in DataLoader(DS(items[split], tf_eval), batch_size=128, num_workers=3):
            P.append(m(x.to(memory_format=torch.channels_last)).softmax(1)); Y.append(y)
    return torch.cat(P), torch.cat(Y)
n = torch.bincount(torch.tensor([y for _, y in items['train']]), minlength=len(labels)).float()
lossf = nn.CrossEntropyLoss(weight=(n.mean() / n).clamp(max=3).sqrt(), label_smoothing=0.05)
dl = DataLoader(DS(items['train'], tf_train), batch_size=64, shuffle=True, num_workers=4, drop_last=True)
head = [q for k, q in m.named_parameters() if k.startswith('classifier')]; body = [q for k, q in m.named_parameters() if not k.startswith('classifier')]
opt = torch.optim.AdamW([{'params': body, 'lr': a.lr}, {'params': head, 'lr': a.lr * 4}], weight_decay=2e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 4], total_steps=a.epochs * len(dl), pct_start=0.15)
for ep in range(a.epochs):
    m.train(); t0 = time.time()
    for k, (x, y) in enumerate(dl):
        opt.zero_grad(); l = lossf(m(x.to(memory_format=torch.channels_last)), y); l.backward(); opt.step(); sched.step()
        if k % 50 == 0: print(f'ep{ep} {k}/{len(dl)} loss {l.item():.3f} {time.time()-t0:.0f}s', flush=True)
    P, Y = predict('val'); print(f'ep{ep} val acc {(P.argmax(1)==Y).float().mean():.4f}', flush=True)
    torch.save(m.state_dict(), f'{a.out}/pest.pt')
rep = {'labels': labels, 'n_train': len(items['train'])}
for s in items:
    if s in ('train', 'val'): continue
    P, Y = predict(s); top = P.topk(3, 1).indices; pr = top[:, 0]
    r = rep[s] = {'n': len(Y), 'top1': round((pr == Y).float().mean().item(), 4), 'top3': round((top == Y[:, None]).any(1).float().mean().item(), 4), 'per_class': {}}
    for i in Y.unique().tolist():
        q = Y == i; mist = collections.Counter(labels[j] for j in pr[q].tolist() if j != i).most_common(2)
        r['per_class'][labels[i]] = {'n': int(q.sum()), 'recall': round((pr[q] == i).float().mean().item(), 3), 'top3': round((top[q] == i).any(1).float().mean().item(), 3), 'nham': mist}
    if 'khong_co_sau' in L: r['co_sau_theo_mo_hinh'] = round((P[:, L['khong_co_sau']] < .5).float().mean().item(), 4)
    sure = P.max(1).values >= .6; r['ti_le_chac_chan'] = round(sure.float().mean().item(), 3); r['dung_khi_chac_chan'] = round((pr[sure] == Y[sure]).float().mean().item(), 4)
    print(s, json.dumps(r, ensure_ascii=False, indent=0), flush=True)
json.dump(rep, open(f'{a.out}/report_pest.json', 'w'), ensure_ascii=False, indent=1)
json.dump(labels, open(f'{a.out}/pest_labels.json', 'w'))
m = m.to(memory_format=torch.contiguous_format).eval()
torch.onnx.export(m, torch.randn(1, 3, 224, 224), f'{a.out}/pest32.onnx', input_names=['image'], output_names=['logits'], opset_version=17, dynamo=False)
# giảm một nửa dung lượng tải: lưu trọng số float16, thêm phép Cast về float32
import onnx, numpy as np
from onnx import numpy_helper, helper, TensorProto
g = onnx.load(f'{a.out}/pest32.onnx'); casts = []
for t in g.graph.initializer:
    if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 256:
        nm = t.name; t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), nm + '_f16'))
        casts.append(helper.make_node('Cast', [nm + '_f16'], [nm], to=TensorProto.FLOAT))
for c in reversed(casts): g.graph.node.insert(0, c)
onnx.checker.check_model(g); onnx.save(g, f'{a.out}/pest.onnx'); print('saved', os.path.getsize(f'{a.out}/pest.onnx'))
