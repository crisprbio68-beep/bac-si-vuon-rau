import onnxruntime as ort, numpy as np, json, os, sys
from PIL import Image
mdir=sys.argv[1]; splits=sys.argv[2].split(',')
labels=json.load(open(f'{mdir}/labels.json')); s=ort.InferenceSession(f'{mdir}/plant_disease.onnx')
pm={'Squash Powdery mildew leaf':'bau_bi__phan_trang','Tomato Early blight leaf':'ca_chua__dom_vong','Tomato Septoria leaf spot':'ca_chua__dom_la_septoria','Tomato leaf':'ca_chua__khoe','Tomato leaf bacterial spot':'ca_chua__dom_vi_khuan','Tomato leaf late blight':'ca_chua__suong_mai','Tomato leaf yellow virus':'ca_chua__xoan_vang_la','Tomato mold leaf':'ca_chua__moc_la'}
def prep(p):
    im=Image.open(p).convert('RGB'); w,h=im.size; r=224/min(w,h); im=im.resize((max(224,round(w*r)),max(224,round(h*r))),Image.BILINEAR)
    w,h=im.size; l,t=(w-224)//2,(h-224)//2; im=im.crop((l,t,l+224,t+224))
    a=(np.asarray(im,np.float32)/255-[0.485,0.456,0.406])/[0.229,0.224,0.225]; return a.transpose(2,0,1)[None].astype(np.float32)
tot=ok=0
for sp in splits:
  for d,lab in pm.items():
    c=n=0
    for f in os.listdir(f'/home/user/data/plantdoc/{sp}/{d}'):
        try: o=s.run(None,{'image':prep(f'/home/user/data/plantdoc/{sp}/{d}/{f}')})[0][0]
        except Exception: continue
        n+=1; c+= labels[o.argmax()]==lab
    print(sp,lab,f'{c}/{n}'); tot+=n; ok+=c
print('field acc',ok/tot,tot)
