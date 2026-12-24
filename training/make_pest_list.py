import glob,random,os,collections,numpy as np
# Thêm ảnh mới vào danh sách của mô hình sâu. Ảnh cùng một lần quan sát iNaturalist nằm cùng một split.
random.seed(8); D='/home/user/data2/'; B='/home/user/data/'
G=np.load('/tmp/grp.npy',allow_pickle=True).item()
rows=[l.rstrip('\n').split('\t') for l in open(B+'list.tsv')]
obs={}
for f in('meta.tsv','meta2.tsv','meta3.tsv'):
    for l in open(B+f): p=l.split('\t'); obs[p[0]]=p[1]
ob=lambda p: obs.get(os.path.basename(p)[:-4])
held={ob(p) for p,l,s in rows if s!='train'}-{None}
for c in os.listdir(B+'inat3'):
    fs=[p for p in glob.glob(B+f'inat3/{c}/*') if ob(p) and ob(p) not in held]; print(c,len(fs)); rows+=[(p,c,'train') for p in fs]
def add(g,l,cap,te='test',flt=lambda p:True):
    gr=collections.defaultdict(list)
    for p in sorted(glob.glob(g)):
        if flt(p): gr[G.get(p,p)].append(p)
    ks=sorted(gr); random.shuffle(ks); n=min(cap,sum(map(len,gr.values()))); t=v=tot=0
    for k in sorted(ks,key=lambda k:len(gr[k])>10):
        ps=gr[k][:12]
        if tot>=n: break
        tot+=len(ps)
        if len(ps)<=10 and t<n*.1: s=te; t+=len(ps)
        elif len(ps)<=10 and v<n*.05: s='val'; v+=len(ps)
        else: s='train'
        rows.extend((p,l,s) for p in ps)
sg=lambda p:'sanghiang' in p
add(D+'tom/Onion_caterpillar_p/*','sau_non',700,'anh_moi'); add(D+'tom/Maize_spodoptera_frugiperda_p/*','sau_non',600,'anh_moi')
add(D+'tom/Tomato_helicoverpa_armigera_p/*','sau_xanh_duc_qua',300,'anh_moi'); add(D+'tmfruit/pest_damage/*','sau_xanh_duc_qua',300,'anh_moi',lambda p:not sg(p))
rows+=[(p,'sau_xanh_duc_qua','qua_vung_moi') for p in glob.glob(D+'tmfruit/pest_damage/*') if sg(p)]
add(D+'village/Leaf_Miner/*','doi_duc_la',450,'anh_moi'); add(D+'radish/flea_beetle/*','bo_nhay',300,'anh_moi')
add(D+'kurd/Spider_mite_infestation/*','nhen_do',400,'anh_moi'); add(D+'tom/Tomato_mite_d/*','nhen_do',400,'anh_moi'); add('/home/user/pv/raw/color/Tomato___Spider*/*','nhen_do',250,'anh_moi')
rows+=[(p,'nhen_do','train') for p in glob.glob(D+'tom/Tomato_alternaria_mite_d/*')]+[(p,'rep_muoi','train') for p in glob.glob(D+'tom/Maize_aphids_p/*')]
have={r[0] for r in rows}; by=collections.defaultdict(list)
for l in open(D+'plant.tsv'):
    p,l,s=l.rstrip('\n').split('\t')
    if p in have: continue
    if s=='vung_moi_tay_java': rows.append((p,'khong_co_sau','qua_vung_moi' if 'tmfruit' in p else 'la_vung_moi'))
    elif s=='test': rows.append((p,'khong_co_sau','benh_dinh_duong_test'))
    elif s in('train','val'): by[l,s].append(p)
for (l,s),ps in by.items():
    k=(110 if l.startswith(('thieu','qua','nut','ram')) or 'qua' in l else 85) if s=='train' else 8
    rows+=[(p,'khong_co_sau',s) for p in random.sample(ps,min(k,len(ps)))]
open(D+'pest2.tsv','w').writelines('\t'.join(r)+'\n' for r in rows)
c=collections.Counter((l,s) for _,l,s in rows)
print({l:c[l,'train'] for l in sorted({r[1] for r in rows})}); print(collections.Counter(s for *_,s in rows))
