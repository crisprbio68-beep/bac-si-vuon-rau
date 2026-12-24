import glob,random,os,numpy as np,collections
# Xếp ảnh vào nhãn cho mô hình bệnh, dinh dưỡng, quả. Ảnh gần giống nhau (feat.py + nhóm > 0,9) nằm cùng một split; một vùng của Tomatica và bộ súp lơ được giữ riêng để kiểm tra.
random.seed(5); D='/home/user/data2/'; PV='/home/user/pv/raw/color/'; PD='/home/user/hf/plantdoc/'
G=np.load('/tmp/grp.npy',allow_pickle=True).item()
M={}  # label -> [(glob, cap)]
def a(l,*s): M.setdefault(l,[]).extend(x if isinstance(x,tuple) else (x,400) for x in s)
C='ca_chua__'
a(C+'dom_vi_khuan',(PV+'Tomato___Bacterial_spot/*',400),D+'tmleaf/bacterial_spot/*',D+'tmfruit/bacterial_spot/*',D+'adgh/Bacterial_Spot/*',D+'pld/Tomato_Bacterial_spot/*')
a(C+'dom_vong',(PV+'Tomato___Early_blight/*',400),D+'tmleaf/early_blight/*',D+'village/Early_blight/*',D+'tom/Tomato_alternaria_d/*',D+'adgh/Early_Blight/*')
a(C+'suong_mai',(PV+'Tomato___Late_blight/*',400),D+'tmleaf/late_blight/*',D+'village/Late_blight/*',D+'tom/Tomato_tomato_late_blight_d/*')
a(C+'moc_la',(PV+'Tomato___Leaf_Mold/*',600))
a(C+'dom_la_septoria',(PV+'Tomato___Septoria_leaf_spot/*',400),D+'tmleaf/septoria_leaf_spot/*')
a(C+'xoan_vang_la',(PV+'Tomato___Tomato_Yellow_Leaf_Curl_Virus/*',400),D+'pld/Tomato_leaf_curl_virus/*',D+'tom/Tomato_virosis_d/*')
a(C+'kham',(PV+'Tomato___Tomato_mosaic_virus/*',373),D+'tmleaf/mosaic_virus/*',D+'adgh/Mosaic_Virus/*')
a(C+'heo_dom',D+'village/Spotted_Wilt_Virus/*',D+'pld/Tomato_spotted_wilt/*')
a(C+'heo_xanh',D+'tom/Tomato_bacterial_floundering_d/*')
a(C+'khoe',(PV+'Tomato___healthy/*',400),D+'tmleaf/healthy/*',D+'village/Healthy/*',D+'tom/Tomato_healthy_leaf/*',D+'pld/Tomato_Fresh_leaf/*',D+'adgh/Healthy/*',D+'mite/healthy/*')
a(C+'qua_khoe',D+'tmfruit/healthy/*',D+'tom/Tomato_healthy_fruit/*')
a(C+'thoi_dit_qua',D+'tmfruit/blossom_end_rot/*',D+'tom/Tomato_blossom_end_rot_d/*')
a('qua_meo',D+'tmfruit/catface/*'); a('nut_qua',D+'tom/Tomato_excess_nitrogen_d/*'); a('ram_nang',D+'tom/Tomato_sunburn_d/*')
a('thieu_dam',D+'village/Nitrogen_Deficiency/*',D+'cair/Nutrition_Deficiency/*')
a('thieu_kali',D+'village/Pottassium_Deficiency/*'); a('thieu_magie',(D+'village/Magnesium_Deficiency/*',600)); a('thieu_sat',(D+'kurd/Iron_Deficiency_Chlorosis/*',450))
a('bau_bi__phan_trang',(PV+'Squash___Powdery_mildew/*',500)); a('bau_bi__kham',D+'luffa/Mosaic_Virus/*',D+'pump/*Mosaic*/*',(D+'pld/Mosaic_virus/*',200))
Q='dua_chuot__'
a(Q+'than_thu',D+'cuke/0/*',D+'cair/Anthracnose/*',(D+'pld/Anthracnose/*',200)); a(Q+'heo_vi_khuan',D+'cuke/1/*'); a(Q+'thoi_bung_qua',D+'cuke/2/*')
a(Q+'suong_mai',D+'cuke/3/*',D+'pump/*Downy*/*',D+'cair/Downy_Mildew/*',(D+'ash/Downy_mildew/*',200),(D+'pld/Downey_mildew/*',200)); a(Q+'qua_khoe',D+'cuke/4/*'); a(Q+'la_khoe',D+'cuke/5/*',D+'pump/*Healthy*/*',D+'luffa/Fresh/*',D+'cair/Healthy_Leaf/*',D+'ash/Healthy/*')
a(Q+'nut_than_chay_nhua',D+'cuke/6/*'); a(Q+'thoi_qua_pythium',D+'cuke/7/*')
W='dua_hau__'
a(W+'than_thu',D+'wmel/Anthracnose/*',D+'kurd/Anthracnose/*'); a(W+'suong_mai',D+'wmel/Downy_Mildew/*',D+'kurd/Down_Mildew/*'); a(W+'khoe',D+'wmel/Healthy/*',D+'kurd/Healthy/*'); a(W+'kham_virus',(D+'wmel/Mosaic_Virus/*',500))
a('dau__dom_la_goc',D+'bean_tr/0/*'); a('dau__gi_sat',D+'bean_tr/1/*',D+'cowpea/bean_Rust/*',D+'tz2/rust/*'); a('dau__khoe',D+'bean_tr/2/*',D+'cowpea/bean_Fresh_Leaf/*',D+'cowpea/cowpea_Fresh_Leaf/*')
a('dau__than_thu',D+'tz/anthracnose/*'); a('dau__kham',D+'cowpea/bean_Mosaic_Virus/*',D+'cowpea/cowpea_Mosaic_Virus/*')
a('cai__thoi_den',D+'pld/Black_Rot/*',D+'vegnet/Black_Rot/*',D+'cab/1/*',D+'cab/14/*'); a('cai__dom_den',D+'radish/Black_leaf_spot/*',D+'cab/0/*',D+'cab/3/*',D+'cab/9/*',D+'cab/13/*')
a('cai__suong_mai',D+'radish/Downey_mildew/*',D+'vegnet/Downy_Mildew/*'); a('cai__thoi_nhun',D+'vegnet/Bacterial_spot_rot/*',D+'cab/10/*'); a('cai__kham',D+'radish/Mosaic_virus/*')
a('cai__khoe',D+'radish/Fresh_leaf/*',D+'vegnet/No_disease/*',*[D+f'cab/{i}/*' for i in(2,6,11,15)],D+'cab/8/*')
M['cai__khoe']=[x for x in M['cai__khoe'] if '/cab/8/' not in x[0]]
rows=[]
def region(p): return os.path.basename(p).startswith('sanghiang')
for l,src in M.items():
    for g,cap in src:
        fs=sorted(glob.glob(g))
        if not fs: print('TRONG',l,g); continue
        ext='/tmleaf/' in g or '/tmfruit/' in g
        if ext:
            rows+=[(p,l,'vung_moi_tay_java') for p in fs if region(p)] if '/catface/' not in g else []
            fs=[p for p in fs if not region(p) or '/catface/' in g]
        gr=collections.defaultdict(list)
        for p in fs: gr[G.get(p,p)].append(p)
        ks=sorted(gr); random.shuffle(ks); 
        for k in ks: random.shuffle(gr[k]); gr[k]=gr[k][:12]
        n=sum(map(len,gr.values())); lim=min(n,cap); te=va=tot=0
        for k in sorted(ks,key=lambda k:len(gr[k])>10):   # nhóm lớn chỉ dùng để học
            ps=gr[k]
            if tot>=lim: break
            tot+=len(ps)
            if te<lim*.1 and len(ps)<=10: s='test'; te+=len(ps)
            elif va<lim*.08 and len(ps)<=10: s='val'; va+=len(ps)
            else: s='train'
            rows+=[(p,l,s) for p in ps]
P={'Tomato Early blight leaf':C+'dom_vong','Tomato Septoria leaf spot':C+'dom_la_septoria','Tomato leaf':C+'khoe','Tomato leaf bacterial spot':C+'dom_vi_khuan','Tomato leaf late blight':C+'suong_mai','Tomato leaf mosaic virus':C+'kham','Tomato leaf yellow virus':C+'xoan_vang_la','Tomato mold leaf':C+'moc_la','Squash Powdery mildew leaf':'bau_bi__phan_trang'}
for d,l in P.items():
    rows+=[(p,l,'train') for p in glob.glob(PD+f'train/{d}/*')]+[(p,l,'plantdoc_test') for p in glob.glob(PD+f'test/{d}/*')]
rows+=[(p,'dau__'+('dom_la_goc','gi_sat','khoe')[int(p.split('/')[-2])],'ibean_test') for p in glob.glob(D+'bean_t/*/*')]
for c,l in(('Black_Rot','cai__thoi_den'),('Healthy','cai__khoe')):
    fs=sorted(glob.glob(D+f'cauli/{c}/*')); random.shuffle(fs); rows+=[(p,l,'sup_lo_nguon_moi') for p in fs[:200]]+[(p,l,'cauli_du') for p in fs[200:]]
open('/home/user/data2/plant.tsv','w').writelines('\t'.join(r)+'\n' for r in rows)
c=collections.Counter((l,s) for _,l,s in rows)
for l in sorted(M): print(l,*[c[l,s] for s in('train','val','test')])
print(collections.Counter(s for *_,s in rows))
