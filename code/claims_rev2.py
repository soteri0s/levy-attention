import json, os, numpy as np, glob
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def r2(b): return json.load(open(os.path.join(_REPO, "results", "rev2", f"{b}_rev2.json")))
def card(ds,st,sig,k=None):
    out=[]
    for s in range(5):
        if st.startswith("b_"): R=r2(f"rev1b_{ds}_seed{s}")
        else: R=r2(f"rev1_{ds}_seed{s}")
        out.append(R["scores"][st][sig])
    return out
def W(ds,st,sig,proc="hcp",tag="AB",lv="conf@90",f="median_width"):
    return np.array([c[tag][f"{proc}/{lv}"][f] for c in card(ds,st,sig)])
rows=[("levy",s) for s in ("dt_same","dens_win_neg","U","sigma","trSigmaV","Dg","decomp[Dg,U]","sigma_g","k_draw","ddu","laplace","mc_dropout","posthoc")]+[("softmax","vdisp"),("softmax","sqrtDZ"),("softmax","sqrtDkish"),("b_softmax","Dg"),("b_softmax","sigma_g"),("dotsoftmax","vdisp"),("dotsoftmax","sqrtDZ"),("b_dotsoftmax","Dg"),("ensemble","spread"),("nll","sigma"),("betanll","sigma"),("tnp","sigma")]
for ds in ("physionet","ushcn"):
    print("=====",ds)
    old=[];new=[];covs=[];covr=[]
    for st,sig in rows:
        o=W(ds,st,sig,"pooled").mean(); n=W(ds,st,sig).mean()
        c=W(ds,st,sig,f="coverage"); cr=W(ds,st,sig,f="coverage_record")
        old.append(o); new.append(n); covs+=list(c); covr+=list(cr)
        print(f"{st:13s}{sig:14s} pooled {o:.3f} hcp {n:.3f} ({(n/o-1)*100:+.1f}%) cov {c.mean():.4f} rec {cr.mean():.4f} [{cr.min():.4f},{cr.max():.4f}]")
    oo=np.argsort(old); nn=np.argsort(new)
    print("width order identical:", list(oo)==list(nn))
    print("HCP cov range target", min(covs),max(covs)," record",min(covr),max(covr))
    # claims
    dg=W(ds,"levy","Dg"); sg=W(ds,"levy","sigma"); en=W(ds,"ensemble","spread"); 
    print("Dg vs sigma narrower %", (1-dg.mean()/sg.mean())*100, " vs ensemble", (1-dg.mean()/en.mean())*100, "seeds Dg<ens", (dg<en).sum())
    pfr=W(ds,"levy","sqrt_Dg","hcp_pf"); 
    print("paramfree sqrtDg 90 width", pfr.mean(), " sigma affine", sg.mean(), " affine Dg", dg.mean())
    print("interval score: affine Dg", W(ds,"levy","Dg",f="interval_score").mean(), " paramfree sqrtDg", W(ds,"levy","sqrt_Dg","hcp_pf",f="interval_score").mean(), " pooled were", W(ds,"levy","Dg","pooled",f="interval_score").mean(), W(ds,"levy","sqrt_Dg","pooled_pf",f="interval_score").mean())
    cd=W(ds,"b_softmax","Dg"); print("cosine Dg", cd.mean(), "levy Dg", dg.mean(), "seeds levy narrower", (dg<cd).sum(), " ratio", 1-dg.mean()/cd.mean())
    for name,(st,sig) in {"posthoc":("levy","posthoc"),"mc":("levy","mc_dropout")}.items():
        x=W(ds,st,sig); print(name, x.mean(), "Dg narrower seeds", (dg<x).sum())
    # coverage at all levels for levy sigma/Dg/sqrtDg HCP AB record
    for sig in ("sigma","Dg","sqrt_Dg"):
        for lv in ("conf@80","conf@90","conf@95"):
            for tag in ("AB","BA"):
                cr=W(ds,"levy",sig,tag=tag,lv=lv,f="coverage_record")
                print(f"  {sig} {lv} {tag} rec {cr.mean():.4f} min {cr.min():.4f} max {cr.max():.4f}")
            cr=W(ds,"levy",sig,"hcp_pf",lv=lv,f="coverage_record") if sig!="Dg" else None
            if cr is not None: print(f"  {sig} {lv} PF rec {cr.mean():.4f} min {cr.min():.4f}")
