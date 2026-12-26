import json, os, numpy as np
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R={ds:[json.load(open(os.path.join(_REPO, 'results', 'rev1', f'rev1_{ds}_seed{s}.json'))) for s in range(5)] for ds in ['physionet','ushcn']}
B={ds:[json.load(open(os.path.join(_REPO, 'results', 'rev1b', f'rev1b_{ds}_seed{s}.json'))) for s in range(5)] for ds in ['physionet','ushcn']}
for ds in R:
    assert [r['seed'] for r in R[ds]]==list(range(5)), [r['seed'] for r in R[ds]]
    assert [b['seed'] for b in B[ds]]==list(range(5)), [b['seed'] for b in B[ds]]

def ms(x):
    x=np.array(x,float); return x.mean(), x.std(ddof=1)
def fmt(x,nd=3): m,s=ms(x); return f"{m:.{nd}f}±{s:.{nd}f}"
def lv(ds,sig,*keys):
    out=[]
    for r in R[ds]:
        v=r['scores']['levy'][sig]
        for k in keys: v=v[k]
        out.append(v)
    return np.array(out)
def st(ds,stream,sig,*keys):
    out=[]
    for r in R[ds]:
        v=r['scores'][stream][sig]
        for k in keys: v=v[k]
        out.append(v)
    return np.array(out)
def bs(ds,kind,sig,*keys):
    out=[]
    for b in B[ds]:
        v=b['results'][kind]['scores'][sig]
        for k in keys: v=v[k]
        out.append(v)
    return np.array(out)
def cnt(a,b,op):
    a=np.array(a);b=np.array(b)
    return int(np.sum(a<b)) if op=='<' else int(np.sum(a>b))

W=('conformal_AB','conf@90','median_width')
IS=('conformal_AB','conf@90','interval_score')
WPF=('conformal_AB','conf@90_paramfree','median_width')

print("="*70); print("ABSTRACT")
for ds in ['physionet','ushcn']:
    print(ds,'levy Dg AUSE',fmt(lv(ds,'Dg','ause')),' MC dropout',fmt(lv(ds,'mc_dropout','ause')),' ensemble',fmt(st(ds,'ensemble','spread','ause')))
    wdg=lv(ds,'Dg',*W); wsig=lv(ds,'sigma',*W); wens=st(ds,'ensemble','spread',*W)
    print(ds,'width Dg',fmt(wdg,2),'sigma',fmt(wsig,2),'ens',fmt(wens,2),
          'narrower than sigma %.1f%%'%(100*(1-wdg.mean()/wsig.mean())),
          'narrower than ens %.1f%%'%(100*(1-wdg.mean()/wens.mean())))

print("="*70); print("§5 Reading a frozen model")
for ds in ['physionet','ushcn']:
    dg=lv(ds,'Dg','ause'); dgS=lv(ds,'Dg','spearman')
    rows={'trSigmaV':lv(ds,'trSigmaV','ause'),'mc_dropout':lv(ds,'mc_dropout','ause'),'ddu':lv(ds,'ddu','ause'),
          'laplace':lv(ds,'laplace','ause'),'ensemble':st(ds,'ensemble','spread','ause'),'posthoc':lv(ds,'posthoc','ause'),
          'sigma_g':lv(ds,'sigma_g','ause'),'sigma':lv(ds,'sigma','ause')}
    print(ds,'Dg AUSE',fmt(dg),'Spearman',fmt(dgS))
    for k,v in rows.items():
        print(f"  {k:10s} AUSE {fmt(v)}  Dg ahead(AUSE<) in {cnt(dg,v,'<')}/5 seeds; per-seed Dg-row: {np.round(dg-v,3)}")
    rowsS={'trSigmaV':lv(ds,'trSigmaV','spearman'),'mc_dropout':lv(ds,'mc_dropout','spearman'),'ddu':lv(ds,'ddu','spearman'),
          'laplace':lv(ds,'laplace','spearman'),'ensemble':st(ds,'ensemble','spread','spearman'),'posthoc':lv(ds,'posthoc','spearman')}
    for k,v in rowsS.items():
        print(f"  {k:10s} Spearman {fmt(v)}  Dg ahead(rho>) in {cnt(dgS,v,'>')}/5 seeds")
    print('  trSigmaV spearman std',fmt(lv(ds,'trSigmaV','spearman')),' Dg spearman std',fmt(dgS))
    print('  U (1/Lambda) spearman',fmt(lv(ds,'U','spearman')),'ause',fmt(lv(ds,'U','ause')), 'per-seed',np.round(lv(ds,'U','spearman'),3))
    print('  nll ause',fmt(st(ds,'nll','sigma','ause')),'betanll',fmt(st(ds,'betanll','sigma','ause')),'tnp',fmt(st(ds,'tnp','sigma','ause')))
    # sigma_g vs Dg
    sg=lv(ds,'sigma_g','ause'); print('  sigma_g AUSE',fmt(sg),'Dg',fmt(dg),'sigma_g better in',cnt(sg,dg,'<'),'/5')
    # sigma worse ranker than Dg / trSigmaV in every seed
    print('  sigma AUSE worse than Dg in',cnt(lv(ds,'sigma','ause'),dg,'>'),'/5; worse than trSigmaV in',cnt(lv(ds,'sigma','ause'),lv(ds,'trSigmaV','ause'),'>'),'/5')
    print('  sigma rho worse than Dg in',cnt(lv(ds,'sigma','spearman'),dgS,'<'),'/5; worse than trSigmaV in',cnt(lv(ds,'sigma','spearman'),lv(ds,'trSigmaV','spearman'),'<'),'/5')
    # dMAE
    lm=np.array([r['stream_mae']['levy'] for r in R[ds]])
    for s_ in ['nll','betanll','tnp','ensemble']:
        m=np.array([r['stream_mae'][s_] for r in R[ds]]); d=100*(m-lm)/lm
        print(f'  dMAE {s_}: {fmt(d,1)}%')
    for k in ['softmax','dotsoftmax']:
        m=np.array([b[f'{k}_test_mae'] for b in B[ds]]); d=100*(m-lm)/lm
        print(f'  dMAE projected {k} (rev1b): {fmt(d,1)}%')
        m=np.array([r['stream_mae'][k] for r in R[ds]]); d=100*(m-lm)/lm
        print(f'  dMAE {k} (rev1): {fmt(d,1)}%')
    print('  levy MAE',fmt(lm,4), 'levy_test_mae', fmt([r['levy_test_mae'] for r in R[ds]],4))

print("="*70); print("§5 Best free scale")
for ds in ['physionet','ushcn']:
    crps_dec=lv(ds,'decomp[Dg,U]','crps'); print(ds,'decomp CRPS',fmt(crps_dec))
    allrows={}
    for sig in ['sigma','trSigmaV','sqrt_trSigmaV','U','sqrt_U','Dg','sqrt_Dg','sigma_g','k_draw','mc_dropout','ddu','posthoc','laplace','dt_same','dt_any','cnt_same_neg','dens_win_neg','decomp[trSigmaV,U]']:
        allrows['levy/'+sig]=lv(ds,sig,'crps')
    for k in ['softmax','dotsoftmax']:
        for sig in ['partition','entropy','vdisp','sqrt_vdisp','kish','sqrtDZ','sqrtDkish']:
            allrows[k+'/'+sig]=st(ds,k,sig,'crps')
        for sig in ['Dg','sigma_g','sigma_g_kish','vdisp','sqrtDZ']:
            allrows[k+'B/'+sig]=bs(ds,k,sig,'crps')
    for k in ['nll','betanll','tnp']: allrows[k]=st(ds,k,'sigma','crps')
    allrows['ensemble']=st(ds,'ensemble','spread','crps')
    for k,v in allrows.items():
        flag='' if v.mean()>=crps_dec.mean()-5e-4 else '  <-- BETTER than decomp'
        print(f"  CRPS {k:22s} {fmt(v)}  decomp ahead in {cnt(crps_dec,v,'<')}/5{flag}")
    wdg=lv(ds,'Dg',*W); wsig=lv(ds,'sigma',*W); wens=st(ds,'ensemble','spread',*W); wph=lv(ds,'posthoc',*W); wb=st(ds,'betanll','sigma',*W)
    print('  width Dg',fmt(wdg,2),'sigma',fmt(wsig,2),'Dg narrower in',cnt(wdg,wsig,'<'),'/5')
    print('  width ens',fmt(wens,2),'Dg narrower in',cnt(wdg,wens,'<'),'/5;  posthoc',fmt(wph,2),'Dg narrower in',cnt(wdg,wph,'<'),'/5; betanll',fmt(wb,2),'Dg narrower in',cnt(wdg,wb,'<'),'/5')
    print('  per-seed Dg widths',np.round(wdg,3),'ens',np.round(wens,3),'posthoc',np.round(wph,3),'betanll',np.round(wb,3))
    # all rows widths to check narrowest valid
    allw={}
    for sig in ['sigma','trSigmaV','U','Dg','sqrt_Dg','sigma_g','k_draw','mc_dropout','ddu','posthoc','laplace','dt_same','dens_win_neg','decomp[Dg,U]']:
        allw['levy/'+sig]=lv(ds,sig,*W)
    for k in ['softmax','dotsoftmax']:
        for sig in ['vdisp','sqrtDZ','sqrtDkish']:
            allw[k+'/'+sig]=st(ds,k,sig,*W)
        for sig in ['Dg','sigma_g']:
            allw[k+'B/'+sig]=bs(ds,k,sig,*W)
    for k in ['nll','betanll','tnp']: allw[k]=st(ds,k,'sigma',*W)
    allw['ensemble']=st(ds,'ensemble','spread',*W)
    for k,v in allw.items():
        flag='' if v.mean()>=wdg.mean()-5e-3 else '  <-- NARROWER than Dg'
        print(f"  width {k:22s} {fmt(v,3)}{flag}")
    # gauss@90 coverage for free rows
    for sig in ['sigma','trSigmaV','U','Dg','sqrt_Dg','sigma_g','k_draw','decomp[Dg,U]']:
        print(f"  gauss@90 cov {sig:14s} {fmt(lv(ds,sig,'gauss@90','coverage'))}  min {lv(ds,sig,'gauss@90','coverage').min():.3f} max {lv(ds,sig,'gauss@90','coverage').max():.3f}")

print("="*70); print("§5 Regime split")
for ds in ['physionet','ushcn']:
    print(ds,'U rho',fmt(lv(ds,'U','spearman')),'per-seed',np.round(lv(ds,'U','spearman'),3))
    print('  sigma vs trSigmaV/Dg per seed AUSE: sigma',np.round(lv(ds,'sigma','ause'),3),'trS',np.round(lv(ds,'trSigmaV','ause'),3),'Dg',np.round(lv(ds,'Dg','ause'),3))
    for k in ['dt_same','dt_any','cnt_same_neg','dens_win_neg']:
        print(f"  heuristic {k:13s} rho {fmt(lv(ds,k,'spearman'))} max|rho| {np.abs(lv(ds,k,'spearman')).max():.3f}")
    # k_draw agrees with closed form: compare k_draw vs sigma spearman/crps
    print('  k_draw rho',fmt(lv(ds,'k_draw','spearman')),'sigma rho',fmt(lv(ds,'sigma','spearman')),'k_draw crps',fmt(lv(ds,'k_draw','crps')),'sigma crps',fmt(lv(ds,'sigma','crps')))
# dilution cells
tot=0;agree=0;printed=0;pagree=0;dot=0;dagree=0
for ds in ['physionet','ushcn']:
    for r in R[ds]:
        for pair,v in r['dilution'].items():
            ok = (v['lemma_predicts_dilution']==v['observed_dilution'])
            tot+=1; agree+=ok
            if pair.startswith('dot'): dot+=1; dagree+=ok
            else: printed+=1; pagree+=ok
    # also rev1b dilution?
print(f'dilution cells: total {tot} agree {agree}; printed(non-dot) {printed} agree {pagree}; dot {dot} agree {dagree}')
print('rev1b dilution keys:', list(B['physionet'][0]['results']['softmax']['dilution'].keys()) if isinstance(B['physionet'][0]['results']['softmax']['dilution'],dict) else B['physionet'][0]['results']['softmax']['dilution'])
for ds in ['physionet','ushcn']:
    for kind in ['softmax','dotsoftmax']:
        for r in B[ds]:
            v=r['results'][kind]['dilution']
            print('  rev1b',ds,kind,r['seed'],v.get('lemma_predicts_dilution'),v.get('observed_dilution'))

print("="*70); print("§5 Softmax layers carry the read-out")
for ds in ['physionet','ushcn']:
    print(ds)
    vd=st(ds,'softmax','vdisp','ause'); trs=lv(ds,'trSigmaV','ause')
    print('  cosine vdisp AUSE',fmt(vd),'levy trS',fmt(trs),'vdisp ahead in',cnt(vd,trs,'<'),'/5')
    sdz=st(ds,'softmax','sqrtDZ','ause'); sg=lv(ds,'sigma','ause')
    print('  cosine sqrtDZ AUSE',fmt(sdz),'levy sigma',fmt(sg),'sqrtDZ ahead in',cnt(sdz,sg,'<'),'/5')
    print('  cosine Kish AUSE',fmt(st(ds,'softmax','sqrtDkish','ause')),' vs sqrtDZ',fmt(sdz))
    print('  cosine widths vdisp',np.round(st(ds,'softmax','vdisp',*W),2),'sqrtDZ',np.round(st(ds,'softmax','sqrtDZ',*W),2))
    print('  rev1b cosine vdisp AUSE',fmt(bs(ds,'softmax','vdisp','ause')),'sqrtDZ',fmt(bs(ds,'softmax','sqrtDZ','ause')))
    cdg=bs(ds,'softmax','Dg','ause'); ldg=lv(ds,'Dg','ause')
    print('  cosine Dg AUSE (rev1b)',fmt(cdg),'levy Dg',fmt(ldg),'cosine better in',cnt(cdg,ldg,'<'),'/5; diff',np.round(cdg-ldg,3))
    cw=bs(ds,'softmax','Dg',*W); lw=lv(ds,'Dg',*W)
    print('  cosine Dg width',fmt(cw,2),'levy Dg width',fmt(lw,2),'cosine narrower in',cnt(cw,lw,'<'),'/5; levy narrower in',cnt(lw,cw,'<'),'/5; levy narrower pct %.1f'%(100*(1-lw.mean()/cw.mean())))
    ddg=bs(ds,'dotsoftmax','Dg','ause')
    print('  dot Dg AUSE',fmt(ddg),'behind levy by',round(ddg.mean()-ldg.mean(),4))
    print('  dot sqrtDZ AUSE',fmt(st(ds,'dotsoftmax','sqrtDZ','ause')),' dot vdisp',fmt(st(ds,'dotsoftmax','vdisp','ause')))
    lm=np.array([r['stream_mae']['levy'] for r in R[ds]]); sm=np.array([b['softmax_test_mae'] for b in B[ds]])
    print('  cosine control accuracy vs levy (rev1b):',fmt(100*(sm-lm)/lm,1),'%')

print("="*70); print("§5 Across models")
for ds in ['physionet','ushcn']:
    ec=np.array([r['cross_model']['err_corr_levy_softmax'] for r in R[ds]]); ecB=np.array([b['results']['softmax']['cross']['err_corr'] for b in B[ds]])
    print(ds,'err corr levy-softmax rev1',fmt(ec),'rev1b',fmt(ecB),' levy-dot',fmt([r['cross_model']['err_corr_levy_dot'] for r in R[ds]]))
    cDg_vs_levy=np.array([b['results']['softmax']['cross']['soft_projected_vs_levy_err']['Dg']['ause'] for b in B[ds]])
    lDg_vs_soft=np.array([b['results']['softmax']['cross']['levy_signals_vs_this_soft_err']['Dg']['ause'] for b in B[ds]])
    print('  cosine Dg vs levy err AUSE',fmt(cDg_vs_levy),'levy Dg vs own',fmt(lv(ds,'Dg','ause')))
    print('  levy Dg vs cosine err AUSE',fmt(lDg_vs_soft),'cosine Dg vs own',fmt(bs(ds,'softmax','Dg','ause')))
    print('  spearman: cosine Dg vs levy',fmt([b['results']['softmax']['cross']['soft_projected_vs_levy_err']['Dg']['spearman'] for b in B[ds]]),
          'levy Dg vs cosine',fmt([b['results']['softmax']['cross']['levy_signals_vs_this_soft_err']['Dg']['spearman'] for b in B[ds]]))
    dDg_vs_levy=np.array([b['results']['dotsoftmax']['cross']['soft_projected_vs_levy_err']['Dg']['ause'] for b in B[ds]])
    print('  dot Dg vs levy err AUSE',fmt(dDg_vs_levy))

print("="*70); print("§5 What labels still buy")
for ds in ['physionet','ushcn']:
    lm=np.array([r['stream_mae']['levy'] for r in R[ds]])
    ens=np.array([r['stream_mae']['ensemble'] for r in R[ds]])
    print(ds,'ensemble dMAE',fmt(100*(ens-lm)/lm,1),'ens CRPS',fmt(st(ds,'ensemble','spread','crps')),'ens AUSE',fmt(st(ds,'ensemble','spread','ause')))
    print('  nll AUSE',fmt(st(ds,'nll','sigma','ause')),'betanll AUSE',fmt(st(ds,'betanll','sigma','ause')),'tnp AUSE',fmt(st(ds,'tnp','sigma','ause')))
    ph=lv(ds,'posthoc','ause'); dg=lv(ds,'Dg','ause')
    print('  posthoc AUSE',fmt(ph),'out-ranks Dg in',cnt(ph,dg,'<'),'/5; posthoc width',fmt(lv(ds,'posthoc',*W),2),'Dg width',fmt(lv(ds,'Dg',*W),2))
    print('  posthoc dMAE',fmt(100*(np.array([r['stream_mae'].get('posthoc',np.nan) for r in R[ds]])-lm)/lm,1) if 'posthoc' in R[ds][0]['stream_mae'] else '  (no posthoc stream_mae)')

print("="*70); print("§5 The measurements")
for ds in ['physionet','ushcn']:
    lm=np.array([r['stream_mae']['levy'] for r in R[ds]])
    print(ds,'levy MAE',fmt(lm))
    print('  sigma CRPS',fmt(lv(ds,'sigma','crps')),'k_draw CRPS',fmt(lv(ds,'k_draw','crps')),'sigma<=k_draw in',cnt(lv(ds,'sigma','crps'),lv(ds,'k_draw','crps'),'<'),'/5 (strict)')
    dec=lv(ds,'decomp[Dg,U]','crps'); sg=lv(ds,'sigma_g','crps'); dgc=lv(ds,'Dg','crps')
    print('  decomp CRPS',fmt(dec),'sigma_g CRPS',fmt(sg),'Dg affine CRPS',fmt(dgc))
    for k in ['sigma','ddu','laplace','mc_dropout','posthoc']:
        v=lv(ds,k,'crps'); print(f'  decomp ahead of {k:10s} ({fmt(v)}) in {cnt(dec,v,"<")}/5')
    ens=st(ds,'ensemble','spread','crps'); print('  ensemble CRPS',fmt(ens),'ens ahead of decomp in',cnt(ens,dec,'<'),'/5; decomp ahead in',cnt(dec,ens,'<'),'/5')
    print('  nll CRPS',fmt(st(ds,'nll','sigma','crps')),'betanll',fmt(st(ds,'betanll','sigma','crps')),'tnp',fmt(st(ds,'tnp','sigma','crps')))

print("="*70); print("§5 Which scale")
for ds in ['physionet','ushcn']:
    print(ds)
    for r in R[ds]:
        f=r['scores']['levy']['decomp[Dg,U]']['fit']; fab=r['scores']['levy']['decomp[Dg,U]']['conformal_AB']['fit']; fba=r['scores']['levy']['decomp[Dg,U]']['conformal_BA']['fit']
        print(f"  seed{r['seed']} main fit a={f['a']:.4g} b={f['b']:.4g} c={f['c']:.3g} b/a={f['b']/f['a']*100:.1f}%  | AB b/a={fab['b']/fab['a']*100:.1f}% c={fab['c']:.2g} | BA b/a={fba['b']/fba['a']*100:.1f}% c={fba['c']:.2g}")
    pf=lv(ds,'sqrt_Dg',*WPF); pfcov=lv(ds,'sqrt_Dg','conformal_AB','conf@90_paramfree','coverage')
    print('  paramfree sqrtDg width@90',fmt(pf,2),'cov',fmt(pfcov))
    print('  sigma AB width',fmt(lv(ds,'sigma',*W),2),' Dg AB width',fmt(lv(ds,'Dg',*W),2))
    print('  interval score Dg AB',fmt(lv(ds,'Dg',*IS),2),' sqrtDg paramfree',fmt(lv(ds,'sqrt_Dg','conformal_AB','conf@90_paramfree','interval_score'),2),' sqrtDg AB affine',fmt(lv(ds,'sqrt_Dg',*IS),2))
    print('  paramfree sigma width',fmt(lv(ds,'sigma','conformal_AB','conf@90_paramfree','median_width'),2))

print("="*70); print("§5 Coverage and tails")
for ds in ['physionet','ushcn']:
    print(ds)
    for sig in ['sigma','Dg','sqrt_Dg']:
        for lev in ['80','90','95']:
            for order in ['conformal_AB','conformal_BA']:
                for key in [f'conf@{lev}', f'conf@{lev}_paramfree']:
                    try:
                        c=lv(ds,sig,order,key,'coverage')
                    except KeyError: continue
                    dev=100*(c.mean()-int(lev)/100)
                    mn=100*(c.min()-int(lev)/100)
                    print(f"  {sig:8s} {order} {key:18s} cov {fmt(c)} mean-dev {dev:+.2f} pts, min seed dev {mn:+.2f} pts, per-seed {np.round(100*(c-int(lev)/100),2)}")
    print('  n_val_records',[r['n_val_records'] for r in R[ds]],'n_test_records',[r['n_test_records'] for r in R[ds]],'split',[r['split_AB'] for r in R[ds]])
    print('  n test targets',[r['dilution']['levy[Dg,U]']['n'] for r in R[ds]])

print("="*70); print("Thinning within 1%")
for ds in ['physionet','ushcn']:
    for pi in ['0.9','0.7','0.5','0.3']:
        v=np.array([r['thinning'][pi]['mean_ratio_Lambda'] for r in R[ds]])
        print(f"  {ds} pi={pi} mean ratio {fmt(v,4)} max |dev| {100*np.abs(v-1).max():.2f}%")

print("="*70); print("Reliability (Appendix B)")
for ds in ['physionet','ushcn']:
    rel=[r['reliability']['levy[Dg]'] for r in R[ds]]
    slopes=np.array([x['slope_err2_on_Dg'] for x in rel]); cu=np.array([x['corr_resid_U'] for x in rel])
    print(ds,'slope',fmt(slopes),'per-seed',np.round(slopes,3),'corr_resid_U',fmt(cu),'per-seed',np.round(cu,3))
    err2=np.array([[b['mean_err2'] for b in x['bins']] for x in rel]); mdg=np.array([[b['mean_Dg'] for b in x['bins']] for x in rel])
    print('  seed-avg err2 by decile',np.round(err2.mean(0),3))
    print('  seed-avg Dg by decile',np.round(mdg.mean(0),3))
    from scipy.stats import spearmanr
    for i,x in enumerate(rel):
        e=err2[i]; rc_all=spearmanr(np.arange(10),e).correlation; rc_2_10=spearmanr(np.arange(9),e[1:]).correlation
        print(f'  seed{i} rank corr deciles 1-10: {rc_all:.3f}; deciles 2-10: {rc_2_10:.3f}; err2: {np.round(e,3)}')
    # recompute slope from bins
    for i,x in enumerate(rel):
        sl=np.polyfit(mdg[i],err2[i],1)[0]; print(f'   seed{i} refit slope from bins {sl:.4f} vs stored {slopes[i]:.4f}')
