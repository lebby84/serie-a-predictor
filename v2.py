"""Chronological challenger models. No API credentials, no future information."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingClassifier
from collections import defaultdict
import datetime as dt,itertools

def key(m):return (m['date'],m['home'],m['away'])
class DC:
    # Fit log-linear recalibration of existing dynamic attack/defence rates,
    # including low-score dependence, by penalized joint score likelihood.
    def __init__(self,rest=False):self.rest=rest
    def design(self,X):
        X=np.atleast_2d(X)
        cols=[np.ones(len(X)),np.log(X[:,17]),np.log(X[:,18]),X[:,0]]
        if self.rest:cols.extend([np.clip(X[:,4],0,7)/7,np.clip(X[:,8],0,7)/7])
        return np.stack(cols,axis=1)
    def rates(self,X,c):
        Z=self.design(X);n=Z.shape[1];return np.exp(np.clip(Z@c[:n],-1.6,1.45)),np.exp(np.clip(Z@c[n:2*n],-1.6,1.45))
    def fit(self,X,goals):
        Z=self.design(X);n=Z.shape[1];y=np.asarray(goals);c=np.zeros(2*n+1);c[1]=1;c[n+2]=1;c[-1]=-.05
        def obj(t):
            h,a=self.rates(X,t);rho=t[-1];g,j=y.T
            tau=np.ones(len(y));tau[(g==0)&(j==0)]=(1-h*a*rho)[(g==0)&(j==0)];tau[(g==0)&(j==1)]=(1+h*rho)[(g==0)&(j==1)];tau[(g==1)&(j==0)]=(1+a*rho)[(g==1)&(j==0)];tau[(g==1)&(j==1)]=1-rho
            ll=g*np.log(h)-h-gammaln(g+1)+j*np.log(a)-a-gammaln(j+1)+np.log(np.clip(tau,1e-8,None))
            return -ll.mean()+.025*np.sum((t[:-1]-c[:-1])**2)
        r=minimize(obj,c,method='L-BFGS-B',bounds=[(-3,3)]*(2*n)+[(-.20,.05)])
        if not r.success:raise RuntimeError('DC fit')
        self.coef=r.x;return self
    def predict(self,X,matrix,probs):
        h,a=self.rates(X,self.coef);return np.stack([probs(matrix(l,r,self.coef[-1])) for l,r in zip(h,a)])
    def joint(self,x,matrix):
        h,a=self.rates(x,self.coef);return matrix(h[0],a[0],self.coef[-1])

def fit_model(name,r):
    X=np.stack([z[1] for z in r]);y=np.array([z[3] for z in r])
    if name.startswith('DC'):return DC('riposo' in name).fit(X,[z[0]['goals'] for z in r])
    if name=='CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=200,depth=4,learning_rate=.04,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False).fit(X,y)
    if name=='XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.035,subsample=.85,colsample_bytree=.85,reg_lambda=4,n_jobs=2,random_state=42,eval_metric='mlogloss').fit(X,y)
    return HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=9,l2_regularization=4,learning_rate=.045,random_state=42).fit(X,y)

def predict(model,X,matrix,probs):
    return model.predict(X,matrix,probs) if isinstance(model,DC) else model.predict_proba(np.atleast_2d(X))

def core(records,validation,testing,base_val,base_test,matrix,probs,metrics):
    names=['DC calibrato','DC con riposo','CatBoost','XGBoost']
    tr=[r for r in records if r[0]['season']<2022]
    # Choose one challenger and blending weight only using 2022–24.
    # The later 2024–26 set is a gate, never used to choose a different rival.
    Xv=np.stack([r[1] for r in validation]);yv=[r[3] for r in validation]
    Xt=np.stack([r[1] for r in testing]);yt=[r[3] for r in testing]
    bv=metrics(base_val,yv);bt=metrics(base_test,yt);rep={'baseline':bt,'validation_baseline':bv,'candidates':{},'active':False,'selected':None,'weight':0.,'validation_n':len(yv),'test_n':len(yt)}
    best=(bv['logloss'],None,0.)
    for name in names:
        try:
            mod=fit_model(name,tr);p=predict(mod,Xv,matrix,probs)
            w=min([0,.25,.5,.75,1.],key=lambda w:metrics((1-w)*base_val+w*p,yv)['logloss'])
            v=metrics((1-w)*base_val+w*p,yv);rep['candidates'][name]={'validation':v,'weight':w}
            if w and v['logloss']<best[0] and v['brier']<bv['brier']:best=(v['logloss'],name,w)
        except Exception as e:rep['candidates'][name]={'status':'non disponibile: '+type(e).__name__}
    _,name,w=best
    # Show each fixed-weight test diagnostically, but do not select using it.
    for n,d in rep['candidates'].items():
        if 'weight' not in d:continue
        try:
            mod=fit_model(n,[r for r in records if r[0]['season']<2024]);p=predict(mod,Xt,matrix,probs)
            d['test']=metrics((1-d['weight'])*base_test+d['weight']*p,yt);d['standalone_test']=metrics(p,yt)
        except Exception as e:d['status']='test non riuscito: '+type(e).__name__
    m=None
    if name:
        rep['selected']=name;rep['candidate_weight']=w;d=rep['candidates'][name].get('test')
        if d and d['logloss']<bt['logloss']-.001 and d['brier']<bt['brier']-.001:
            try:m=fit_model(name,[r for r in records if r[0]['season']<2026]);rep['active']=True;rep['weight']=w
            except Exception:pass
    shadow=None
    if name and m is None:
        try:shadow=fit_model(name,[r for r in records if r[0]['season']<2026])
        except Exception:pass
    return rep,m,shadow

def xg_elo(rows,pitch,now):
    # Dynamic Elo contribution computed from historical shots, not current
    # fixture's shots. Fixed 20% update, shrink season transitions.
    ratings=defaultdict(lambda:1500.);plain=defaultdict(lambda:1500.);counts=defaultdict(int);out={};season=None
    for date,block in itertools.groupby(rows,key=lambda m:m['date']):
        batch=list(block)
        if batch[0]['season']!=season:
            season=batch[0]['season']
            for r in (ratings,plain):
                for t in r:r[t]=1500+.75*(r[t]-1500)
        for m in batch:
            h,a=m['home'],m['away']
            if min(counts[h],counts[a])>=5:out[key(m)]=(ratings[h]-ratings[a]-plain[h]+plain[a])/100
        if date>=now.date().isoformat():continue
        for m in batch:
            if m['goals'] is None:continue
            h,a=m['home'],m['away'];g=m['goals'];s=1. if g[0]>g[1] else .5 if g[0]==g[1] else 0.
            x=pitch.xg.get(key(m));sx=s
            if x is not None:
                # Independent Poisson expected Elo score from shot-derived xG.
                from scipy.stats import poisson
                z=np.arange(20);q=np.outer(poisson.pmf(z,x[0]),poisson.pmf(z,x[1]));sx=float(np.tril(q,-1).sum()+.5*np.trace(q));counts[h]+=1;counts[a]+=1
            for r,target in [(plain,s),(ratings,.8*s+.2*sx)]:
                e=1/(1+10**(-(r[h]-r[a]+65)/400));d=22*(target-e);r[h]+=d;r[a]-=d
    return out

def shift(p,z,c):
    v=np.asarray(z)@np.asarray(c).reshape(len(z),2)
    a=np.log(np.maximum(p,1e-12))+np.array([v[0],0,v[1]]);a-=a.max();a=np.exp(a);return a/a.sum()

def enrichment(records,features,baseline,metric):
    # Each candidate: fit on first part of 2025/26, test exactly later dates.
    # Retrospective auxiliary test, shadow only to avoid stacking corrections
    # with a core model whose combined performance has not been validated.
    out={};coefs={}
    for name,fs in features.items():
        tr=[];te=[]
        for m,x,q,y in records:
            k=key(m)
            if m['season']!=2025 or k not in fs or k not in baseline:continue
            (tr if m['date']<'2026-01-01' else te).append((baseline[k],fs[k],y))
        d={'train_n':len(tr),'test_n':len(te),'status':'campione insufficiente'};out[name]=d
        if min(len(tr),len(te))<60:continue
        n=len(tr[0][1]);opt=minimize(lambda c:-np.mean([np.log(max(shift(p,z,c)[y],1e-12)) for p,z,y in tr])+.12*np.sum(c*c),np.zeros(n*2),method='BFGS')
        if not opt.success:continue
        b=metric([p for p,z,y in te],[y for p,z,y in te]);c=metric([shift(p,z,opt.x) for p,z,y in te],[y for p,z,y in te])
        d.update(baseline=b,candidate=c,status='migliorativo, da verificare in prospettiva' if c['logloss']<b['logloss'] and c['brier']<b['brier'] else 'non migliorativo')
        coefs[name]=opt.x
    return out,coefs

def aux_data(pitch,rows,now):
    """Reuse authorized free PitchAPI. Persist only compact historical facts."""
    import pathlib,json,concurrent.futures,math
    path=pathlib.Path(__file__).parent/'data'/'v2_cache.json'
    try:cache=json.loads(path.read_text())
    except Exception:cache={}
    if not pitch.key:return {},{}, {},{'status':'chiave non configurata'}
    players=cache.setdefault('players',{});coaches=cache.setdefault('coaches',{});cups=cache.setdefault('cups',{})
    hist=[(k,m) for k,m in pitch.matches.items() if k in pitch.historical_lineups]
    retry=(now-dt.timedelta(days=1)).isoformat()
    def parse_stats(raw):
        if isinstance(raw,dict):raw=raw.get('players',raw.get('items'))
        if not isinstance(raw,list):return None
        result={}
        def scan(x,d):
            if isinstance(x,list):
                for v in x:scan(v,d)
            elif isinstance(x,dict):
                k=x.get('key');v=x.get('value')
                if isinstance(k,str) and isinstance(v,(int,float)) and math.isfinite(v) and v>=0:d[k.lower().replace('_','')]=float(v)
                for k,v in x.items():
                    if isinstance(v,(dict,list)):scan(v,d)
        for p in raw:
            if not isinstance(p,dict):continue
            ref=p.get('player');pid=ref.get('id') if isinstance(ref,dict) else None;d={};scan(p.get('stats'),d)
            def get(*keys):
                return next((d[k] for k in keys if k in d),None)
            mins=get('minutesplayed','minutes','minsplayed')
            if pid and mins is not None and 0<mins<=130:
                vals=[get('goals'),get('assists'),get('expectedgoals','xg'),get('expectedassists','xa')]
                # Goals/assists often omitted when zero; keep missing xG/xA distinct.
                result[pid]=[mins,*vals]
        return result if len(result)>=20 else None
    def load_one(pair):
        k,m=pair;mid=m['id'];p=players.get(mid,{});c=coaches.get(mid,{})
        if 'data' not in p or (p['data'] is None and p.get('at','')<retry):
            p={'data':parse_stats(pitch.request('/matches/'+mid+'/players')),'at':now.isoformat()}
        if 'data' not in c or (c['data'] is None and c.get('at','')<retry):
            v=pitch.request('/matches/'+mid+'/lineups');s=None
            if pitch._parse_lineups(v,m,True):
                s=[v[t]['coach'].get('name') if isinstance(v[t].get('coach'),dict) else None for t in ('home','away')]
                if not all(isinstance(z,str) and z.strip() for z in s):s=None
            c={'data':s,'at':now.isoformat()}
        return k,mid,p,c
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for k,mid,p,c in pool.map(load_one,hist):players[mid]=p;coaches[mid]=c
    cat=pitch.request('/leagues') or {}; comps=[]
    for l in cat.get('leagues',[]):
        n=l.get('name','').lower()
        if n in ('champions league','uefa champions league','europa league','uefa europa league','conference league','uefa conference league','uefa europa conference league','coppa italia') and (('uefa' in n or l.get('country_code','').upper() in ('EU','EUR','EUROPE','INT','INTERNATIONAL','WORLD','IT','ITA','ITALY'))):
            comps.append(l)
    dates=defaultdict(set);cover=[]
    for l in comps:
        for s in ('2025/2026','2026/2027'):
            k=l['id']+'-'+s;c=cups.get(k,{})
            if c.get('at','')<retry:
                v=pitch.request('/leagues/'+l['id']+'/matches',{'season':s,'status':'played'})
                if v and isinstance(v.get('matches'),list):
                    valid=[]
                    for m in v['matches']:
                        if not isinstance(m.get('score_home'),int) or not isinstance(m.get('score_away'),int):continue
                        try:
                            date=pitch._date(m);dt.date.fromisoformat(date)
                            if date<now.date().isoformat():valid.append([date,pitch.normalize(m['home_team']['name']),pitch.normalize(m['away_team']['name'])])
                        except Exception:continue
                    c={'data':valid,'at':now.isoformat()};cups[k]=c
            if c.get('data'):
                cover.append(l['name']+' '+s)
                for date,h,a in c['data']:dates[h].add(date);dates[a].add(date)
    path.write_text(json.dumps(cache,ensure_ascii=False,separators=(',',':')))
    pm={k:players[m['id']]['data'] for k,m in hist if players.get(m['id'],{}).get('data')}
    cm={k:coaches[m['id']]['data'] for k,m in hist if coaches.get(m['id'],{}).get('data')}
    return pm,cm,dates,{'status':'attiva','player_matches':len(pm),'coach_matches':len(cm),'cup_coverage':cover}

def context_features(rows,pitch,pm,cm,cups,now):
    league=defaultdict(list);coach=defaultdict(list);player=defaultdict(list);att={};fat={};change={};details={}
    sidesall=pitch.historical_lineups|pitch.lineups
    for date,block in itertools.groupby(rows,key=lambda m:m['date']):
        batch=list(block);day=dt.date.fromisoformat(date)
        for m in batch:
            k=key(m);h,a=m['home'],m['away'];s=sidesall.get(k)
            if m['season']>=2025 and cups and all(league[t] for t in (h,a)) and (m['goals'] is not None or 0<=(day-now.date()).days<=2):
                def f(t):
                    prior=set(league[t])|{d for d in cups.get(t,set()) if d<date}
                    n=sum(0<(day-dt.date.fromisoformat(d)).days<=7 for d in prior)
                    rest=min(14,(day-dt.date.fromisoformat(max(prior))).days)
                    return n,rest
                H,A=f(h),f(a);fat[k]=[(H[0]-A[0])/2,(H[1]-A[1])/5];details.setdefault(k,{})['load']=[list(H),list(A)]
            if all(len(coach[t])>=3 and all(coach[t][-3:]) for t in (h,a)):
                H,A=[int(len(set(coach[t][-3:]))>1) for t in (h,a)];change[k]=[H-A];details.setdefault(k,{})['recent_coach_change']=[bool(H),bool(A)]
            if s and len(s)==2:
                strength=[]
                for t,side in zip((h,a),s):
                    vals=[]
                    for pid in side['ids']:
                        hist=player[pid][-10:];minutes=sum(z[0] for z in hist)
                        if minutes<180:continue
                        # Only use xG+xA when both reported in previous matches;
                        # shrink goal/assist contribution, no invented zeros.
                        usable=[z for z in hist if z[3] is not None and z[4] is not None]
                        mins=sum(z[0] for z in usable)
                        if mins<180:continue
                        vals.append(90*sum(z[3]+z[4] for z in usable)/(mins+270))
                    if len(vals)>=7:strength.append((sum(vals)/len(vals),len(vals)))
                if len(strength)==2:
                    att[k]=[5*(strength[0][0]-strength[1][0])];details.setdefault(k,{})['player_attack']=[list(z) for z in strength]
        if date>=now.date().isoformat():continue
        for m in batch:
            if m['goals'] is None:continue
            k=key(m)
            for i,t in enumerate((m['home'],m['away'])):
                league[t].append(date);coach[t].append(cm.get(k,[None,None])[i])
            for pid,z in pm.get(k,{}).items():player[pid].append(z)
    return {'Riposo e coppe':fat,'Cambio allenatore recente':change,'Contributo offensivo XI':att},details
