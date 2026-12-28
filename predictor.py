"""Reproducible, date-causal football forecasting pipeline. No LLM."""
import os,json,math,datetime as dt,urllib.request,re,collections,pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from scipy.special import gammaln
from scipy.optimize import minimize
ROOT=pathlib.Path(__file__).parent
DATA=ROOT/'data'; DOCS=ROOT/'docs'
UTC=dt.timezone.utc
NOW=dt.datetime.now(UTC)
def download(url,headers={}):
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as r: return json.load(r)
def score(m):
    s=m.get('score'); v=s.get('ft') if isinstance(s,dict) else s
    return v if isinstance(v,list) and len(v)==2 and all(isinstance(z,int) for z in v) else None
def team(x):
    # Stable aliases for known name variants.
    x=re.sub(r'[^a-z0-9 ]',' ',x.lower())
    aliases={'internazionale':'inter','inter':'inter','milan':'milan','hellas verona':'verona','verona':'verona','como':'como','genoa':'genoa','parma':'parma','juventus':'juventus','napoli':'napoli','roma':'roma','lazio':'lazio','atalanta':'atalanta','fiorentina':'fiorentina','bologna':'bologna','udinese':'udinese','lecce':'lecce','monza':'monza','sassuolo':'sassuolo','torino':'torino','cagliari':'cagliari','empoli':'empoli','venezia':'venezia','spezia':'spezia','salernitana':'salernitana','sampdoria':'sampdoria','cremonese':'cremonese','frosinone':'frosinone','pisa':'pisa','palermo':'palermo','bari':'bari','benevento':'benevento','crotone':'crotone','chievo':'chievo','brescia':'brescia','spal':'spal','pescara':'pescara','carpi':'carpi','cesena':'cesena'}
    for k in sorted(aliases,key=len,reverse=True):
        if re.search(r'\b'+k+r'\b',x): return aliases[k]
    return ' '.join(x.split())
def roundnum(m):
    a=re.search(r'\d+',str(m.get('round','')))
    return int(a.group()) if a else 0
def load():
    ret=[]
    for p in sorted(DATA.glob('*.json')):
        if not re.fullmatch(r"\d{4}-\d{2}",p.stem):continue
        y=int(p.stem[:4])
        for m in json.loads(p.read_text())['matches']:
            if m.get('date'):
                ret.append(dict(m,season=y,home=team(m['team1']),away=team(m['team2']),goals=score(m),matchday=roundnum(m)))
    return sorted(ret,key=lambda m:(m['date'],m.get('time',''),m['home']))
def current_source():
    token=os.environ.get('FOOTBALL_DATA_TOKEN')
    if not token:
        try:
            data=download('https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/it.1.json')
            if len(data['matches'])==380: (DATA/'2026-27.json').write_text(json.dumps(data,ensure_ascii=False))
        except Exception as e: print('OpenFootball: aggiornamento fallito',type(e).__name__)
        return 'OpenFootball (CC0)',False
    try:
        data=download('https://api.football-data.org/v4/competitions/SA/matches?season=2026',{'X-Auth-Token':token})
        matches=[]
        from zoneinfo import ZoneInfo
        for m in data['matches']:
            stamp=dt.datetime.fromisoformat(m['utcDate'].replace('Z','+00:00')).astimezone(ZoneInfo('Europe/Rome'))
            ft=m.get('score',{}).get('fullTime',{})
            r=[ft.get('home'),ft.get('away')]
            row={'round':f"Matchday {m['matchday']}",'date':stamp.date().isoformat(),'time':stamp.strftime('%H:%M'),'utc':m['utcDate'],'team1':m['homeTeam']['name'],'team2':m['awayTeam']['name'],'status':m['status']}
            if m['status']=='FINISHED' and all(isinstance(z,int) for z in r): row['score']={'ft':r}
            matches.append(row)
        if len(matches)<380: raise ValueError('incomplete fixture list')
        (DATA/'2026-27.json').write_text(json.dumps({'matches':matches},ensure_ascii=False))
        return 'football-data.org (API)',True
    except Exception as e:
        print('API non disponibile:',type(e).__name__)
        return 'OpenFootball (dati archiviati)',False
G=np.arange(11)
MASK=[G[:,None]>G[None,:],G[:,None]==G[None,:],G[:,None]<G[None,:]]
def matrix(lh,la,rho=-.07):
    a=np.exp(G*np.log(lh)-lh-gammaln(G+1)); b=np.exp(G*np.log(la)-la-gammaln(G+1)); q=np.outer(a,b)
    q[0,0]*=1-lh*la*rho; q[0,1]*=1+lh*rho; q[1,0]*=1+la*rho; q[1,1]*=1-rho
    q=np.maximum(q,1e-12);return q/q.sum()
def probs(q): return np.array([q[m].sum() for m in MASK])
def result(g): return 0 if g[0]>g[1] else 1 if g[0]==g[1] else 2
class State:
    def __init__(self): self.elo=collections.defaultdict(lambda:1500.);self.logs=collections.defaultdict(list);self.hg=[];self.ag=[];self.season=None;self.attack=collections.defaultdict(float);self.defence=collections.defaultdict(float)
    def start(self,y):
        if self.season!=y:
            for k in self.elo: self.elo[k]=1500+.75*(self.elo[k]-1500)
            for k in self.attack:self.attack[k]*=.75;self.defence[k]*=.75
            self.season=y
    def feat(self,m):
        h,a=m['home'],m['away'];d=dt.date.fromisoformat(m['date'])
        def hist(t,venue=None):
            l=[z for z in self.logs[t] if venue is None or z[3]==venue][-10:]
            l5=l[-5:];n=len(l);n5=len(l5)
            return [(sum(z[1] for z in l)+4*1.3)/(n+4),(sum(z[2] for z in l)+4*1.3)/(n+4),(sum(3 if z[1]>z[2] else 1 if z[1]==z[2] else 0 for z in l5)+5)/(n5+4),min(21,(d-self.logs[t][-1][0]).days) if self.logs[t] else 7]
        hd,ad=hist(h),hist(a);hv,av=hist(h,True),hist(a,False)
        meanh=(sum(self.hg[-500:])+30*1.5)/(len(self.hg[-500:])+30);meana=(sum(self.ag[-500:])+30*1.15)/(len(self.ag[-500:])+30)
        lh=float(np.clip(meanh*math.exp(self.attack[h]+self.defence[a]),.15,4));la=float(np.clip(meana*math.exp(self.attack[a]+self.defence[h]),.15,4))
        q=matrix(lh,la);diff=(self.elo[h]-self.elo[a]+65)/400
        # Elo outcome calibration fitted later in a multinomial model.
        x=[diff,*hd,*ad,*hv,*av,lh,la,self.attack[h],self.attack[a],self.defence[h],self.defence[a]]
        return np.array(x),q,(lh,la)
    def update(self,m):
        h,a=m['home'],m['away'];g=m['goals'];d=dt.date.fromisoformat(m['date']);_,_,(lh,la)=self.feat(m)
        s=1 if g[0]>g[1] else .5 if g[0]==g[1] else 0;e=1/(1+10**(-(self.elo[h]-self.elo[a]+65)/400));delta=22*(s-e)
        self.elo[h]+=delta;self.elo[a]-=delta
        for t,opp,gg,lam in [(h,a,g[0],lh),(a,h,g[1],la)]:
            v=.045*np.clip(gg-lam,-4,4);self.attack[t]=float(np.clip(self.attack[t]+v,-1,1));self.defence[opp]=float(np.clip(self.defence[opp]+v,-1,1))
        self.logs[h].append((d,*g,True));self.logs[a].append((d,g[1],g[0],False));self.hg.append(g[0]);self.ag.append(g[1])
def train(rows):
    import itertools
    state=State(); records=[]
    for date,group in itertools.groupby([m for m in rows if m['goals'] is not None and m['date']<NOW.date().isoformat()],key=lambda m:m['date']):
        batch=list(group);state.start(batch[0]['season'])
        # all forecasts use state as it existed before this calendar day
        for m in batch:
            x,q,_=state.feat(m);records.append((m,x,q,result(m['goals'])))
        for m in batch:state.update(m)
    return state,records
def fit(records,maxyear):
    r=[r for r in records if r[0]['season']<maxyear]
    X=np.stack([z[1] for z in r]);Y=[z[3] for z in r]
    return LogisticRegression(max_iter=1000,C=.3).fit(X[:,:1],Y),LogisticRegression(max_iter=1000,C=.12).fit(X,Y)
def components(x,q,models):
    e,l=models
    return np.stack([probs(q),e.predict_proba(x[None,:1])[0],l.predict_proba(x[None,:])[0]])
def combine(x,q,models,w):
    p=w@components(x,q,models)
    old=probs(q);out=q.copy()
    for i,m in enumerate(MASK):out[m]*=p[i]/max(old[i],1e-12)
    return out/out.sum()
def summaries(q):
    p=probs(q);top=np.argsort(q.ravel())[-5:][::-1]
    by_outcome=[]
    for mask in MASK:
        i=int(np.argmax(np.where(mask,q,-1)));by_outcome.append({'result':f'{i//11}-{i%11}','p':float(q.ravel()[i])})
    return {'p':p.tolist(),'score_by_outcome':by_outcome,'score':[{'result':f'{i//11}-{i%11}','p':float(q.ravel()[i])} for i in top],'over25':float(q[(G[:,None]+G[None,:])>2].sum()),'btts':float(q[1:,1:].sum()),'goals':[float((q*G[:,None]).sum()),float((q*G[None,:]).sum())]}
def metrics(ps,ys):
    p=np.asarray(ps);y=np.asarray(ys);oh=np.eye(3)[y]
    return {'n':len(y),'accuracy':float((p.argmax(1)==y).mean()),'logloss':float(log_loss(y,p,labels=[0,1,2])),'brier':float(((p-oh)**2).sum(1).mean())}
def future(m):
    if m.get('goals') or m.get('status') in ('IN_PLAY','PAUSED','FINISHED','POSTPONED','CANCELLED','SUSPENDED'):return False
    if m.get('utc') and m.get('status')=='TIMED':
        try:return dt.datetime.fromisoformat(m['utc'].replace('Z','+00:00'))>NOW
        except ValueError:return False
    return m['date']>NOW.date().isoformat()
def xg_validation(records,features,opt):
    train_models=fit(records,2025)
    val=[];test=[]
    for m,x,q,y in records:
        if m['season']!=2025:continue
        f=features.get((m['date'],m['home'],m['away']))
        if not f:continue
        old=probs(combine(x,q,train_models,opt));new=probs(matrix(*f['lambda']))
        (val if m['date']<'2026-01-01' else test).append((old,new,y))
    if min(len(val),len(test))<60:return {'weight':0.,'validation_n':len(val),'test_n':len(test),'status':'campione insufficiente'}
    def evalset(rows,w):
        return metrics([(1-w)*a+w*b for a,b,y in rows],[y for a,b,y in rows])
    w=min([0.,.1,.2,.3,.4,.5],key=lambda w:evalset(val,w)['logloss'])
    b=evalset(test,0.);c=evalset(test,w)
    passed=w>0 and c['logloss']<b['logloss'] and c['brier']<b['brier']
    return {'weight':w if passed else 0.,'candidate_weight':w,'validation_n':len(val),'test_n':len(test),'baseline':b,'candidate':c,'status':'approvato' if passed else 'non migliorativo sul test'}
def main():
    global NOW
    source,api=current_source();rows=load();state,records=train(rows)
    models=fit(records,2022)
    val=[r for r in records if 2022<=r[0]['season']<2024]
    vp=np.stack([components(r[1],r[2],models) for r in val]);vy=np.array([r[3] for r in val])
    opt=minimize(lambda w:-np.log(np.clip(np.einsum('nmc,m->nc',vp,w)[np.arange(len(vy)),vy],1e-10,1)).mean(),[1/3]*3,bounds=[(0,1)]*3,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP').x
    opt=np.maximum(opt,0);opt/=opt.sum()
    test=[r for r in records if 2024<=r[0]['season']<2026]
    testmodels=fit(records,2024)
    t=[combine(r[1],r[2],testmodels,opt) for r in test];y=[r[3] for r in test]
    baseline=np.bincount([r[3] for r in records if r[0]['season']<2024],minlength=3);baseline=baseline/baseline.sum()
    report={'ensemble':metrics([probs(q) for q in t],y),'baseline':metrics([baseline]*len(y),y),'models':{name:metrics([components(r[1],r[2],testmodels)[i] for r in test],y) for i,name in enumerate(['Poisson corretto','Elo','Regressione'])},'weights':opt.tolist(),'exact':float(np.mean([np.argmax(q)==r[0]['goals'][0]*11+r[0]['goals'][1] for q,r in zip(t,test)])),'top3':float(np.mean([r[0]['goals'][0]*11+r[0]['goals'][1] in np.argsort(q.ravel())[-3:] for q,r in zip(t,test)]))}
    from advanced import Pitch
    pitch=Pitch(NOW,team);pitch.load(rows);features=pitch.features(rows) if pitch.xg else {}
    xg_test=xg_validation(records,features,opt) if features else {'weight':0.,'status':'dati xG non disponibili'}
    import lineup_model as lm
    lineup_baseline={}
    if pitch.historical_lineups:
        m25=fit(records,2025);m26=fit(records,2026)
        for m,x,q,y in records:
            if m['season']<2025:continue
            base=combine(x,q,m25 if m['season']==2025 else m26,opt)
            lineup_baseline[lm.key(m)]={'p':probs(base),'expected':[float((base*G[:,None]).sum()),float((base*G[None,:]).sum())],'y':y}
    lineup_features=lm.generate(rows,pitch.historical_lineups,pitch.lineups,lineup_baseline,NOW) if lineup_baseline else {}
    lineup_test,coef=lm.validate(rows,lineup_features,lineup_baseline,metrics)
    import v2
    base_val=np.einsum('nmc,m->nc',vp,opt)
    core_report,core_model,shadow_model=v2.core(records,val,test,base_val,np.stack([probs(q) for q in t]),matrix,probs,metrics)
    try:
        pm,cm,cups,aux_status=v2.aux_data(pitch,rows,NOW)
        aux_features,aux_details=v2.context_features(rows,pitch,pm,cm,cups,NOW)
    except Exception as e:
        print('V2 dati ausiliari:',type(e).__name__)
        aux_status={'status':'non disponibile: '+type(e).__name__};aux_features={};aux_details={}
    aux_features['Elo dinamico xG']={k:[z] for k,z in v2.xg_elo(rows,pitch,NOW).items()}
    extra_report,extra_coefs=v2.enrichment(records,aux_features,{k:v['p'] for k,v in lineup_baseline.items()},metrics)
    NOW=dt.datetime.now(UTC)
    current=[m for m in rows if m['season']==2026];today=NOW.date().isoformat()
    missing=[m for m in current if m['date']<today and not m['goals'] and m.get('status') not in ['POSTPONED','CANCELLED','SUSPENDED']]
    fresh=not missing
    live=fit(records,2026);state.start(2026)
    latest=max([m['date'] for m in current if m['goals']],default=None)
    matches=[]
    for m in current:
        r={k:m.get(k) for k in ['team1','team2','matchday','date','time','utc','goals','status']}
        r['id']=f"{m['matchday']}-{m['home']}-{m['away']}"
        if fresh and future(m):
            x,q,_=state.feat(m);joint=combine(x,q,live,opt)
            k=pitch.key_for(m);f=features.get(k);w=xg_test['weight'] if f else 0.
            original_joint=joint.copy()
            if core_model is not None and not w and not lineup_test['weight']:
                cw=core_report['weight']
                if isinstance(core_model,v2.DC):
                    joint=(1-cw)*joint+cw*core_model.joint(x,matrix)
                else:
                    p=(1-cw)*probs(joint)+cw*v2.predict(core_model,x[None,:],matrix,probs)[0]
                    before=probs(joint)
                    for i,mask in enumerate(MASK):joint[mask]*=p[i]/max(before[i],1e-12)
                    joint/=joint.sum()
            if w: joint=(1-w)*joint+w*matrix(*f['lambda'])
            lineup_context=lineup_features.get(k)
            lineup_base=None;lineup_candidate=None;lineup_applied=False
            if lineup_context and coef is not None and not w:
                lineup_base=probs(joint)
                lineup_candidate=lm.adjusted(lineup_base,lineup_context['features'],coef)
                # The retrospective validation uses actual starting XI only.
                # A predicted XI remains a clearly labeled scenario until we
                # have prospective validation; never silently mix it in.
                if lineup_test['weight'] and lineup_context['confirmed']:
                    for i,mask in enumerate(MASK):joint[mask]*=lineup_candidate[i]/max(lineup_base[i],1e-12)
                    joint/=joint.sum();lineup_applied=True
            r['prediction']=summaries(joint)
            r['prediction']['xg_weight']=w
            r['prediction']['lineup_applied']=lineup_applied
            if lineup_base is not None:
                r['prediction']['lineup_base']=lineup_base.tolist()
                r['prediction']['lineup_candidate']=lineup_candidate.tolist()
            r['prediction']['v2_base']=probs(original_joint).tolist()
            r['prediction']['v2_model']=core_report['selected'] if core_model is not None and not w and not lineup_test['weight'] else None
            shadow={}
            if shadow_model is not None:
                cw=core_report['candidate_weight'];shadow[core_report['selected']]=((1-cw)*probs(original_joint)+cw*v2.predict(shadow_model,x[None,:],matrix,probs)[0]).tolist()
            for name,c in extra_coefs.items():
                z=aux_features[name].get(k)
                if z is not None:shadow[name]=v2.shift(probs(original_joint),z,c).tolist()
            if shadow:r['prediction']['v2_shadow']=shadow
            if f:r['advanced']={'xg':f}
            if k in aux_details:r.setdefault('advanced',{})['v2_context']=aux_details[k]
            if k in pitch.lineups:r.setdefault('advanced',{})['lineups']=pitch.lineups[k]
            if lineup_context:r.setdefault('advanced',{})['lineup_assessment']=lineup_context
            def recent(t):
                l=state.logs[t][-5:]
                return {'form':['V' if z[1]>z[2] else 'N' if z[1]==z[2] else 'P' for z in l],'gf':sum(z[1] for z in l),'ga':sum(z[2] for z in l),'elo':round(state.elo[t])}
            r['recent']=[recent(m['home']),recent(m['away'])]
        matches.append(r)
    DOCS.mkdir(exist_ok=True)
    data={'updated':NOW.isoformat(),'source':source,'api':api,'fresh':fresh,'latest':latest,'missing':len(missing),'played':sum(m['goals'] is not None for m in current),'matches':matches,'report':report,'history_count':len(records),'advanced':{'source':'PitchAPI','status':pitch.status,'xg_matches':len(pitch.xg),'lineups':len(pitch.lineups),'historical_lineups':len(pitch.historical_lineups),'validation':xg_test,'lineup_validation':lineup_test}}
    data['v2']={'core':core_report,'auxiliary':extra_report,'coverage':aux_status,'note':'I moduli con copertura limitata restano sperimentali; i confronti retrospettivi non equivalgono a una verifica in tempo reale.'}
    # Preserve pre-match snapshots; only near kickoff when exact UTC is known.
    ap=DOCS/'archive.json';archive=json.loads(ap.read_text()) if ap.exists() else {}
    if fresh:
        for day in sorted({m['matchday'] for m in matches}):
            group=[m for m in matches if m['matchday']==day]
            kick=[dt.datetime.fromisoformat(m['utc'].replace('Z','+00:00')) for m in group if m.get('utc')]
            if kick:
                hours=(min(kick)-NOW).total_seconds()/3600
                if 0<hours<=8:
                    for m in group:
                        if m.get('prediction'): archive.setdefault(m['id']+'-8h',{'at':NOW.isoformat(),'stage':'8h giornata','id':m['id'],'prediction':m['prediction'],'lineup_context':m.get('advanced',{}).get('lineups'),'lineup_assessment':m.get('advanced',{}).get('lineup_assessment')})
        for m in matches:
            if m.get('prediction') and m.get('utc'):
                hours=(dt.datetime.fromisoformat(m['utc'].replace('Z','+00:00'))-NOW).total_seconds()/3600
                for horizon in [2,.75]:
                    if 0<hours<=horizon:archive.setdefault(m['id']+f'-{horizon}h',{'at':NOW.isoformat(),'stage':f'{horizon}h partita','id':m['id'],'prediction':m['prediction'],'lineup_context':m.get('advanced',{}).get('lineups'),'lineup_assessment':m.get('advanced',{}).get('lineup_assessment')})
    for snapshot in archive.values():
        for m in matches:
            if m['id']==snapshot['id'] and m['goals']:
                snapshot['goals']=m['goals']
                original=next((x for x in current if x['matchday']==m['matchday'] and x['team1']==m['team1'] and x['team2']==m['team2']),None)
                if original:
                    actual=pitch.historical_lineups.get(pitch.key_for(original))
                    if actual:snapshot.setdefault('actual_lineup',actual)
                break
    ap.write_text(json.dumps(archive,ensure_ascii=False))
    data['archive']=list(archive.values())
    (DOCS/'data.json').write_text(json.dumps(data,ensure_ascii=False))
    print(json.dumps({k:v for k,v in data.items() if k not in ['matches','archive']},indent=2))
if __name__=='__main__':main()
