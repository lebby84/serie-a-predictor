"""Chronological lineup model. A player's team-based rating is estimated only
from previous games; the historical XI is the actual starting XI, not an
archived pre-match predicted XI. No injuries are inferred.
"""
from collections import defaultdict, Counter
import itertools, numpy as np
from scipy.optimize import minimize

def key(m):return (m['date'],m['home'],m['away'])

class LineupHistory:
    def __init__(self):self.history=defaultdict(list)
    def side(self,team,side):
        hist=self.history[team][-12:]
        valid=[z for z in hist if z is not None]
        if len(valid)<6:return None
        ids=side['ids'];counts=Counter(p for z in valid for p in z['ids'])
        if len(set(ids)&set(counts))<7:return None
        names={p:n for z in valid for p,n in zip(z['ids'],z['names'])}
        n=len(valid);usual=sorted(counts,key=lambda p:(-counts[p],p))[:11]
        # Team residuals relative to the already-existing expected goals.
        # Estimate each player's residual relative to team-wide mean, then
        # shrink strongly (equivalent to 8 extra games at zero).
        av=np.mean([z['residual'] for z in valid],axis=0)
        effects={}
        for p,c in counts.items():
            total=np.sum([np.array(z['residual'])-av for z in valid if p in z['ids']],axis=0)
            effects[p]=total/(c+8.)
        cur=np.mean([effects.get(p,np.zeros(2)) for p in ids],axis=0)
        typical=np.mean([np.mean([effects.get(p,np.zeros(2)) for p in z['ids']],axis=0) for z in valid],axis=0)
        delta=cur-typical
        continuity=sum(counts[p] for p in ids)/(11*n)
        return {'continuity':float(continuity),'usual_count':len(set(ids)&set(usual)),
                'usual_missing':[names.get(p,'') for p in usual if p not in ids],
                'known_count':len(set(ids)&set(counts)),'history_n':n,
                'attack_delta':float(delta[0]),'conceded_delta':float(delta[1])}
    def assess(self,m,sides):
        if not sides or len(sides)!=2:return None
        h=self.side(m['home'],sides[0]);a=self.side(m['away'],sides[1])
        if not h or not a:return None
        # Features describe the lineup difference, not team strength,
        # which is already present in the base model.
        v=[3*(h['continuity']-a['continuity']),
           3*(h['attack_delta']+a['conceded_delta']),
           3*(a['attack_delta']+h['conceded_delta'])]
        return {'home':h,'away':a,'features':v,'confirmed':all(x['confirmed'] for x in sides)}
    def update(self,m,sides,expected):
        if not m.get('goals'):return
        for i,t in enumerate((m['home'],m['away'])):
            if not sides or expected is None:
                self.history[t].append(None);continue
            opp=1-i
            z={'ids':sides[i]['ids'],'names':sides[i]['starters'],
               'residual':[float(np.clip(m['goals'][i]-expected[i],-4,4)),
                           float(np.clip(m['goals'][opp]-expected[opp],-4,4))]}
            self.history[t].append(z)

def generate(rows,historical,upcoming,baseline,now):
    """Freeze a day's information before making every prediction for that day."""
    tracker=LineupHistory();features={}
    for date,block in itertools.groupby(rows,key=lambda m:m['date']):
        batch=list(block)
        for m in batch:
            k=key(m);sides=historical.get(k) if m.get('goals') else upcoming.get(k)
            f=tracker.assess(m,sides)
            if f:features[k]=f
        if date>=now.date().isoformat():continue
        for m in batch:
            if m.get('goals'):
                tracker.update(m,historical.get(key(m)),baseline.get(key(m),{}).get('expected'))
    return features

def adjusted(p,features,coef):
    z=np.asarray(features)@np.asarray(coef).reshape(3,2)
    logits=np.log(np.maximum(p,1e-12))+np.array([z[0],0.,z[1]])
    logits-=logits.max();e=np.exp(logits);return e/e.sum()

def validate(rows,features,baseline,metric):
    va=[];te=[]
    for m in rows:
        k=key(m)
        if m['season']!=2025 or k not in features or k not in baseline:continue
        f=features[k]; b=baseline[k]
        if not f['confirmed']:continue
        (va if m['date']<'2026-01-01' else te).append((b['p'],f['features'],b['y']))
    result={'status':'campione insufficiente','weight':0.,'train_n':len(va),'test_n':len(te)}
    if min(len(va),len(te))<60:return result,None
    # Fit one strongly regularized six-parameter correction, with fixed
    # penalty selected in advance. No intercept; a zero lineup signal means
    # no change to the original probabilities.
    def objective(c):
        return float(-np.mean([np.log(max(adjusted(p,x,c)[y],1e-12)) for p,x,y in va])+.10*np.sum(c*c))
    opt=minimize(objective,np.zeros(6),method='BFGS')
    if not opt.success or not np.all(np.isfinite(opt.x)):return dict(result,status='ottimizzazione non riuscita'),None
    coef=opt.x
    b=metric([p for p,x,y in te],[y for p,x,y in te])
    c=metric([adjusted(p,x,coef) for p,x,y in te],[y for p,x,y in te])
    accepted=c['logloss']<b['logloss'] and c['brier']<b['brier']
    result.update({'baseline':b,'candidate':c,'weight':1. if accepted else 0.,
                   'status':'approvato su XI ufficiali storici' if accepted else 'non migliorativo sul test'})
    return result,coef
