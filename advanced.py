"""Optional PitchAPI enrichment. No credentials in the cache or public output.
Only completed matches on earlier dates enter rolling features.
"""
import os,json,datetime as dt, pathlib,urllib.request,urllib.parse,time,threading,concurrent.futures,math
from collections import defaultdict
from zoneinfo import ZoneInfo
CACHE=pathlib.Path(__file__).parent/'data'/'pitch_cache.json'
class Pitch:
    def __init__(self,now,normalize):
        self.now=now; self.normalize=normalize
        self.key=os.environ.get('PITCH_API_KEY')
        self.status='chiave non configurata' if not self.key else 'in attesa di verifica'
        self.cache={};self.matches={}; self.xg={};self.lineups={};self.historical_lineups={}
        self.lock=threading.Lock();self.last=0.
        if CACHE.exists():
            try:self.cache=json.loads(CACHE.read_text())
            except Exception:pass
    def request(self,path,params=None):
        with self.lock:
            time.sleep(max(0,.20-(time.monotonic()-self.last)))
            self.last=time.monotonic()
        url='https://api.pitchapi.dev/v1'+path
        if params:url+='?'+urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'X-API-KEY':self.key}),timeout=12) as res:
                return json.load(res)['data']
        except Exception as e:
            return None
    def _date(self,m):
        try:return dt.datetime.fromisoformat(m['time_utc'].replace('Z','+00:00')).astimezone(ZoneInfo('Europe/Rome')).date().isoformat()
        except (ValueError,TypeError,KeyError,AttributeError):return m.get('date')
    def key_for(self,m):
        return (m['date'],m['home'],m['away'])
    def _source_key(self,m):
        return (self._date(m),self.normalize(m['home_team']['name']),self.normalize(m['away_team']['name']))
    def _read_xg(self,m):
        key=m['id'];prev=self.cache.get(key)
        if prev and prev.get('xg') is not None:return key,prev['xg']
        if prev and prev.get('retry_after','')>self.now.isoformat():return key,None
        raw=self.request('/matches/'+key+'/shots')
        xg=None
        if raw and raw.get('match_id')==key:
            counts=defaultdict(int);vals=defaultdict(float);seen=set()
            for group in raw.get('periods',[]):
                for shot in group.get('shots',[]):
                    sid=shot.get('id');v=shot.get('expected_goals');tid=shot.get('team_id')
                    if not sid or sid in seen or shot.get('is_own_goal') or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:continue
                    seen.add(sid);counts[tid]+=1;vals[tid]+=v
            h=m['home_team']['id'];a=m['away_team']['id']
            if counts[h] and counts[a]: xg=[round(vals[h],4),round(vals[a],4)]
        self.cache.setdefault(key,{}).update({'xg':xg,'retry_after':(self.now+dt.timedelta(days=1)).isoformat()})
        return key,xg
    def _parse_lineups(self,v,m,confirmed_only=False):
        if not v or v.get('match_id')!=m['id']:return None
        if v.get('home_team',{}).get('id')!=m['home_team']['id'] or v.get('away_team',{}).get('id')!=m['away_team']['id']:return None
        sides=[]
        for name in ('home','away'):
            side=v.get(name,{})
            starters=side.get('starters',[])
            ids=[p.get('player_id') for p in starters]
            if len(starters)!=11 or not all(ids) or len(set(ids))!=11 or not isinstance(side.get('confirmed'),bool):return None
            if confirmed_only and not side['confirmed']:return None
            sides.append({'confirmed':side['confirmed'],'formation':side.get('formation'),'starters':[p['name'] for p in starters],'ids':ids})
        return sides
    def _read_lineup(self,m):
        key=m['id'];prev=self.cache.get(key,{})
        if prev.get('lineup') is not None:return key,prev['lineup']
        if prev.get('lineup_retry_after','')>self.now.isoformat():return key,None
        raw=self.request('/matches/'+key+'/lineups')
        lineup=self._parse_lineups(raw,m,True)
        self.cache.setdefault(key,{}).update({'lineup':lineup,'lineup_retry_after':(self.now+dt.timedelta(days=1)).isoformat()})
        return key,lineup
    def load(self,rows):
        if not self.key:return
        try:
            cat=self.request('/leagues')
            leagues=[l for l in (cat or {}).get('leagues',[]) if l.get('name','').casefold()=='serie a' and l.get('country_code','').upper() in ('IT','ITA','ITALY')]
            if len(leagues)!=1:self.status='Serie A non identificata in modo univoco';return
            lid=leagues[0]['id'];all_matches=[]
            for season in ('2025/2026','2026/2027'):
                result=self.request('/leagues/'+lid+'/matches',{'season':season,'status':'all'})
                if result:all_matches.extend(result.get('matches',[]))
            if not all_matches:self.status='calendario PitchAPI non disponibile';return
            candidates=defaultdict(list)
            for x in all_matches:
                candidates[self._source_key(x)].append(x)
            finished=[]
            for m in rows:
                if m['season']<2025:continue
                k=self.key_for(m);found=candidates.get(k,[])
                if len(found)!=1:continue
                x=found[0];self.matches[k]=x
                # Never trust a historical link unless date, clubs and final score agree.
                if m.get('goals') and m['date']<self.now.date().isoformat() and [x.get('score_home'),x.get('score_away')]==m['goals']:
                    finished.append((k,x))
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                result=dict(pool.map(self._read_xg,[x for _,x in finished]))
            self.xg={k:result[x['id']] for k,x in finished if result.get(x['id']) is not None}
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                lineups=dict(pool.map(self._read_lineup,[x for _,x in finished]))
            self.historical_lineups={k:lineups[x['id']] for k,x in finished if lineups.get(x['id']) is not None}
            CACHE.parent.mkdir(exist_ok=True)
            CACHE.write_text(json.dumps(self.cache,ensure_ascii=False,separators=(',',':')))
            self.status='attiva' if self.xg else 'nessun xG storico verificato'
            for m in rows:
                if m['season']!=2026 or m.get('goals') or not m.get('utc'):continue
                start=dt.datetime.fromisoformat(m['utc'].replace('Z','+00:00')); hours=(start-self.now).total_seconds()/3600
                k=self.key_for(m);x=self.matches.get(k)
                if not x or not 0<hours<=48 or start<=dt.datetime.now(dt.timezone.utc):continue
                v=self.request('/matches/'+x['id']+'/lineups')
                if not v or v.get('match_id')!=x['id'] or start<=dt.datetime.now(dt.timezone.utc):continue
                sides=self._parse_lineups(v,x)
                if sides:self.lineups[k]=sides
        except Exception as e:
            self.status='integrazione non disponibile: '+type(e).__name__
    def features(self,rows):
        """Generate xG priors from matches strictly before each date, no same-day leakage."""
        import itertools
        histories=defaultdict(list);out={}
        for date,batch in itertools.groupby(rows,key=lambda m:m['date']):
            batch=list(batch)
            for m in batch:
                h,a=m['home'],m['away'];left=histories[h][-5:];right=histories[a][-5:]
                if min(len(left),len(right))>=4 and all(z is not None for z in left+right):
                    avg=lambda ls,i:sum(z[i] for z in ls)/len(ls)
                    hs,ha,as_,aa=avg(left,0),avg(left,1),avg(right,0),avg(right,1)
                    out[self.key_for(m)]={'home':[hs,ha,len(left)],'away':[as_,aa,len(right)],
                        'lambda':[max(.2,min(4,(hs+aa)/2*1.10)),max(.2,min(4,(as_+ha)/2*.90))]}
            for m in batch:
                if not m.get('goals') or m['date']>=self.now.date().isoformat():continue
                v=self.xg.get(self.key_for(m))
                histories[m['home']].append(v)
                histories[m['away']].append(v[::-1] if v else None)
        return out
