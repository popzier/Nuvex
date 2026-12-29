"""Causal offline suffix and online pair substitution. No inference or performance measurement."""
from pathlib import Path
import collections, json, statistics
import SurveyDrafts as S, CompareMTP as M, ReportDynamic as D
folder=S.SAVED/'linear-engine'
prompts=json.loads((S.SAVED/'gate-engine/history/prompts.json').read_text())
C=collections.Counter

def inputs():
    profiles={}
    suites={}
    for name in ('chat','code'):
        rows=json.loads((folder/'probes'/f'{name}.json').read_text())
        runs=M.load(folder/f'lift-{name}.json',False)
        base=M.load(S.SAVED/('sim-state-code-baseline.json' if name=='code' else 'sim-dflash-256-baseline.json'),True)
        M.compare(base,runs)
        assert len(rows)==len(runs)==3
        for r,t in zip(rows,runs):
            S.validate(r,t)
            assert t['mode']=='dynamic' and t['draftBands']==24
            assert len(prompts[r['question']])==r['input']
        trace=S.SAVED/'paging-engine/profile'
        measured=M.load(trace/f'{name}.json',False)
        M.compare(base,measured)
        profiles[name]=D.parse((trace/f'{name}.txt').read_text().splitlines(),measured)
        suites[name]=rows[1:],runs[1:]
    return profiles,suites

class Seen:
    """No shared table between answers, insert only confirmed tokens."""
    def __init__(self):
        self.ids=[]
        self.after=collections.defaultdict(list)
    def add(self,t):
        i=len(self.ids)
        for k in range(1,min(12,i)+1):
            self.after[tuple(self.ids[-k:])].append(i)
        self.ids.append(t)
    def copy(self,extension,limit,minimum,method):
        if not limit: return []
        seq=self.ids+extension
        # Exact suffix, most recent tie, only historical continuations.
        if method=='suffix':
            for k in range(min(12,len(seq)),minimum-1,-1):
                starts=self.after.get(tuple(seq[-k:]))
                if starts:
                    i=starts[-1]
                    return self.ids[i:i+limit]
            return []
        # Pair = one previous token, bigram-context = two. Only unanimous
        # historical successors. Extend recursively without learning guesses.
        k=1 if method=='pairs' else 2
        out=[]
        while len(out)<limit:
            prev=self.after.get(tuple((seq+out)[-k:]))
            if not prev or len(prev)<minimum:break
            value=self.ids[prev[-1]]
            if not all(self.ids[j]==value for j in prev):break
            out.append(value)
        return out

class Draft:
    def __init__(self,p):self.p=p; self.calls=0
    def next(self):
        i=self.calls
        self.calls+=1
        # This is the only API for reading a draft token or its gap.
        return self.p['ids'][i],self.p['gaps'][i]

def propose(kind,method,minimum,limit,seen,draft,good,debt,c):
    # Returns one linear chain. No speculative branch shares hidden state.
    if limit==0:return []
    if kind in ('only','skip','short') and debt<=4:
        c['lookups']+=1
        guess=seen.copy([],limit,minimum,method)
        if kind=='only' or len(guess)==limit or (kind=='short' and guess):
            return guess
    g=[]
    while len(g)<limit:
        t,gap=draft.next()
        g.append(t)
        if t==S.END or len(g)==limit: break
        extend=gap>=(3 if good or len(g)>1 else 5)
        if kind=='agree' and len(g)==1:
            # The observed suffix predicts this same first token.
            c['lookups']+=1
            copy=seen.copy([],limit,minimum,method)
            if len(copy)==limit and copy[0]==t:
                return copy
        if not extend: break
        if (kind in ('tail','partial') and len(g)==1) or (kind=='last' and len(g)==2):
            # Match ending in proposed tokens against confirmed data only.
            c['lookups']+=1
            remaining=limit-len(g)
            more=seen.copy(g,remaining,minimum,method)
            if len(more)==remaining or (kind=='partial' and more):
                return g+more
    return g

def replay(row,strategy,prompt=True):
    kind,method,minimum=strategy
    seen=Seen()
    if prompt:
        for t in prompts[row['question']]:seen.add(t)
    out=row['tokens']
    truth=out+([row['eog']] if 'eog' in row else [])
    pos=0; debt=0; recent=[]; confirmed=0
    c=C(intervals=len(out)-1)
    while pos<len(row['probes']):
        # 'pos' is x, already sampled, before x's first verification.
        while confirmed<=pos:
            seen.add(truth[confirmed]); confirmed+=1
        draft=Draft(row['probes'][pos])
        limit=min(3,S.LIMIT-pos-2)
        guesses=propose(kind,method,minimum,limit,seen,draft,sum(recent)>=13,debt,c)
        if S.END in guesses:
            guesses=guesses[:guesses.index(S.END)+1]
        assert 0<=draft.calls<=len(guesses)<=limit
        suffix=len(guesses)-draft.calls
        c[1+len(guesses)]+=1
        c['target']+=1
        c['draft']+=draft.calls
        c['copy']+=suffix
        c['skip']+=int(draft.calls==0 and suffix>0)
        c['modified']+=int(suffix>0)
        if draft.calls:
            # One graph for prior accepted tokens (and any skipped x)
            # plus x; its only vocabulary projection is the current x.
            c['replay']+=debt
            c['batchmax']=max(c['batchmax'],debt+1)
            assert debt+1<=9
            debt=0
        elif kind!='only':
            c['tailRoot']+=int(not suffix)
            debt+=1 # x skipped by lookup also needs a real-state row
        # Consult truth beyond x only now, after committing and charging guesses.
        keep=0
        while keep<len(guesses) and pos+1+keep<len(truth) and guesses[keep]==truth[pos+1+keep]:
            keep+=1
        c['hit']+=keep
        c['copyhit']+=max(0,keep-draft.calls)
        if draft.calls:recent=recent[-15:]+[int(keep>0)]
        assert S.END not in guesses[:-1]
        end=keep>0 and guesses[keep-1]==S.END
        c['endhit']+=end
        if kind!='only':debt+=keep-int(end)
        pos+=1+keep
    assert pos==len(row['probes'])+c['endhit']
    if kind!='only':assert c['skip']+c['hit']-c['endhit']+c['tailRoot']==c['replay']+debt
    return c

def schedule():
    yield ('lift','none',0)
    for method,thresholds in [('suffix',(3,5)),('pairs',(3,)),('bigram',(2,))]:
        for kind in ('only','skip','short','agree','tail','partial','last'):
            for threshold in thresholds:
                yield (kind,method,threshold)

def costs(profiles,suite,runs,pooled=True):
    # Use graph width ratios from independent profiles. Scale by the observed
    # aggregate verify latency of the lift baseline in this workload.
    times={}
    for w in range(1,5):
        buckets=profiles[suite].get(w,[])
        if pooled or not buckets:buckets=sum((p.get(w,[]) for p in profiles.values()),[])
        times[w]=statistics.mean(map(sum,buckets))/1e3
    scale=sum(r['verifySeconds']*1000 for r in runs)/sum(times[i+1]*n for r in runs for i,n in enumerate(r['verifiedBatches']))
    return {w:t*scale for w,t in times.items()}

def quote(actual,runs,w,c0,c,replay_ms,overhead=.005):
    # Charge debt on top of the estimated cost of a single logit-producing
    # call. Calibrate against the total measured lift, no future token IDs.
    pure=(sum(r['draftSeconds']*1000 for r in runs)-replay_ms*c0['replay'])/c0['draft']
    assert pure>0
    gain=sum(w[i]*(c0[i]-c[i]) for i in w)+pure*(c0['draft']-c['draft'])+replay_ms*(c0['replay']-c['replay'])-overhead*c['lookups']
    return actual/(actual-gain)-1

def main():
    profiles,suites=inputs()
    plan=list(schedule())
    for suite,(rows,runs) in suites.items():
        w=costs(profiles,suite,runs)
        local=costs(profiles,suite,runs,False)
        def sim(strategy,prompt=True):
            seq=[replay(row,strategy,prompt) for row in rows]
            c=sum(seq,C()); c['batchmax']=max(s['batchmax'] for s in seq)
            return c
        b=sim(plan[0])
        actual=sum(r['decodeSeconds']*1e3 for r in runs)
        print(suite,'lift actual rows:',[sum(r['verifiedBatches'][i] for r in runs) for i in range(4)],'drafts:',sum(r['draftCalls'] for r in runs),'t/s:',round(1e3*b['intervals']/actual,2))
        print('Cost ms by width:',[round(v,3) for v in w.values()])
        measured=sum(r['draftSeconds'] for r in runs)*1e3
        unit=(measured-.6*b['replay'])/b['draft']
        extra=sum((i-2)*b[i]for i in (3,4))
        print('With .6ms debt, pure call %.3fms, removing %d serial continuations at unchanged row widths: %+.2f%%' % (unit,extra,100*(actual/(actual-extra*unit)-1)))
        print('Eliminating entire draft phase, unchanged verification: %+.2f%%' % (100*(actual/(actual-measured)-1)))
        print('kind method threshold | widths | drafts/replayed | affected, copied hits | delta vs lift (0/.6/1.2 ms replay), local width .6, no prompt .6')
        for strategy in plan:
            c=sim(strategy)
            gains=[quote(actual,runs,w,b,c,x) for x in (0,.6,1.2)]
            gains+=[quote(actual,runs,local,b,c,.6),quote(actual,runs,w,b,sim(strategy,False),.6)]
            print(f"{'/'.join(map(str,strategy)):17} {'/'.join(str(c[i]) for i in w):13} {c['draft']:3}/{c['replay']:3} {c['modified']:3} {c['copyhit']:3}/{c['copy']:<3}",' '.join(f'{g:+7.2%}'for g in gains))
if __name__=='__main__':main()
