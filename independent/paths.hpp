#pragma once
#include "state.hpp"

struct Trend{
    int h=0,h6=0,d=0,w=0,m=0,f=0;
};
struct Pools {
    vector<int> region;
    unordered_map<int,vector<int>> city;
};
struct Vote {
    int people=0,saves=0,contacts=0,overlap=0,distinct=0,common=0;
    float mass=0,best=0,similarity=0,close=0,forward=0,external=0,match=0;
    float weighted=0,paired=0,committed=0,recent=0,from_anchor=0,aligned=0;
    int distance=INT_MAX;
    array<unsigned char,48> counts{};
};
struct Match {
    int seed,offset;
    float weight;
};
struct Neighbor {
    vector<Match> via;
    float affinity=0;
    int user=0;
};
struct Locality {int n=0,m=0,f=0,latest=0,recent=0;};
struct Candidate {
    int id,pair=0,pop=0,city=0,pos=0,fp=0;
    Vote v;
    float graph=0;
    int rank=0;
    explicit Candidate(int i):id(i){}
};
template<class V,class F> void retain(V& x,int k,F order){
    k=min(int(x.size()),k);
    partial_sort(x.begin(),x.begin()+k,x.end(),order);
    x.resize(k);
}

struct Retrieval {
    State &s;
    const vector<Item>& a=s.items;
    const vector<Edge>& e=s.edges;
    const vector<Buyer>& b=s.buyers;
    int T=s.T;
    vector<Trend> trend;
    unordered_map<Key,Pools> pools;

    float heat(int i) const {
        auto &w=trend[i];
        return 2*w.h+w.h6+w.d+2*w.f+4*w.m+0.12f*w.w+0.35f/(1+(T-a[i].last)/3600.f);
    }
    Retrieval(State &state,const vector<Query>& q):s(state),trend(a.size()){
        for(auto &r:q){
            auto g=a[r.anchor].geo;
            pools[g.group()].city[g.loc];
        }
        for(auto &p:e){
            if(p.last<T-7*day) continue;
            auto &w=trend[p.i];
            ++w.w;
            w.h+=p.last>=T-hour; w.h6+=p.last>=T-6*hour; w.d+=p.last>=T-day;
            w.m+=p.msg>=T-day;w.f+=p.fav>=T-day;
        }
        for(int i=1;i<int(a.size());++i){
            if(!a[i].active || !trend[i].w) continue;
            auto it=pools.find(a[i].geo.group());
            if(it==pools.end()) continue;
            it->second.region.push_back(i);
            auto c=it->second.city.find(a[i].geo.loc);
            if(c!=it->second.city.end()) c->second.push_back(i);
        }
        auto order=[&](int i,int j){
            return heat(i)!=heat(j)?heat(i)>heat(j):a[i].raw<a[j].raw;
        };
        for(auto &[g,p]:pools){
            retain(p.region,150,order);
            for(auto &[loc,x]:p.city) retain(x,80,order);
        }
    }

    // Sparse buyer -> seed -> buyer -> item walks. Seeds can come from other markets.
    // A neighbor has one vote per candidate, even if several paths reach it.
    void walk(const Query& r,const vector<int>& seeds,unordered_map<int,Candidate>& pool) const {
        auto group=a[r.anchor].geo.group();
        unordered_map<int,Neighbor> links;
        for(int k=0;k<int(seeds.size());++k){
            auto &x=e[seeds[k]];
            if(a[x.i].n>2500) continue;
            float w=sqrtf(float(x.strength())/(a[x.i].n+6)/(1+(T-x.last)/float(day)));
            for(int j=a[x.i].head;j;j=e[j].audience){
                auto &y=e[j];
                if(y.u==r.u) continue;
                // Downweight agreement many days apart in a rolling catalog.
                float z=w*sqrtf(y.strength()/(1+abs(y.last-x.last)/float(day)));
                auto &n=links[y.u];
                n.user=y.u;
                n.affinity+=z;
                n.via.push_back({k,y.last,z});
            }
        }
        vector<Neighbor*> shortlist;
        for(auto &[u,n]:links){
            int m=n.via.size();
            n.affinity*=m/((m+2.f)*sqrtf(15+b[u].n));
            shortlist.push_back(&n);
        }
        retain(shortlist,200,[](auto x,auto y){
            return x->affinity!=y->affinity?x->affinity>y->affinity:x->user<y->user;
        });
        for(auto n:shortlist){
            int left=160;
            for(int j=b[n->user].head;j && left--;j=e[j].next){
                auto &y=e[j];
                if(!a[y.i].active || a[y.i].geo.group()!=group || y.i==r.anchor) continue;
                auto &v=pool.try_emplace(y.i,y.i).first->second.v;
                float z=n->affinity*y.strength()/sqrtf(1+(T-y.last)/float(day));
                v.mass+=z;
                v.best=max(v.best,z);
                v.similarity=max(v.similarity,n->affinity);
                ++v.people;
                v.contacts+=y.msg>=0; v.saves+=y.fav>=0;
                v.overlap=max(v.overlap,int(n->via.size()));
                v.recent+=z*(y.last>=T-day);
                for(auto &m:n->via){
                    auto &x=e[seeds[m.seed]];
                    if(x.i==y.i) continue;
                    int gap=y.last-m.offset;
                    float kernel=m.weight*y.strength()/sqrtf(1+abs(gap)/300.f);
                    v.distance=min(v.distance,abs(gap));
                    v.close+=kernel;
                    v.forward+=gap>0?kernel:0;
                    v.from_anchor+=x.i==r.anchor?kernel:0;
                    v.external+=a[x.i].geo.group()!=group?kernel:0;
                    v.committed+=x.strength()>1?kernel:0;
                    v.weighted+=m.weight*y.strength();
                    v.paired=max(v.paired,kernel);
                    v.aligned+=kernel/(1+abs(T-x.last)/600.f);
                    int count=++v.counts[m.seed];
                    v.distinct+=count==1;
                    v.common=max(v.common,count);
                    v.match=max(v.match,count/sqrtf(a[x.i].n+3));
                }
            }
        }
    }
};
