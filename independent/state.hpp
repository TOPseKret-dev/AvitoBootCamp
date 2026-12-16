// Timeline and sparse indices. Index 0 is reserved internally, all external IDs are signed.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>
using namespace std;
constexpr int day=86400, hour=3600;
using Key=uint64_t;
Key key(int a,int b){ return (Key(uint32_t(a))<<32)|uint32_t(b); }
struct Geo {
    int cat,region,loc;
    Key group() const {return key(cat,region);}
};
struct Event {int t,user,item,kind; Geo geo;};
struct Catalog {int item; Geo geo;};
struct Request {int user,item,t;};

template<class Row> span<const Row> mapped(const char *name){
    int fd=open(name,O_RDONLY);
    struct stat st{};
    if(fd<0 || fstat(fd,&st) || st.st_size%sizeof(Row)) throw runtime_error(name);
    auto p=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(p==MAP_FAILED) throw runtime_error(name);
    madvise(p,st.st_size,MADV_SEQUENTIAL);
    return {static_cast<const Row*>(p),size_t(st.st_size)/sizeof(Row)};
}

// Fixed-capacity linear probing avoids per-edge heap allocations.
struct Index {
    vector<int> slots;
    explicit Index(int bits): slots(1u<<bits){}
    template<class Check> int& find(Key k, Check match){
        k^=k>>30; k*=0xbf58476d1ce4e5b9ULL;
        k^=k>>27; k*=0x94d049bb133111ebULL;
        unsigned j=(k^(k>>31))&(slots.size()-1);
        while(slots[j] && !match(slots[j])) j=(j+1)&(slots.size()-1);
        return slots[j];
    }
};

struct Item {
    int raw=0;
    Geo geo{};
    int head=0,n=0,save=0,msg=0,first=0,last=0,last_m=0;
    bool active=true;
};
struct Buyer {int raw,head=0,n=0,gap=-1;};
struct Edge {
    int u,i,prev,next,audience; // doubly linked buyer list, singly linked audience
    int first,last,view=-1,fav=-1,msg=-1,nv=0;
    int before=-1,after=-1,maxgap=-1,repeat=-1;
    int strength() const {return msg>=0?4:fav>=0?2:1;}
};
struct Query {
    int u,anchor,t;
    vector<int> targets;
};
struct State {
    vector<Buyer> buyers{{0}};
    vector<Item> items{{}};
    vector<Edge> edges{{}};
    Index users{22}, ids{24}, pairs{27};
    int T=0;
    State(){ buyers.reserve(2500000); items.reserve(11000000); edges.reserve(90000000); }
    int& user(int raw){return users.find(raw,[&](int u){return buyers[u].raw==raw;});}
    int& item(int raw){return ids.find(raw,[&](int i){return items[i].raw==raw;});}
    int& pair_id(int u,int i){
        return pairs.find(key(u,i),[&](int j){return edges[j].u==u && edges[j].i==i;});
    }
    void observe(const Event &x){
        int &u=user(x.user), &i=item(x.item);
        if(!u){u=buyers.size();buyers.push_back({x.user});}
        if(!i){i=items.size();items.push_back({x.item}); items[i].first=x.t;}
        auto &a=items[i]; auto &b=buyers[u];
        if(b.head && edges[b.head].last<x.t){
            int prev=edges[b.head].last; b.gap=x.t-prev;
            for(int k=b.head;k && edges[k].last==prev;k=edges[k].next){
                auto &s=edges[k];
                if(s.view==prev){s.after=b.gap;if(b.gap<=1800)s.maxgap=max(s.maxgap,b.gap);}
            }
        }
        a.geo=x.geo; a.last=x.t;
        int &j=pair_id(u,i);
        if(!j){
            j=edges.size();
            edges.push_back({u,i,0,0,a.head,x.t,x.t});
            ++a.n; ++b.n; a.head=j;
        }
        auto &p=edges[j];
        if(b.head!=j){
            if(p.prev) edges[p.prev].next=p.next;
            if(p.next) edges[p.next].prev=p.prev;
            if(b.head) edges[b.head].prev=j;
            p.prev=0; p.next=b.head; b.head=j;
        }
        p.last=x.t;
        if(x.kind==1 && p.view!=x.t){++p.nv;p.before=b.gap;p.after=-1; if(p.view>=0)p.repeat=x.t-p.view; p.view=x.t;}
        if(x.kind==2){a.save+=p.fav<0;p.fav=x.t;}
        if(x.kind==4){a.msg+=p.msg<0;a.last_m=x.t;p.msg=x.t;}
    }
    // The final catalog is opened only after the last historical evaluation.
    vector<Query> test(){
        for(auto &x:items) x.active=false;
        for(auto &r:mapped<Catalog>("catalog")){
            int i=item(r.item);
            if(i){items[i].active=true;items[i].geo=r.geo;}
        }
        vector<Query> q;
        for(auto &r:mapped<Request>("queries")){
            int u=user(r.user),i=item(r.item);
            assert(u && i && items[i].active && edges[pair_id(u,i)].view==r.t);
            q.push_back({u,i,r.t,{}});
        }
        return q;
    }
    vector<Query> historical(span<const Event> window,span<const Event> future,ostream& labels){
        map<tuple<int,int,int>,int> anchors;
        vector<Query> q;
        for(auto &x:window){
            if(x.kind!=1) continue;
            int i=item(x.item),u=user(x.user);
            auto &g=items[i].geo;
            if(g.region==INT_MIN) continue;
            // (buyer, microcategory, region), latest view, lower signed ID on ties.
            auto &pos=anchors[{u,g.cat,g.region}];
            if(!pos){pos=q.size()+1;q.push_back({u,i,x.t,{}});}
            else if(x.t>q[pos-1].t) q[pos-1]={u,i,x.t,{}};
        }
        unordered_multimap<int,int> by_user;
        for(int j=0;j<int(q.size());++j) by_user.emplace(q[j].u,j);
        int cold=0;
        for(auto &x:future){
            if(x.kind!=4) continue;
            int u=user(x.user),i=item(x.item);
            if(!u) continue;
            auto [lo,hi]=by_user.equal_range(u);
            for(;lo!=hi;++lo){
                auto &r=q[lo->second];
                auto group=items[r.anchor].geo.group();
                if(!i){cold+=x.geo.group()==group;continue;}
                if(i==r.anchor || group!=items[i].geo.group()) continue;
                int p=pair_id(u,i);
                if((p && edges[p].msg>=0) || count(r.targets.begin(),r.targets.end(),i)) continue;
                r.targets.push_back(i);
            }
        }
        cerr<<"requests "<<q.size()<<" extra cold message events "<<cold<<endl;
        erase_if(q,[](auto& r){return r.targets.empty();});
        labels<<"qid,user,anchor,item,seen,age,degree,person_items,anchor_age\n";
        int id=0;
        for(auto &r:q){
            ++id;
            for(int i:r.targets)
                labels<<id<<','<<buyers[r.u].raw<<','<<items[r.anchor].raw<<','<<items[i].raw
                      <<','<<(pair_id(r.u,i)>0)<<','<<T-items[i].first<<','<<items[i].n
                      <<','<<buyers[r.u].n<<','<<T-r.t<<'\n';
        }
        return q;
    }
};
