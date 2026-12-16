#include "paths.hpp"

const string schema =
    "user_n user_saves user_msgs delayed via_save mean_dwell user_age fresh_ratio "
    "group_n group_saves group_msgs group_views last_msg last_save recent nloc other "
    "anchor_age anchor_n anchor_saved anchor_msg anchor_dwell seed_n "
    "same_loc local_n local_f local_m local_recent local_age "
    "degree item_saved item_msg item_age idle message_idle conversion save_ratio "
    "h h6 d w new_m new_f burst hot rate intensity pop_rank city_rank "
    "pos saved_pos views since_view since_save first last span save_gap revisit "
    "before dwell dwell_max rel_dwell repeat anchor_gap since_msg "
    "people saves contacts overlap distinct_seeds common mass best similarity close forward "
    "external match weighted paired committed recent_mass from_anchor aligned distance "
    "penetration share norm_close norm_match norm_mass graph graph_rank";

struct Row {
    int qid,raw,target;
    float values[93];
};
int age(int t,int x){return x>=0?t-x:-1;}
vector<Row> retrieve(const Retrieval &index,const Query &r,int qid,bool local){
    auto &[s,a,e,b,T,trend,pools]=index;
    auto g=a[r.anchor].geo;
    const auto &list=pools.at(g.group());
    unordered_map<int,Candidate> pool;
    vector<int> seeds;
    unordered_map<int,Locality> locs;
    int n=0,nf=0,nm=0,nv=0,save=0,msg=0,ts=-1,tm=-1,late=0,fs=0;
    int in_hour=0,elsewhere=0,fresh=0,observed=0;
    double wait=0;
    const Edge &anchor=e[s.pair_id(r.u,r.anchor)];
    seeds.push_back(s.pair_id(r.u,r.anchor));
    // Buyer edges are ordered by the last observed action. Keep a guaranteed local budget.
    vector<int> outside;
    for(int j=b[r.u].head;j;j=e[j].next){
        const auto &p=e[j];
        const auto &x=a[p.i];
        save+=p.fav>=0;msg+=p.msg>=0;
        late+=p.msg>p.first+hour;fs+=p.fav>=0 && p.msg>p.fav;
        fresh+=p.first-x.first<day;
        if(p.after>0 && p.after<=300){wait+=p.after;observed++;}
        if(x.geo.group()!=g.group()){
            if(p.last>=r.t-hour && x.geo.cat==g.cat) ++elsewhere;
            if(!local && outside.size()<24 && p.last>=T-3*day) outside.push_back(j);
            continue;
        }
        if(p.i!=r.anchor && seeds.size()<24) seeds.push_back(j);
        if(!x.active) continue;
        ++n;nf+=p.fav>=0;nm+=p.msg>=0;nv+=p.nv;
        ts=max(ts,p.fav);tm=max(tm,p.msg);in_hour+=p.last>=r.t-hour;
        auto &l=locs[x.geo.loc];
        ++l.n;l.f+=p.fav>=0;l.m+=p.msg>=0;
        l.latest=max(l.latest,p.last); l.recent+=p.last>=r.t-hour;
        if(p.i==r.anchor || p.msg>=0) continue;
        auto &c=pool.try_emplace(p.i,p.i).first->second;
        c.pair=j;c.pos=n;c.fp=p.fav>=0?nf:0;
    }
    float typical=wait/(observed+1);
    seeds.insert(seeds.end(),outside.begin(),outside.end());
    index.walk(r,seeds,pool);
    int rank=0;
    for(int i:list.region) pool.try_emplace(i,i).first->second.pop=++rank;
    rank=0;
    for(int i:list.city.at(g.loc)) pool.try_emplace(i,i).first->second.city=++rank;
    vector<Candidate*> graph,keep;
    for(auto &[i,c]:pool){
        if(i==r.anchor || e[s.pair_id(r.u,i)].msg>=0) continue;
        auto &v=c.v;
        if(v.people){
            c.graph=(v.close+v.mass*4+v.weighted*.2f)/(sqrtf(5+a[i].n));
            graph.push_back(&c);
        }
        if(c.pair || c.pop || c.city) keep.push_back(&c);
    }
    retain(graph,300,[&](auto x,auto y){
        return x->graph!=y->graph?x->graph>y->graph:a[x->id].raw<a[y->id].raw;
    });
    rank=0;
    for(auto c:graph){
        c->rank=++rank;
        if(!c->pair && !c->pop && !c->city) keep.push_back(c);
    }
    sort(keep.begin(),keep.end(),[&](auto x,auto y){return a[x->id].raw<a[y->id].raw;});
    vector<Row> out;
    out.reserve(keep.size());
    for(auto c:keep){
        int i=c->id;
        auto &x=a[i];auto &p=e[c->pair];auto &v=c->v;
        auto &w=trend[i];auto l=locs.contains(x.geo.loc)?locs.at(x.geo.loc):Locality{};
        float den=sqrtf(x.n+5);
        Row row{qid,x.raw,int(count(r.targets.begin(),r.targets.end(),i)),{}};
        int col=0;
        auto add=[&](auto... values){((row.values[col++]=float(values)),...);};
        add(b[r.u].n,save,msg,late,fs,typical,T-e[b[r.u].head].last,fresh/float(b[r.u].n),
            n,nf,nm,nv,age(T,tm),age(T,ts),in_hour,locs.size(),elsewhere,
            T-r.t,anchor.nv,anchor.fav>=0,anchor.msg>=0,anchor.after,seeds.size(),
            g.loc==x.geo.loc,l.n,l.f,l.m,l.recent,l.n?T-l.latest:-1,
            x.n,x.save,x.msg,T-x.first,T-x.last,x.msg?T-x.last_m:-1,x.msg/(x.n+10.f),x.save/(x.n+10.f),
            w.h,w.h6,w.d,w.w,w.m,w.f,w.h6/(w.w+2.f),w.d/(x.n+2.f),x.n/(1+(T-x.first)/3600.f),
            index.heat(i),c->pop,c->city);
        add(c->pos,c->fp,p.nv,age(T,p.view),age(T,p.fav),c->pair?T-p.first:-1,
            c->pair?T-p.last:-1,p.last-p.first,p.fav>=0?p.fav-p.first:-1,
            p.fav>=0 && p.view>=0?p.view-p.fav:INT_MIN,p.before,p.after,p.maxgap,
            p.after/(typical+1),p.repeat,c->pair?r.t-p.last:-1,tm>=0 && c->pair?p.last-tm:INT_MIN);
        add(v.people,v.saves,v.contacts,v.overlap,v.distinct,v.common,v.mass,v.best,v.similarity,
            v.close,v.forward,v.external,v.match,v.weighted,v.paired,v.committed,v.recent,
            v.from_anchor,v.aligned,v.distance,v.people/(x.n+3.f),v.contacts/(x.msg+2.f),
            v.close/den,v.match/den,v.mass/den,c->graph,c->rank);
        assert(col==1+count(schema.begin(),schema.end(),' '));
        assert(col<=int(size(row.values)));
        out.push_back(row);
    }
    return out;
}

int main(int argc,char **argv){
    auto log=mapped<Event>("events");
    State state;
    auto start=omp_get_wtime();
    size_t end=0;
    for(int arg=1;arg<argc;++arg){
        string tag=argv[arg];
        int d=stoi(tag),cut=(28-d)*day;
        assert(d>=0 && cut>=state.T && state.T<28*day);
        state.T=cut;
        while(end<log.size() && log[end].t<cut) state.observe(log[end++]);
        auto lower=[&](int t){return lower_bound(log.begin(),log.end(),t,
            [](auto &x,int t){return x.t<t;})-log.begin();};
        cerr<<tag<<" state "<<state.edges.size()-1<<" elapsed "<<omp_get_wtime()-start<<endl;
        ofstream labels(tag+".labels");
        auto q=d?state.historical(log.subspan(lower(cut-6*hour),end-lower(cut-6*hour)),
                                  log.subspan(end,lower(cut+day)-end),labels):state.test();
        labels.close();
        double init=omp_get_wtime();
        Retrieval index(state,q);
        double begin=omp_get_wtime();
        ofstream f(tag+".bin",ios::binary);
        ofstream(tag+".cols")<<schema<<endl;
        long long total=0;
        vector<double> latency(q.size());
        // Ordered writes avoid thread-dependent row order and unbounded buffering.
        #pragma omp parallel for ordered schedule(dynamic,4)
        for(int k=0;k<int(q.size());++k){
            double t=omp_get_wtime();
            auto rows=retrieve(index,q[k],k+1,tag.ends_with("local"));
            latency[k]=omp_get_wtime()-t;
            #pragma omp ordered
            {
                f.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(Row));
                total+=rows.size();
            }
        }
        f.close();
        assert(f.good());
        sort(latency.begin(),latency.end());
        cerr<<tag<<" queries "<<q.size()<<" candidates "<<total<<" index "<<begin-init
            <<" retrieval "<<omp_get_wtime()-begin<<" latency_ms";
        for(double p:{.5,.95,.99}) cerr<<" "<<1000*latency.at(size_t(q.size()*p));
        cerr<<" elapsed "<<omp_get_wtime()-start<<endl;
    }
}
