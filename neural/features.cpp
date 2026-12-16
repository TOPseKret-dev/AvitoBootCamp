// Replay frozen retrieval. The label sidecar is attached only after the list is final.
#include "frozen.hpp"
#include <cstring>
#include <sstream>
extern "C" size_t ZSTD_compressBound(size_t);
extern "C" size_t ZSTD_compress(void*,size_t,const void*,size_t,int);
extern "C" unsigned ZSTD_isError(size_t);
const string paths =
    "inside cross_region cross_category near same_place by_contact by_save by_view prior from_new "
    "first_sync early focus auth weighted_degree paths reacted n60 n300 n3600 later "
    "min_first min_relative min_self min_age min_contact response forward_first mean_coherence "
    "mean_degree per_source density recent_fraction saves_fraction contact_fraction "
    "seed_max seed_second concentration entropy support_peak support_anchor anchor_gap_peer";
const string context =
    "fresh_lift day_lift hourly_lift fav_lift msg_lift msg_accel fav_accel exposure "
    "own_fraction own_degree own_save_rate own_contact_rate since_anchor is_home "
    "to_anchor_first to_anchor_last support_ratio freshness_ratio engagement delay_ratio "
    "advanced odds agreement strong agreement_local route_count local_weight "
    "n_pool n_review n_known n_graph n_place n_saved n_committed place_share";
const vector<string> competitors={"graph","close","from_anchor","paired","mass","rate","conversion",
    "save_ratio","degree","new_m","burst","norm_match","first_sync","density","engagement","response"};
const string desc=[](){
    string s=schema+" "+paths+" "+context;
    for(auto &c:competitors) s+=" pct_"+c+" z_"+c+" margin_"+c;
    for(int k=0;k<K;++k)
        for(string c:{"strength","votes","react","gap","age","kind","degree","anchor","local","cat","views","dwell"})
            s+=" link"+to_string(k)+"_"+c;
    return s;
}();
const int D=1+count(desc.begin(),desc.end(),' ');
int col(const string& n){
    string s;istringstream f(desc);
    for(int j=0;f>>s;++j) if(s==n) return j;
    throw runtime_error(n);
}
struct Extra{
    int u=0;
    vector<Row> rows;
    vector<float> x;
    array<double,3> latency;
};
int defined(int x){return x==INT_MAX?-1:x;}
void enrich(const Retrieval &idx,const Query& r,Extra &o){
    auto &[s,a,e,b,T,trend,pools]=idx;
    auto &anchor=a[r.anchor];
    auto &anc=e[s.pair_id(r.u,r.anchor)];
    int n=o.rows.size();
    o.x.resize(n*D);
    o.u=b[r.u].raw;
    static const int pos=col("pos"),graph=col("graph_rank"),pop=col("pop_rank"),city=col("city_rank");
    int nr=0,nk=0,ng=0,np=0,ns=0,nc=0;
    for(auto &v:o.rows){
        auto z=v.values;
        nr+=z[pos]>0 && z[pos]<=10;nk+=z[pos]>0;ng+=z[graph]>0;
        np+=z[23]>0;ns+=z[pos+1]>0;nc+=z[68]>0;
    }
    static const Summary empty{};
    int off=0;
    for(int l=0;l<n;++l){
        auto &v=o.rows[l]; auto z=v.values;
        int i=s.item(v.raw);
        auto &u=a[i];auto &p=e[s.pair_id(r.u,i)];
        auto &w=trend[i];
        auto it=trace.links.find(i);
        const Summary &t=it==trace.links.end()?empty:it->second;
        float *x=o.x.data()+l*D;
        copy(z,z+93,x);
        int j=93;
        auto add=[&](auto... vs){((x[j++]=float(vs)),...);};
        float den=t.intra+t.interstate+t.intercat+.001f;
        float h=0,sum=0,mx=0,sum2=0;
        array<int,K> top{-1,-1,-1,-1};
        for(int k=0;k<int(trace.seeds.size());++k){
            float c=t.coherence[k];
            if(!c) continue;
            sum+=c;sum2+=c*c;h+=c*logf(c);
            mx=max(mx,float(t.attention[k]));
            int a=k;
            for(int b=0;b<K && a>=0;++b)
                if(top[b]<0 || t.coherence[top[b]]<t.coherence[a])swap(top[b],a);
        }
        add(t.intra,t.interstate,t.intercat,t.near,t.sameplace,t.by_contact,t.by_save,t.by_view,t.prior,
            t.from_new,t.first,t.early,t.focus,t.auth,t.weighted_degree,t.peers,t.reacted,t.n60,t.n300,
            t.n3600,t.later,defined(t.min_first),defined(t.min_relative),defined(t.min_self),
            defined(t.min_age),defined(t.min_contact),t.reacted/(3.f+t.peers),t.later/(1.f+t.peers),
            sum/(1+t.peers),t.weighted_degree/den,sum/(3+z[69]),sum/sqrtf(3+u.n),
            t.near/den,t.by_save/den,t.by_contact/den,top[0]<0?0:t.coherence[top[0]],
            top[1]<0?0:t.coherence[top[1]],sum?sum2/(sum*sum):0,sum?logf(sum)-h/sum:0,
            mx,t.attention[0],t.attention[0]?t.gap[0]:INT_MIN);
        int hits=(z[pos]>0)+(z[graph]>0)+(z[pop]>0)+(z[city]>0);
        auto strong=[](float x){return x>0 && x<=12;};
        add(w.h6/(w.d+3.f),w.d/(w.w-w.d+5.f),w.h/(w.h6-w.h+3.f),
            w.f/(w.d+5.f),w.m/(w.d+5.f),w.m/(u.msg+2.f),w.f/(u.save+2.f),
            (T-u.first)/(1.f+u.n),p.nv/(1.f+z[11]),p.nv/(1.f+u.n),z[25]/(z[24]+2),
            z[26]/(z[24]+2),p.u?p.last-r.t:INT_MIN,anchor.geo.loc==u.geo.loc && z[24]>1,
            p.u?p.first-anc.first:INT_MIN,p.u?p.last-anc.last:INT_MIN,
            u.n/(anchor.n+1.f),(T-u.first)/(1.f+T-anchor.first),
            (u.msg*4+u.save+2.f)/(u.n+10.f),p.u?(T-p.last)/(1.f+T-p.first):-1,
            p.u && p.view>p.fav && p.fav>=0,(u.msg+1.f)/(u.n-u.msg+10.f),
            (z[graph]>0)*(z[pop]>0),strong(z[pos])+strong(z[graph])+strong(z[pop])+strong(z[city]),
            (z[city]>0)*(z[graph]>0),hits,z[24]/(1.f+z[8]),n,nr,nk,ng,np,ns,nc,np/float(n));
        off=j;
        j+=3*competitors.size();
        for(int k:top){
            if(k<0){j+=P;continue;}
            auto &l=e[trace.seeds[k]];auto &src=a[l.i];
            add(t.coherence[k],t.attention[k],t.response[k],t.gap[k],T-l.last,l.strength(),src.n,
                k==0,src.geo.group()==u.geo.group(),src.geo.cat==u.geo.cat,l.nv,l.after);
        }
        assert(j==D);
    }
    static const vector<int> ids=[](){vector<int> r;for(auto &s:competitors)r.push_back(col(s));return r;}();
    vector<pair<float,int>> values(n);
    for(int k:ids){
        double m=0,v=0;
        for(int l=0;l<n;++l){
            float a=o.x[l*D+k];values[l]={a,l};
            m+=a;v+=a*a;
        }
        if(!n)break;
        sort(values.begin(),values.end());
        m/=n;float sd=sqrt(max(1e-14,v/n-m*m));
        int rank=0;
        for(int l=0;l<n;++l){
            auto [a,id]=values[l];
            if(l && a!=values[l-1].first)rank=l;
            float *p=o.x.data()+id*D+off;
            p[0]=rank/float(n);p[1]=(a-m)/sd;p[2]=a-values[n>1 && l==n-1?n-2:n-1].first;
        }
        off+=3;
    }
}

void write_block(ofstream& f,vector<Extra> &block,const unordered_map<Key,int>& aux){
    size_t n=0;
    for(auto &o:block)n+=o.rows.size();
    if(!n)return;
    vector<float> data(n*(4+D));
    size_t j=0;
    for(auto &o:block){
        for(size_t l=0;l<o.rows.size();++l,++j){
            auto &r=o.rows[l];
            auto it=aux.find(key(o.u,r.raw));
            int y=it==aux.end()?0:it->second;
            int fields[]={r.qid,r.raw,r.target,y};
            for(int k=0;k<4;++k)memcpy(&data[k*n+j],&fields[k],4);
        }
    }
    // Tile the transpose to bound the write working set.
    #pragma omp parallel for schedule(static)
    for(int k=0;k<D;k+=16){
        size_t j=0;
        for(auto &o:block) for(size_t l=0;l<o.rows.size();++l,++j)
            for(int c=k;c<min(D,k+16);++c)data[(c+4)*n+j]=o.x[l*D+c];
    }
    size_t bytes=data.size()*4;
    vector<char> out(ZSTD_compressBound(bytes));
    size_t z=ZSTD_compress(out.data(),out.size(),data.data(),bytes,1);
    assert(!ZSTD_isError(z));
    f.write((char*)&n,8).write((char*)&z,8).write(out.data(),z);
    if(!f) throw runtime_error("write failed");
}
int main(int argc,char **argv){
    auto log=mapped<Event>("events");
    State s;
    size_t end=0;
    for(int arg=1;arg<argc;++arg){
        double start=omp_get_wtime();
        string tag=argv[arg];int d=stoi(tag),T=(28-d)*day;
        assert(d>=0 && T>s.T);
        s.T=T;
        while(end<log.size() && log[end].t<T)s.observe(log[end++]);
        auto lower=[&](int t){return lower_bound(log.begin(),log.end(),t,
            [](auto &x,int t){return x.t<t;})-log.begin();};
        double history=omp_get_wtime();
        ofstream labels(tag+".labels");
        span<const Event> future=log.subspan(end,lower(T+day)-end);
        auto q=d?s.historical(log.subspan(lower(T-6*hour),end-lower(T-6*hour)),future,labels):s.test();
        labels.close();
        unordered_map<Key,int> aux;
        if(d){
            unordered_set<int> buyers;
            for(auto &r:q)buyers.insert(s.buyers[r.u].raw);
            for(auto &x:future)if(buyers.contains(x.user))
                aux[key(x.user,x.item)]|=x.kind|(x.kind==4 && x.t<T+2*hour?8:0);
        }
        double init=omp_get_wtime();
        Retrieval idx(s,q);
        double begin=omp_get_wtime(),disk=0;
        vector<double> times[4];
        ofstream f(tag+".part",ios::binary);
        ofstream(tag+".cols")<<desc<<endl;
        size_t count=0;
        for(int base=0;base<int(q.size());base+=128){
            int n=min(int(q.size())-base,128);
            vector<Extra> block(n);
            #pragma omp parallel for schedule(dynamic,1)
            for(int j=0;j<n;++j){
                int i=j+base;
                auto &o=block[j];
                double t=omp_get_wtime();
                trace.links.clear();
                o.rows=retrieve(idx,q[i],i+1,false);
                double t1=omp_get_wtime();
                enrich(idx,q[i],o);
                o.latency={trace.walk,t1-t-trace.walk,omp_get_wtime()-t1};
            }
            for(auto &o:block){
                for(int j=0;j<3;++j)times[j].push_back(1e3*o.latency[j]);
                times[3].push_back(1e3*accumulate(o.latency.begin(),o.latency.end(),0.));
                count+=o.rows.size();
            }
            double t=omp_get_wtime();
            write_block(f,block,aux);
            disk+=omp_get_wtime()-t;
        }
        f.close(); assert(f.good());
        if(rename((tag+".part").c_str(),(tag+".z").c_str()))throw runtime_error("rename");
        cerr<<tag<<" queries "<<q.size()<<" rows "<<count<<" history "<<history-start
            <<" labels "<<init-history<<" index "<<begin-init<<" compute "<<omp_get_wtime()-begin-disk
            <<" pack "<<disk<<" total "<<omp_get_wtime()-start<<" ms";
        for(auto &v:times){
            sort(v.begin(),v.end());
            for(double p:{.5,.95,.99})cerr<<" "<<v.at(size_t(v.size()*p));
        }
        cerr<<endl;
    }
}
