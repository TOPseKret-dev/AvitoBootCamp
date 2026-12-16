#pragma once
#include "state.hpp"

// Four most informative *different* seeds. Keep explicit, interpretable
// candidate-to-history links rather than snapshot-dependent latent axes.
constexpr int K=4, P=12;
struct Summary {
    float intra=0, interstate=0, intercat=0, near=0, sameplace=0;
    float by_contact=0, by_save=0, by_view=0, prior=0, from_new=0;
    float first=0, early=0, focus=0, auth=0, weighted_degree=0;
    int peers=0, reacted=0, n60=0,n300=0,n3600=0,later=0;
    int min_first=INT_MAX,min_relative=INT_MAX,min_self=INT_MAX;
    int min_age=INT_MAX,min_contact=INT_MAX;
    array<float,48> coherence{};
    array<int,48> gap{};
    array<int,48> response{};
    array<int,48> attention{};
    void path(const Edge& x,const Edge& y,const Edge& other,const vector<Item>& a,
              int k,int T,int gap_s,float kernel,int degree){
        const auto &src=a[x.i], &dst=a[y.i];
        int dt=abs(gap_s);
        int time_to_first=abs(y.first-other.first);
        float sync=1.f/sqrtf(1+time_to_first/60.f);
        if(src.geo.group()==dst.geo.group()) intra+=kernel;
        else if(src.geo.cat==dst.geo.cat) interstate+=kernel;
        else intercat+=kernel;
        near+=kernel*(x.last>=T-3600);
        sameplace+=kernel*(src.geo.loc==dst.geo.loc);
        if(x.msg>=0) by_contact+=kernel;
        else if(x.fav>=0) by_save+=kernel;
        else by_view+=kernel;
        prior+=kernel*(x.first<T-day);
        from_new+=kernel*(x.first-src.first<day);
        first+=sync;
        early+=kernel*(y.first-dst.first<day);
        focus+=kernel/sqrtf(degree+5);
        auth+=kernel*(other.strength()>1);
        weighted_degree+=kernel*degree;
        ++peers; reacted+=y.strength()>1;
        n60+=dt<=60; n300+=dt<=300; n3600+=dt<=3600;
        later+=y.first>other.first;
        min_first=min(min_first,time_to_first);
        min_relative=min(min_relative,abs((T-x.last)-gap_s));
        min_self=min(min_self,T-x.last);min_age=min(min_age,T-y.last);
        if(x.strength()>1)min_contact=min(min_contact,dt);
        if(!attention[k] || abs(gap[k])>dt) gap[k]=gap_s;
        ++attention[k]; response[k]+=y.strength()>1;
        coherence[k]+=kernel+sync*.03f;
    }
};

struct QueryTrace {
    vector<int> seeds;
    unordered_map<int,Summary> links;
    double walk=0;
};
inline thread_local QueryTrace trace;
