// Enclose the radial degree of a quadratic majorant. Input gives a monotone step function.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
using namespace std;
constexpr int count_u=65536, count_m=128;
constexpr double pi=3.14159265358979323846, pad=1e-12;
const double x=.000555*180*16/(4*pi), q=2*x;
vector<double> J(count_u), S(count_u), roots[384];
int index_of(double u) {return clamp(int(floor(count_u*u)),0,count_u-1);}
double power192(double j) {
    double a=j*j; a*=a; a*=a; a*=a; a*=a; a*=a;
    return (a*a)*a;
}
double cosine(double t) {
    // The next omitted term is at most pi^44/44! < 1e-31.
    double sum=1,term=1;
    for(int k=1;k<=21;k++) {term *= -t*t/(2*k*(2*k-1)); sum+=term;}
    return sum;
}
double inverse_root(double v) {
    int e;
    double m=frexp(v,&e);
    int i=clamp(int((m-.5)*(count_m*2)),0,count_m-1);
    assert(e>=0 && e<384);
    return roots[e][i];
}
double min_square(double lo,double hi) {
    return (lo<=0 && hi>=0)? 0 : min(lo*lo,hi*hi);
}
double max_square(double lo,double hi) {return max(lo*lo,hi*hi);}
double cell(double ra,double rb,int nt,int ny) {
    int a=index_of(rb*rb+pad);
    double s0=S[a],j0=J[a],total=0,clo=1;
    for(int k=0;k<nt;k++) {
        double chi=clo;
        clo=cosine(pi*(k+1)/nt);
        double zlo=min(ra*(clo-pad),rb*(clo-pad))-pad;
        double zhi=max(ra*(chi+pad),rb*(chi+pad))+pad;
        double ub=ra*ra+q*q+2*q*zlo-pad;
        if(ub>1) continue;
        double s1=S[index_of(ub)];
        double cmin=max(min_square(zlo,zhi),min_square(zlo+q,zhi+q))-pad;
        double cmax=max(max_square(zlo,zhi),max_square(zlo+q,zhi+q))+pad;
        double ymax=sqrt(max(0.,1-cmin))+pad;
        double ysqmin=max(0.,1-cmax)-pad;
        double u2=min_square(zlo,zhi)-pad;
        double u3=min_square(zlo+q,zhi+q)-pad;
        double accum=0;
        for(int l=0;l<ny;l++) {
            double y2=ysqmin*(double(l)/ny)*(double(l)/ny);
            double s2=S[index_of(u2+y2)], s3=S[index_of(u3+y2)];
            double incident=s0*(s1+s2+s3);
            double den=incident+s1*(s2+s3)+s2*s3;
            accum+=inverse_root(den/6)*(incident/den);
        }
        total+=ymax*accum/ny;
    }
    double clear=8*(1-x)*(1-x)*(2+x)/3;
    return 4*pi/(clear*j0)*total/nt*(1+2e-9)+pad;
}
int main(int argc,char**argv) {
    double target=argc>1?stod(argv[1]):1.008;
    for(int i=0;i<count_u;i++) {
        long long v;cin>>v;assert(cin && v>=500000000000LL && v<=1000000000000LL);
        J[i]=v*1e-12;assert(!i || J[i]<=J[i-1]);
        S[i]=1/power192(J[i]);
    }
    for(int e=0;e<384;e++) {
        roots[e].resize(count_m);
        for(int i=0;i<count_m;i++) {
            double m=.5+double(i)/(count_m*2);
            double v=ldexp(m,e);
            double a=pow(v,-1./384)*(1+1e-12);
            // Squaring checks the use of pow in every table entry.
            double t=power192(a);
            assert((t*t)*v>1+1e-11);
            roots[e][i]=a;
        }
    }
    vector<pair<double,double>> pending;
    for(int k=0;k<128;k++)pending.push_back({k/128.,(k+1)/128.});
    double worst=0;long long leaves=0;
    while(!pending.empty()) {
        auto [a,b]=pending.back();pending.pop_back();
        double width=b-a, upper=0;
        int nt=width>1./1024?384:768,ny=width>1./1024?128:256;
        upper=cell(a,b,nt,ny);
        if(upper>target && width<=1./4096)upper=cell(a,b,2048,768);
        if(upper>target && width<=1./32768)upper=cell(a,b,8192,2048);
        if(upper<=target || width<=1./65536) {
            worst=max(worst,upper);
            leaves++;
            if(upper>target){cerr<<"uncovered "<<a<<" "<<b<<" "<<upper<<"\n";return 2;}
        } else {
            double m=(a+b)/2;pending.push_back({a,m});pending.push_back({m,b});
        }
    }
    cout<<setprecision(16)<<"{\"upper\": "<<worst<<", \"radial_cells\": "<<leaves
        <<", \"target\": "<<target<<"}\n";
}
