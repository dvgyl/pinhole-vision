// Integrate concentric disc pairs on exact, displaced circular caps.
#include <algorithm>
#include <cmath>
#include <vector>
static double cap_angle(double s,double c) {
    const double pi=3.14159265358979323846;
    double z=s/(1+std::abs(c)), add=0.;
    if(z>.41421356){z=(z-1)/(z+1);add=pi/4;}
    double q=1./41.;
    for(int k=19;k>=0;k--)q=1./(2*k+1)-z*z*q;
    const double a=2*(add+z*q);
    return c<0 ? pi-a : a;
}
extern "C" void caps(int n, int N, double Q, const double* radii,
                      const double* re,const double* im, double* out, double* oi) {
    const double pi=3.14159265358979323846;
    for(int i=0;i<n;i++){
        const double r=radii[i],scale=4*r*r/pi;
        std::vector<double> real(N),imag(N),s(N+2);
        double fullr=0,fulli=0;
        for(int j=0;j<n;j++){
            double a=re[i*n+j],b=im[i*n+j];
            if(a==0 && b==0)continue;
            const double v=radii[j],c=(Q*Q+(r-v)*(r+v))/(2*r*Q);
            if(c>=1)continue;
            if(c<=-1){fullr+=a;fulli+=b;continue;}
            double sn=std::sqrt((1-c)*(1+c));
            s[0]=cap_angle(sn,c);s[1]=sn;
            double prev=0,last=sn;
            for(int h=2;h<N+2;h++){
                const double next=2*c*last-prev;s[h]=next/h;prev=last;last=next;
            }
            for(int h=0;h<N;h++){
                const double integ=.5*s[h]-.25*(s[std::abs(h-2)]+s[h+2]);
                real[h]+=a*integ;imag[h]+=b*integ;
            }
        }
        real[0]+=fullr*pi/2;imag[0]+=fulli*pi/2;
        real[2]-=fullr*pi/4;imag[2]-=fulli*pi/4;
        for(int h=0;h<N;h++){out[i*N+h]=scale*real[h];oi[i*N+h]=scale*imag[h];}
    }
}
