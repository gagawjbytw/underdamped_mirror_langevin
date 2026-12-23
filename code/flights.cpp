// Additive potentials on a rectangular grid: simplicial interpolation is
// the sum of the linear interpolants. Faces with unchanged force can be skipped.
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>

static inline double root(double d, double v, double a) {
    if (v >= 0 && a >= 0) return INFINITY;
    double disc=v*v-2*a*d;
    if (disc<=0.) return INFINITY;
    return v<0 ? 2*d/(std::sqrt(disc)-v) : -(v+std::sqrt(disc))/a;
}
// Coordinates z=q/s, time measured in s. Knots at j*dx for all j.
static inline int advance(double &z, double &v, double t, double dx, const double *force,int m){
    int j=(int)std::floor(z/dx), n=0;
    while (t>0) {
        if (++n>100000 || j < -m || j>=m) return -1;
        const double a=force[j+m], l=j*dx, r=(j+1)*dx;
        const double tl=root(std::max(0.,z-l),v,a), tr=root(std::max(0.,r-z),-v,-a);
        const double dt=std::min(t,std::min(tl,tr));
        z+=dt*(v+.5*dt*a);
        v+=a*dt;
        if (dt==t) break;
        t-=dt;
        if (tl<tr) {z=l; --j;} else {z=r; ++j;}
    }
    return n;
}
extern "C" int freefly(int n, double *z, double *v, const double *dts, double dx, const double *f,int m) {
    for(int i=0;i<n;++i) if(advance(z[i],v[i],dts[i],dx,f,m)<0) return -1;
    return 0;
}
// Row c is a scalar conditional law given the same clock history c for all d
// coordinates. Rows are sorted to stratify the next scalar integration.
extern "C" long long step(int rows,int n,int ticks,double *z,const double *tau,
                           double s, double h,double beta,double dx,const double *f,int m,
                           const uint32_t *net,const uint32_t *shift, const double *normal){
    long long pieces=0;
    const double sigma=std::sqrt(1.-beta*beta);
    for(int c=0;c<rows;++c) {
        double *row=z+size_t(c)*n;
        const uint32_t* sh=shift+size_t(c)*(ticks+1);
        int count=std::min(ticks,(int)std::ceil(tau[c]/h));
        for(int k=0;k<n;++k) {
            const uint32_t *u=net+size_t(k^sh[0])*ticks;
            double q=row[k], v=normal[u[0]^sh[1]];
            for(int j=0;j<count;++j) {
                if(j) v=beta*v+sigma*normal[u[j]^sh[j+1]];
                double dt=std::min(h,tau[c]-j*h)/s;
                int ret=advance(q,v,dt,dx,f,m);
                if(ret<0) return -1;
                pieces+=ret;
            }
            row[k]=q;
        }
        std::sort(row,row+n);
    }
    return pieces;
}
