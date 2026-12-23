// Hamiltonian flight on a continuous triangular interpolant in physical q.
// Each rectangle is split along the lower-left to upper-right diagonal.
#include <algorithm>
#include <cmath>
#include <limits>

static double exit_time(double d, double v, double a) {
    // First descending zero of d + v*t + a*t*t/2. Ignore tangencies.
    const double inf = std::numeric_limits<double>::infinity();
    d = std::max(0., d);
    if (v >= 0 && a >= 0) return inf;
    double disc = v*v - 2*a*d;
    if (disc <= 0) return inf;
    double root = std::sqrt(disc);
    return v < 0 ? 2*d/(root-v) : -(root+v)/a;
}

extern "C" int fly(int n, int nx, int ny, const double* X, const double* Y,
                   const double* V, double* Q, double* P, const double* duration,
                   int* pieces) {
    for (int k=0; k<n; ++k) {
        double x=Q[2*k], y=Q[2*k+1], vx=P[2*k], vy=P[2*k+1], rem=duration[k];
        int i=int(std::upper_bound(X,X+nx,x)-X)-1;
        int j=int(std::upper_bound(Y,Y+ny,y)-Y)-1;
        bool lower=false;
        int count=0;
        do {
            if (i<0 || i>=nx-1 || j<0 || j>=ny-1) return 1;
            if (++count>500000) return 2;
            double dx=X[i+1]-X[i], dy=Y[j+1]-Y[j];
            double s=(x-X[i])/dx, t=(y-Y[j])/dy;
            if (count==1) lower=s>=t;
            if (std::min({s,1-s,t,1-t,lower?s-t:t-s}) < -1e-7) return 3;
            const double* p=V+i*ny+j;
            double ax=lower ? (p[0]-p[ny])/dx : (p[1]-p[ny+1])/dx;
            double ay=lower ? (p[ny]-p[ny+1])/dy : (p[0]-p[1])/dy;
            double sign=lower?1.:-1.;
            double tx=exit_time(lower?1-s:s,-sign*vx/dx,-sign*ax/dx);
            double ty=exit_time(lower?t:1-t, sign*vy/dy, sign*ay/dy);
            double td=exit_time(sign*(s-t),sign*(vx/dx-vy/dy),sign*(ax/dx-ay/dy));
            double dt=std::min({tx,ty,td,rem});
            x+=dt*(vx+.5*dt*ax); y+=dt*(vy+.5*dt*ay);
            vx+=dt*ax; vy+=dt*ay;
            if (dt==rem) break;
            rem-=dt;
            if (dt==tx) i+=lower?1:-1;
            else if (dt==ty) j+=lower?-1:1;
            lower=!lower;
        } while (rem>0);
        if (!std::isfinite(x+y+vx+vy)) return 4;
        Q[2*k]=x; Q[2*k+1]=y; P[2*k]=vx; P[2*k+1]=vy;
        pieces[k]=count;
    }
    return 0;
}
