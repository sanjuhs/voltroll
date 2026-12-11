// FP64 Level 1 channel equations in V, mA, fF, ps. No body effect or
// junction model. Explicit capacitors. One private trajectory per work item.
#ifndef __CUDACC__
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
#define VR_INLINE inline
#define VR_KERNEL __kernel
#define VR_CONST __constant
#define VR_PTR __global
#define VR_VEC (double4)
#define VR_INDEX get_global_id(0)
#define finite4(a) all(isfinite(a))
#define small4(a) all(fabs(a) <= 1.e-10)
#endif

// Returns drain current, derivatives wrt drain, gate, source. Swap D and S
// when in reverse conduction. p=1 for NMOS, -1 for PMOS.
VR_INLINE double4 channel(double d, double g, double s, double p, double beta, double vt) {
    int rev = p*(d-s) < 0.0;
    double v = fabs(d-s);
    double u = fmax(p*(g-(rev ? d : s))-vt, 0.0);
    double w = fmin(u, v);
    double b = beta*(1.0+0.04*v);
    double a = (u-0.5*w)*w;
    double id = p*b*a;
    double gm = b*w;
    double gd = b*(u-w) + 0.04*beta*a;
    if (rev) return VR_VEC(-id, gm+gd, -gm, -gd);
    return VR_VEC(id, gd, gm, -gm-gd);
}

// For each side, residuals for storage and bitline plus nonzero Jacobian.
typedef struct { double f, g, a, b, c, d, e; } Side;
VR_INLINE Side stamp(double q, double qb, double bl, double wl, double drive,
                  double tn, double tp, double ta) {
    double4 inv = channel(q,qb,0.,1.,0.4,tn) + channel(q,qb,1.8,-1.,0.1,tp);
    double4 gate = channel(q,wl,bl,1.,0.3,ta);
    Side y = {inv.x+gate.x, 2.0*(bl-drive)-gate.x,
              inv.y+gate.y, inv.z, gate.w, -gate.y, 2.0-gate.w};
    return y;
}

VR_CONST char ops[13] = "0r-h1r-h0r1r";
VR_KERNEL void transient(VR_PTR const double *thresholds, int steps,
                         VR_PTR double4 *samples, VR_PTR int *iterations, int count) {
    size_t k = VR_INDEX;
    if (k >= (size_t)count) return;
    double t[6];
    for (int i=0; i<6; ++i) t[i] = thresholds[6*k+i];
    double4 x = VR_VEC(1.8,0.,1.8,1.8);
    double4 prev = VR_VEC(0.,0.,0.,0.); // F(x0) at static rails
    double cq=10.0*steps/1000.0, cb=80.0*steps/1000.0;
    double4 coeff = VR_VEC(cq,cq,cb,cb);
    int total = 0;
    for (int cycle=0; cycle<12; ++cycle) {
        char op=ops[cycle];
        for (int j=1; j<=steps; ++j) {
            double ps = (1000.0*j)/steps;
            double drive=1.8*clamp(fmin(ps,950.-ps)/50.,0.,1.);
            double wl=(op=='-' || op=='h') ? 0. :
                         1.8*clamp(fmin(ps-100.,750.-ps)/50.,0.,1.);
            double l=(op=='0' || op=='h') ? 1.8-drive : 1.8;
            double r=op=='1' ? 1.8-drive : 1.8;
            double4 old=x;
            int done=0;
            for (int iter=0; iter<14; ++iter) {
                ++total;
                Side a=stamp(x.x,x.y,x.z,wl,l,t[0],t[1],t[4]);
                Side b=stamp(x.y,x.x,x.w,wl,r,t[2],t[3],t[5]);
                double4 f=VR_VEC(a.f,b.f,a.g,b.g);
                double4 rhs=-(coeff*(x-old)+f+prev);
                if (!finite4(rhs)) break;
                if (small4(rhs)) {
                    prev=f;
                    done=1;
                    break;
                }
                // Eliminate the two bitline increments, solve 2 x 2, recover.
                double il=1./(a.e+cb), ir=1./(b.e+cb);
                double h=a.a+cq-a.c*a.d*il, m=b.a+cq-b.c*b.d*ir;
                double u=rhs.x-a.c*rhs.z*il, v=rhs.y-b.c*rhs.w*ir;
                double det=h*m-a.b*b.b;
                if (!isfinite(det) || fabs(det)<1e-20) break;
                double dx=(u*m-a.b*v)/det, dy=(h*v-b.b*u)/det;
                x=x+VR_VEC(dx,dy,(rhs.z-a.d*dx)*il,(rhs.w-b.d*dy)*ir);
            }
            if (!done) {
                iterations[k]=-(cycle*steps+j);
                return;
            }
            if (j==13*(steps/20)) samples[12*k+cycle]=x;
        }
    }
    iterations[k]=total;
}
