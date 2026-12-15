import math, json
import numpy as np

# ---------------- Process data (ASSUMED where brief is silent) ----------------
Th_in, Th_out, Tc_in, Tc_out = 120.0, 60.0, 20.0, 30.0
Th_m, Tc_m = (Th_in+Th_out)/2, (Tc_in+Tc_out)/2

# Hot oil (light mineral process oil, ~ISO VG 22), props at 90 C (indicative)
oil = dict(rho=840.0, cp=2200.0, k=0.130)
def mu_oil(T):            # log-linear fit: 9.0 mPa.s @60C ... 2.7 mPa.s @120C
    return 9.0e-3*math.exp(-0.0201*(T-60.0))
# Water at 30 C
wat = dict(rho=996.0, cp=4178.0, k=0.615, mu=8.0e-4)
wat['Pr'] = wat['cp']*wat['mu']/wat['k']
oil['mu'] = mu_oil(Th_m); oil['Pr'] = oil['cp']*oil['mu']/oil['k']

# Tubes
do, di = 0.01905, 0.01483        # 3/4 in, BWG14
kw = 50.0
Pt = 1.25*do
Rf_o, Rf_i = 2.0e-4, 2.5e-4      # oil (shell), water (tube) m2K/W
g = 9.81

def layout(Ds, clearance=0.035):
    Rotl = (Ds-clearance)/2.0
    pts=[]
    dy = Pt*math.sqrt(3)/2
    nrow = int(Rotl/dy)+1
    for j in range(-nrow, nrow+1):
        y=j*dy
        off = 0.0 if j%2==0 else Pt/2
        for i in range(-int(Rotl/Pt)-2, int(Rotl/Pt)+3):
            x=i*Pt+off
            if math.hypot(x,y) <= Rotl - do/2:
                pts.append((x,y))
    return pts

def tube_side(N, L, mh_c):
    A_f = N*math.pi/4*di**2
    G = mh_c/A_f; v = G/wat['rho']
    Re = wat['rho']*v*di/wat['mu']
    if Re>=3000:
        f = (0.79*math.log(Re)-1.64)**-2
        Nu = (f/8)*(Re-1000)*wat['Pr']/(1+12.7*math.sqrt(f/8)*(wat['Pr']**(2/3)-1))
    elif Re<2300:
        f = 64/Re; Nu=3.66
    else:
        f = 0.04; Nu=10.0
    h = Nu*wat['k']/di
    dP = f*(L/di)*wat['rho']*v**2/2 + 1.5*wat['rho']*v**2/2   # friction + inlet/outlet losses
    return dict(v=v, Re=Re, f=f, Nu=Nu, h=h, dP=dP, Af=A_f)

def shell_side(Ds, B, mh_h, L, Twall):
    Cp_ = Pt-do
    a_s = Ds*Cp_*B/Pt
    G = mh_h/a_s
    De = 1.10/do*(Pt**2-0.917*do**2)
    Re = G*De/oil['mu']
    mu_w = mu_oil(Twall)
    phi = (oil['mu']/mu_w)**0.14
    Nu = 0.36*Re**0.55*oil['Pr']**(1/3)*phi
    h = Nu*oil['k']/De
    f = math.exp(0.576-0.19*math.log(Re))
    Nb = max(int(L/B+1e-9)-1,1)
    dP = f*G**2*Ds*(Nb+1)/(2*oil['rho']*De*phi)
    return dict(a_s=a_s,G=G,De=De,Re=Re,Nu=Nu,h=h,f=f,Nb=Nb,dP=dP,phi=phi,mu_w=mu_w,u=G/oil['rho'])

def thermal(mh_h, N, L, Ds, B):
    Q = mh_h*oil['cp']*(Th_in-Th_out)
    mc = Q/(wat['cp']*(Tc_out-Tc_in))
    dT1, dT2 = Th_in-Tc_out, Th_out-Tc_in
    LMTD = (dT1-dT2)/math.log(dT1/dT2)
    F = 1.0
    ts = tube_side(N,L,mc)
    Tw = 50.0
    for _ in range(30):
        ss = shell_side(Ds,B,mh_h,L,Tw)
        hi, ho = ts['h'], ss['h']
        Rw = do*math.log(do/di)/(2*kw)
        invUo = 1/ho + Rf_o + Rw + Rf_i*do/di + do/(di*hi)
        Uo = 1/invUo
        # wall temp on oil side: Tw = Th_m - (Th_m-Tc_m)*(1/ho)/invUo
        Tw_new = Th_m - (Th_m-Tc_m)*(1/ho)/invUo
        if abs(Tw_new-Tw)<1e-4: break
        Tw = Tw_new
    Areq = Q/(Uo*F*LMTD)
    Aprov = N*math.pi*do*L
    return dict(Q=Q,mc=mc,LMTD=LMTD,F=F,ts=ts,ss=ss,Uo=Uo,invUo=invUo,Rw=Rw,Tw=Tw,
                Areq=Areq,Aprov=Aprov,margin=(Aprov/Areq-1)*100)

if __name__=="__main__":
    for mh in [1.0,1.5,2.0,3.0]:
        print("== m_h",mh)
        for Ds in [0.254,0.305,0.337,0.387,0.438,0.489]:
            pts=layout(Ds); N=len(pts)
            for L in [2.44,3.05,3.66,4.88]:
                B=0.4*Ds
                r=thermal(mh,N,L,Ds,B)
                print(f"Ds={Ds:.3f} N={N:3d} L={L} v={r['ts']['v']:.2f} Ret={r['ts']['Re']:.0f} ht={r['ts']['h']:.0f} hs={r['ss']['h']:.0f} Res={r['ss']['Re']:.0f} U={r['Uo']:.0f} Areq={r['Areq']:.2f} Aprov={r['Aprov']:.2f} mar={r['margin']:.0f}% dPt={r['ts']['dP']/1e3:.2f} dPs={r['ss']['dP']/1e3:.1f}")