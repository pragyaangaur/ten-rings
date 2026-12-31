"""Independent physical-sheet calculation. No production solver imports.

Run from the repository root. The archived tables provide the settings to
replay and the values for comparison. All forces are evaluated on the source.
"""
import csv
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, block_diag, csr_matrix
from scipy.optimize import brentq

R = 6371008.4
M = 5.97217e24
mu = 4*np.pi*1e-7
gm = 6.67430e-11*M
vscale = np.sqrt(2*gm/R)
tscale = R/vscale
escale = M*vscale**2/2
core = (3480000/R, np.inf)
water = (1., 12247.)
sky = (1+110000/R, 10.)
full = (core, water, sky)
cases = dict(core=(core,), ion=(sky,), ocean=(water,), core_ion=(core, sky),
             core_ocean=(core, water), ocean_ion=(water, sky), reference=full,
             ideal=((1, np.inf),), ideal_ion_radius=((sky[0], np.inf),))


def cells(top, bottom, count, conductivity):
    edges = np.linspace(top, bottom, count+1)
    return tuple(((a+b)/(2*R), (a-b)*conductivity) for a,b in zip(edges,edges[1:]))


def parameters(table, row):
    case = row['case']
    loop = case == 'facing'
    n = int(row.get('degree', 64 if loop else 1 if case == 'degree1' else 24))
    layers = cases.get(case, full)
    if table == 'conductance':
        sig = float(row['siemens'])
        layers = ((1., sig),) if case == 'isolated' else (core, water, (sky[0],sig))
    if table == 'radial':
        m = int(row['n'])
        layers = (core,) + cells(R, R-3700, m, 3.31) + (sky,)
        if case == 'mantle':
            layers += cells(R-3700, R-660000, 2*m, .01) + cells(R-660000, 3480000, 2*m, .5)
    return (float(row['field_T']), n, loop, tuple(sorted(layers)),
            float(row.get('x0_R', 2.2 if case == 'late' else 4.)),
            dict(fast=1.5, rest=0.).get(case, 1.), float(row.get('ramp_s',0.)))


@lru_cache(maxsize=20)
def geometry(n, layers):
    r, conduct = np.array(layers).T
    resist = tscale/(R*mu*conduct)
    l = np.arange(1,n+1)[:,None]
    # Green function of the radial vacuum problem, stored in current coordinates.
    i, j = r[:,None], r[None,:]
    L = j/(2*l[:,:,None]+1) * (np.minimum(i,j)/np.maximum(i,j))**l[:,:,None] * np.minimum(1., j/i)
    A = np.linalg.solve(L, np.broadcast_to(-np.diag(resist),L.shape))
    # A regular applied harmonic is proportional to the last column of L.
    injection = (2*l[:,0]+1)*r[-1]**(l[:,0]-1)
    areas = 4*np.pi*l*(l+1)*r**2/(2*l+1)
    far = -4*np.pi*l/(2*l+1)*r**(l+2)
    return r, L, block_diag([csr_matrix(a) for a in A],format='csr'), injection, areas, resist, far


def current_run(B, n, loop, layers, start, speed, ramp, tol=3e-11):
    r,L,A,injection,areas,resist,far = geometry(n,layers)
    count = len(r)
    unit = B*B/mu*R**3
    weight = unit/escale
    ell = np.arange(1,n+1)
    offset, b2 = (np.sqrt(3)/2, .25) if loop else (0.,0.)
    # First states are separation, speed, normalized speed excess, delay,
    # work by the ramp and heat in each individual sheet.
    h = 5 + count

    def field(x):
        d = x-offset
        if not loop:
            coeff = .5*d**(-ell-2.)
            return coeff, -(ell+2)*coeff/d, (ell+1)*(ell+2)*coeff/d
        # Taylor coefficients of the axial field and its separation derivative
        # follow by differentiating the power series for [(d-z)^2+b^2]^(-3/2).
        den = d*d+b2
        a = np.empty(n+1)
        a[0],a[1] = den**(-1.5), 3*d*den**(-2.5)
        for j in range(2,n+1):
            a[j] = ((2*j+1)*d*a[j-1]-(j+1)*a[j-2])/(den*j)
        return a[:-1]/(ell*(ell+1)), -a[1:]/(ell+1), a[1:]

    def gains(t):
        if not ramp or t*tscale >= ramp:
            return 1., 0.
        phase = .5*np.pi*t*tscale/ramp
        return np.sin(phase)**2, np.sin(2*phase)*.5*np.pi*tscale/ramp

    def fun(t, y):
        x,v,w = y[:3]
        k = y[h:].reshape(n,count)
        c,g,leg = field(x)
        a,da = gains(t)
        # Integral of I dl x B_ind around the ring, or its point limit.
        force = a*np.sum(leg[:,None]*far*k)
        out = np.zeros_like(y)
        out[0] = v
        out[1] = weight*force-1/x**2
        if speed:
            vf = np.sqrt(2*((speed**2-1)/start+1/x))
            out[2] = force-w/(vf*x*x)
            out[3] = w/vf
        if da:
            out[4] = -da*np.sum(areas*k*c[:,None]*r**ell[:,None])
        out[5:h] = np.sum(k*k*areas,axis=0)*resist
        out[h:] = A@y[h:]
        out[h+count-1::count] -= injection*(da*c+a*v*g)
        return out

    def jac(t,y):
        # Current-current block is constant. Only position and speed need
        # finite differencing, including both the mechanical and drive terms.
        k = y[h:].reshape(n,count)
        a,da = gains(t)
        c,g,leg = field(y[0])
        cols = np.zeros((len(y),h))
        for j in range(3):
            dy = np.zeros_like(y)
            dy[j] = 2.e-6
            cols[:,j] = (fun(t,y+dy)-fun(t,y-dy))/(4.e-6)
        upper = np.zeros((h,n*count))
        upper[1] = weight*a*(leg[:,None]*far).ravel()
        if speed:
            upper[2] = a*(leg[:,None]*far).ravel()
        if da:
            upper[4] = (-da*areas*c[:,None]*r**ell[:,None]).ravel()
        upper[5+np.arange(n*count)%count, np.arange(n*count)] = (2*k*areas*resist).ravel()
        return bmat([[cols[:h],upper],[cols[h:],A]],format='csc')

    def hit(t,y):
        return y[0]-2

    def turn(t,y):
        return y[1]

    hit.direction,turn.direction = -1,1
    hit.terminal = turn.terminal = True
    y0 = np.zeros(h+n*count)
    y0[:2] = start, -speed*np.sqrt(2/start)
    sol = solve_ivp(fun,(0,18.),y0,method='Radau' if ramp else 'BDF',
                    dense_output=True,rtol=tol,atol=tol*.0005,events=(hit,turn),jac=jac)
    if sol.status != 1:
        raise RuntimeError(sol.message)
    t = sol.t[-1]
    collision = bool(len(sol.t_events[0]))
    if not collision and sol.y[0,-1] < 2:
        t = brentq(lambda s: sol.sol(s)[0]-2,0,t)
        collision = True

    def snapshot(s):
        y = sol.sol(s)
        k = y[h:].reshape(n,count)
        F = unit/R*gains(s)[0]*np.sum(field(y[0])[2][:,None]*far*k)
        energy = .5*unit*np.einsum('ij,ijk,ik->',areas*k,L,k)
        return dict(time_s=s*tscale,distance_R=y[0], velocity_m_s=vscale*y[1], force_N=F,
                    force_over_gravity=F*(y[0]*R)**2/(gm*M),
                    stored_J=energy, heat_J=unit*np.sum(y[5:h]))

    y = sol.sol(t)
    out = snapshot(t)
    out.update(event='contact' if collision else 'turn',elapsed_s=t*tscale,drive_term_J=unit*y[4])
    if collision:
        out['delay_s'] = (tscale*weight*y[3] if speed else
                          tscale*(t-np.sqrt(0.5*start**3)*(np.pi/4+.5)))
    if layers == full:
        out.update(ocean_J=unit*y[6],ionosphere_J=unit*y[7])
    return out, snapshot


def read(name):
    with open(Path('results')/(name+'.csv')) as src:
        return list(csv.DictReader(src))


def main():
    tracks = read('tracks')
    values = []
    def compare(table,idx,ref,value):
        selected = {k:v for k,v in value.items() if k in ref}
        if 'event' in selected:
            assert selected.pop('event') == ref['event'], (table,idx,value)
        values.append(dict(table=table,row=idx,**value))

    for table in ['thresholds','fields','activation','layers','conductance','convergence','radial']:
        for idx, row in enumerate(read(table),1):
            key = parameters(table,row)
            out,snap = current_run(*key, tol=2e-12 if table=='thresholds' else 3e-11)
            compare(table,idx,row,out)
            if table=='fields':
                for i, track in enumerate(tracks,1):
                    if (track['case'],track['field_T']) == (row['case'],row['field_T']):
                        compare('tracks',i,track,snap(float(track['time_s'])/tscale))
        print('Verified',table,len(read(table)),flush=True)
    with open('verification/direct.csv','w',newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in values for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(values)


if __name__ == '__main__':
    main()
