"""Named key poses, written for a fighter with the left side forward. Hand positions are (forward, left, up)
from the base of the neck; feet are (forward, left, up) on the floor."""
from skeleton import pose, flip

GUARD = dict(up=-.085, fwd=-.02, hip=(4, -38, 0), chest=(8, -8, 0), head=(4, 0, 0),
             lh=(.36, .06, -.09), rh=(.21, -.13, -.13), le=(-.1, .45, -1), re=(-.3, -.7, -1), lc=1., rc=1., lr=10, rr=10,
             lf=(.24, .09, 0), rf=(-.30, -.13, 0), lfy=-12, rfy=-62, rfp=16, lk=(1, .05, 0), rk=(.8, -.7, 0))


def P(base=GUARD, **kw):
    d = dict(base)
    d.update(kw)
    return pose(**d)


# the reference picture: wide low stance, left palm pushed forward, right fist at the hip
SIGNATURE = dict(up=-.20, fwd=.0, hip=(2, -34, 0), chest=(4, -4, 4), head=(2, 8, 0), lh=(.46, .20, .03), le=(-.1, .7, -1), lb=62, lc=.12, lr=8,
                 rh=(.16, -.36, -.36), re=(-1, -.5, -.3), rc=1., rr=60,
                 lf=(.42, .26, 0), rf=(-.42, -.24, 0), lfy=8, rfy=-66, rfp=0, lk=(1, .25, 0), rk=(.7, -.8, 0))
