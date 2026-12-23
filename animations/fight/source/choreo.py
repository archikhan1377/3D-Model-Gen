"""The fight itself: who does what, when. Times are seconds in the finished video.

Each key is (time, how to get there, pose). Everything between keys is filled in automatically:
feet step instead of sliding, hips lead and fists follow, and both fighters freeze for an instant on impact."""
import pickle, sys
from skeleton import *
from poses import GUARD, SIGNATURE, P as HP

FPS, LENGTH = 24, 20.0
N = int(FPS * LENGTH)

# ---------------------------------------------------------------- hits: (time, who gets hit, damage, freeze seconds, power)
HITS = [(5.75, "rival", 6, .07, .5), (6.12, "block", 1, .05, .4), (7.10, "rival", 7, .08, .7), (7.62, "rival", 13, .13, 1.0),
        (9.00, "hero", 34, .12, 1.0), (12.95, "rival", 6, .08, .7), (13.20, "rival", 5, .06, .6), (13.42, "rival", 5, .06, .6),
        (13.64, "rival", 5, .06, .6), (13.90, "rival", 8, .09, .8), (14.50, "rival", 12, .17, 1.2), (17.00, "rival", 34, .0, 2.0)]
STRIKE = {5.75: "hand.L", 6.12: "hand.R", 7.10: "hand.L", 7.62: "foot.R", 9.00: "clav.R", 12.95: "hand.R", 13.20: "hand.L", 13.42: "hand.R",
          13.64: "hand.L", 13.90: "foot.R", 14.50: "hand.R"}                          # what lands the blow
SMASH, BURST, SLAM, FIRE = 11.45, 1.12, 2.95, 16.62             # ground smash, hero power-up, rival power-up, beam

RG = dict(GUARD, up=-.11, lh=(.46, .10, -.10), rh=(.34, -.18, -.14), lf=(.30, .14, 0), rf=(-.34, -.18, 0), hip=(6, -34, 0), chest=(10, -6, 0), head=(6, 0, 0))


def H(**k):
    return HP(GUARD, **k)


def R(**k):
    return HP(RG, **k)


S = lambda **k: HP(SIGNATURE, **k)
IDLE = dict(up=-.02, hip=(0, -22, 2), chest=(6, -4, 0), head=(24, 0, 0), lh=(.10, .30, -.53), rh=(.06, -.30, -.53), lc=.7, rc=.7,
            lf=(.10, .14, 0), rf=(-.10, -.14, 0), lfy=10, rfy=-30, le=(-.6, .6, -1), re=(-.6, -.6, -1))

hero = [
    (0.00, "io", HP(IDLE, x=-1.15)),
    (0.55, "io", HP(IDLE, x=-1.15, up=-.035, head=(28, 0, 0))),
    (0.92, "io", H(x=-1.15, up=-.24, hip=(22, -20, 0), chest=(22, 0, 0), head=(20, 0, 0), lh=(.22, -.06, -.22), rh=(.22, .04, -.26), lf=(.20, .16, 0), rf=(-.20, -.16, 0), rfp=0)),
    (1.14, "snap", S(x=-1.15, up=-.26)),
    (1.40, "io", S(x=-1.15)),
    (2.40, "io", S(x=-1.15, up=-.21, head=(0, 6, 2))),
    (3.95, "io", H(x=-1.15)),
    (4.70, "io", H(x=-1.05)),
    (5.32, "io", H(x=-1.10, up=-.16, hip=(10, -42, 0))),
    # exchange
    (5.55, "in", H(x=-.45, up=-.20, fwd=.10, hip=(20, -40, 0), chest=(10, -8, 0), lf=(.40, .09, 0), rf=(-.40, -.12, 0), rfp=45, lh=(.28, .06, -.08))),
    (5.75, "in", H(x=.03, fwd=.12, up=-.12, hip=(8, -52, 0), chest=(8, -20, 0), lh=("aim", "head", (.0, 0, .02)), lr=85, lf=(.40, .09, 0), rf=(-.34, -.13, 0), rfp=36)),
    (5.93, "out", H(x=.03, up=-.12, hip=(8, -20, 0))),
    (6.12, "in", H(x=-.18, fwd=.16, up=-.13, hip=(10, 32, 0), chest=(8, 24, 0), rh=("aim", "guard", (0, 0, 0)), rr=85, lh=(.18, .14, -.08), re=(-.2, -1, -.3), lf=(.38, .09, 0), rf=(-.32, -.13, 0), rfy=-14, rfp=50)),
    (6.38, "out", H(x=-.10, up=-.12)),
    (6.56, "io", H(x=-.08, up=-.14, hip=(8, -30, 0))),
    (6.72, "in", H(x=-.06, up=-.46, fwd=-.04, hip=(30, -30, -8), chest=(24, 0, -14), head=(6, 0, -8), lh=(.24, .10, -.10), rh=(.20, -.12, -.12), lf=(.34, .14, 0), rf=(-.32, -.18, 0), rfp=30)),
    (6.94, "io", H(x=-.06, up=-.40, hip=(20, 20, 10), chest=(16, 16, 10), lh=(.05, .32, -.35), rh=(.22, -.08, -.08), lf=(.34, .14, 0), rf=(-.30, -.18, 0), rfp=30)),
    (7.10, "in", H(x=-.08, up=-.24, fwd=.10, hip=(10, -58, 0), chest=(8, -24, 4), lh=("aim", "belly", (0, 0, 0)), le=(-.7, 1, -.4), lr=20, lf=(.32, .14, 0), rf=(-.34, -.18, 0), rfp=42)),
    (7.36, "io", H(x=.02, up=-.20, hip=(8, -72, 0), chest=(4, -22, 0), rh=(.14, -.24, -.16), lh=(.34, .10, -.06), lf=(.22, .08, 0), rf=(-.36, -.2, 0), lfy=20)),
    (7.52, "in", H(x=.18, up=-.04, fwd=-.04, hip=(-6, 10, 10), chest=(6, -6, 4), lf=(.10, .04, 0), lfy=50, lfp=18, rf=(.20, -.42, .80), rfy=20, rfp=45, rk=(.8, -.6, .5), rh=(.10, -.36, -.22), lh=(.24, .12, -.08))),
    (7.62, "lin", H(x=.22, up=.00, fwd=-.08, hip=(-14, 74, 24), chest=(8, -30, 6), head=(0, 0, 6), lf=(.06, .02, 0), lfy=95, lfp=28, rf=("aim", "head", (0, 0, -.02)), rfy=100, rfp=52, rk=(.6, -.5, .7), rh=(-.10, -.44, -.36), lh=(.22, .16, -.10), re=(-1, -.4, -.4))),
    (7.80, "out", H(x=.22, up=-.04, fwd=-.04, hip=(-6, 105, 14), chest=(8, -10, 4), lf=(.06, .02, 0), lfy=100, lfp=18, rf=(.62, .34, .92), rfy=120, rfp=40, rk=(.6, .2, .6), rh=(.0, -.36, -.30), lh=(.18, .16, -.12))),
    (8.10, "io", H(x=.10, up=-.16)),
    (8.62, "io", H(x=.08, up=-.12)),
    (8.90, "io", H(x=.05, up=-.18, fwd=-.08, hip=(0, -34, 0), lh=(.34, .08, .04), rh=(.30, -.06, .02), head=(-4, 0, 0))),
    # knocked back
    (9.00, "in", H(x=.02, up=-.14, fwd=-.10, hip=(4, -20, 0), chest=(10, 0, 0), lh=(.20, .30, .04), rh=(.10, -.36, .02))),
    (9.14, "snap", H(x=-.55, air=.16, up=-.10, hip=(26, -16, 0), chest=(34, 0, 0), head=(26, 0, 0), lh=(.40, .42, -.06), rh=(.30, -.52, -.08), lc=.3, rc=.3, lf=(.42, .12, .22), rf=(.30, -.14, .12), lfp=-20, rfp=-10)),
    (9.42, "lin", H(x=-1.75, air=.24, up=-.14, hip=(10, -24, 0), chest=(22, 0, 0), head=(16, 0, 0), lh=(.40, .42, -.05), rh=(.30, -.46, -.10), lc=.3, rc=.3, lf=(.30, .14, .16), rf=(-.05, -.16, .06), rfp=10)),
    (9.62, "lin", H(x=-2.45, up=-.50, fwd=-.02, hip=(38, -30, 0), chest=(20, 0, 0), head=(-6, 0, 0), lh=(-.18, .46, -.05), rh=(.12, -.24, -.60), lc=.25, rc=.12, rb=70, re=(-.4, -.8, .2), lf=(.44, .24, 0), rf=(-.42, -.28, 0), rfp=30, lfy=0)),
    (10.05, "out", H(x=-3.00, up=-.52, fwd=.0, hip=(42, -30, 0), chest=(20, 0, 0), head=(-14, 0, 0), lh=(-.22, .44, -.02), rh=(.14, -.24, -.62), lc=.25, rc=.12, rb=70, re=(-.4, -.8, .2), lf=(.42, .24, 0), rf=(-.44, -.28, 0), rfp=34, lfy=0)),
    (10.50, "io", H(x=-3.00, up=-.44, hip=(30, -30, 0), chest=(16, 0, 0), head=(-14, 0, 0), lh=(.26, .16, -.10), rh=(.12, -.28, -.50), rc=.6, lf=(.42, .24, 0), rf=(-.44, -.28, 0), rfp=30)),
    (11.02, "io", H(x=-3.00, up=-.40, hip=(20, -26, 0), chest=(14, 0, 0), head=(-26, 0, 0), lf=(.36, .20, 0), rf=(-.36, -.24, 0), rfp=30)),
    # backflip away from the smash
    (11.17, "io", H(x=-3.02, up=-.46, hip=(26, -10, 0), chest=(20, 0, 0), head=(-10, 0, 0), lh=(-.20, .30, -.40), rh=(-.20, -.30, -.40), lf=(.12, .14, 0), rf=(-.08, -.14, 0), lfp=10, rfp=20)),
    (11.30, "in", H(x=-3.20, air=.36, up=.0, tumble=60, hip=(-14, 0, 0), chest=(-16, 0, 0), head=(-24, 0, 0), lh=(.10, .22, .40), rh=(.10, -.22, .40), lc=.3, rc=.3, lf=(.05, .10, .10), rf=(-.05, -.10, .06), lfp=50, rfp=50, lfy=0, rfy=0)),
    (11.48, "lin", H(x=-3.72, air=.78, up=.0, tumble=190, hip=(20, 0, 0), chest=(16, 0, 0), head=(-20, 0, 0), lh=(.10, .28, .20), rh=(.10, -.28, .20), lc=.3, rc=.3, lf=(.34, .12, .42), rf=(.26, -.12, .34), lfp=40, rfp=40, lfy=0, rfy=0)),
    (11.68, "lin", H(x=-4.22, air=.40, up=-.10, tumble=315, hip=(24, 0, 0), chest=(20, 0, 0), head=(-10, 0, 0), lh=(.28, .34, -.12), rh=(.28, -.34, -.12), lc=.4, rc=.4, lf=(.26, .14, .22), rf=(.10, -.14, .16), lfp=20, rfp=20, lfy=0, rfy=-20)),
    (11.80, "lin", H(x=-4.40, up=-.42, tumble=360, hip=(34, -20, 0), chest=(20, 0, 0), head=(-14, 0, 0), lh=(.10, .40, -.14), rh=(.16, -.30, -.42), lf=(.32, .20, 0), rf=(-.34, -.22, 0), rfp=30)),
    (12.15, "io", S(x=-4.40, tumble=360, up=-.30, hip=(16, -36, 0), chest=(8, -4, 0), head=(-4, 0, 0), lh=(.34, .16, -.10), lc=1., lb=0., rh=(.0, -.36, -.40))),
    (12.60, "io", S(x=-4.44, tumble=360, up=-.40, fwd=-.06, hip=(30, -44, 0), chest=(12, -4, 0), head=(-12, 0, 0), lh=(.30, .14, -.12), lc=1., lb=0., rh=(-.14, -.34, -.38), rfp=40)),
    (12.61, "hold", S(x=-4.44, up=-.40, fwd=-.06, hip=(30, -44, 0), chest=(12, -4, 0), head=(-12, 0, 0), lh=(.30, .14, -.12), lc=1., lb=0., rh=(-.14, -.34, -.38), rfp=40)),
    # combo
    (12.80, "in", H(x=-3.40, up=-.26, fwd=.16, hip=(28, -30, 0), chest=(14, -8, 0), head=(-8, 0, 0), lf=(.44, .10, 0), rf=(-.52, -.12, .10), rfp=60, rh=(-.10, -.32, -.30), lh=(.30, .10, -.10))),
    (12.95, "in", H(x=-3.08, up=-.24, fwd=.18, hip=(16, 34, 0), chest=(12, 24, 0), rh=("aim", "belly", (0, 0, .02)), rr=60, re=(-.6, -1, -.5), lh=(.18, .16, -.06), lf=(.38, .12, 0), rf=(-.38, -.14, 0), rfy=-16, rfp=52)),
    (13.08, "out", H(x=-2.92, up=-.18, hip=(8, 22, 0), chest=(6, 14, 0), lh=(.12, .36, -.10), rh=(.24, -.10, -.10), lf=(.36, .12, 0), rf=(-.36, -.14, 0))),
    (13.20, "in", H(x=-2.82, up=-.14, fwd=.12, hip=(6, -60, 0), chest=(6, -28, 0), lh=("aim", "head", (.02, .06, 0)), le=(-.4, 1, .1), lr=45, lf=(.36, .12, 0), rf=(-.34, -.14, 0), rfp=30)),
    (13.31, "out", H(x=-2.80, up=-.16, hip=(6, -50, 0), chest=(6, -16, 0), rh=(.12, -.34, -.10), lf=(.36, .12, 0), rf=(-.34, -.14, 0))),
    (13.42, "in", H(x=-2.78, up=-.14, fwd=.14, hip=(6, 40, 0), chest=(6, 26, 0), rh=("aim", "head", (.02, -.06, 0)), re=(-.4, -1, .1), rr=45, lh=(.18, .16, -.08), lf=(.36, .12, 0), rf=(-.32, -.14, 0), rfy=-16, rfp=50)),
    (13.53, "out", H(x=-2.76, up=-.24, hip=(12, 26, 4), chest=(10, 14, 4), lh=(.06, .34, -.34), rh=(.24, -.10, -.08), lf=(.36, .12, 0), rf=(-.32, -.14, 0))),
    (13.64, "in", H(x=-2.76, up=-.24, fwd=.12, hip=(10, -58, 0), chest=(8, -26, 4), lh=("aim", "belly", (0, .02, 0)), le=(-.7, 1, -.4), lr=20, lf=(.36, .12, 0), rf=(-.34, -.14, 0), rfp=40)),
    (13.78, "io", H(x=-2.66, up=-.08, hip=(-4, -10, 0), chest=(4, -6, 0), lf=(.20, .06, 0), lfy=20, rf=(.18, -.12, .62), rfp=10, rk=(1, -.1, .9), rh=(.10, -.26, -.18), lh=(.26, .10, -.08))),
    (13.90, "in", H(x=-2.62, up=-.03, fwd=-.04, hip=(-22, 20, 0), chest=(10, -6, 0), head=(2, 0, 0), lf=(.12, .05, 0), lfy=30, lfp=22, rf=("aim", "chest", (.0, 0, -.06)), rfy=0, rfp=-72, rk=(1, 0, .8), rh=(-.10, -.34, -.26), lh=(.20, .20, -.12))),
    (14.10, "io", H(x=-2.40, up=-.20, hip=(10, -30, 0), chest=(8, -8, 0), lf=(.30, .12, 0), rf=(-.28, -.14, 0))),
    (14.34, "io", H(x=-1.75, up=-.50, fwd=.02, hip=(26, -58, 0), chest=(18, -16, 0), head=(-10, 0, 0), rh=(.04, -.30, -.46), re=(-.8, -.6, -.3), lh=(.30, .12, -.06), lf=(.34, .14, 0), rf=(-.30, -.18, 0), rfp=34)),
    (14.50, "in", H(x=-1.50, up=-.04, fwd=.10, hip=(-4, 30, 0), chest=(-6, 24, 0), head=(-18, 0, 0), rh=("aim", "chin", (0, 0, -.03)), rr=-60, re=(.5, -.5, -1), lh=(.02, .30, -.36), lf=(.26, .12, 0), rf=(-.22, -.14, 0), rfy=-10, rfp=55, lfp=12)),
    (14.74, "snap", H(x=-1.38, air=.34, up=.0, fwd=.04, hip=(-10, 44, 0), chest=(-10, 26, 0), head=(-30, 0, 0), rh=(.22, -.02, .50), rr=-60, re=(.6, -.4, -1), lh=(-.12, .32, -.38), lf=(-.05, .12, .06), lfp=50, rf=(.12, -.10, .34), rfp=40, rk=(1, 0, .5))),
    (15.02, "io", H(x=-1.36, air=.12, up=-.02, hip=(-2, 30, 0), chest=(0, 14, 0), head=(-26, 0, 0), rh=(.24, -.06, .34), rr=-40, lh=(.0, .34, -.36), lf=(.12, .12, .02), lfp=40, rf=(-.08, -.12, .10), rfp=45)),
    (15.20, "io", H(x=-1.38, up=-.24, hip=(14, -20, 0), chest=(8, -4, 0), head=(-14, 0, 0))),
    # gather the storm, then release it from the open palm
    (15.55, "io", S(x=-1.40, up=-.30, hip=(10, -58, 0), chest=(8, -20, 0), head=(8, -34, 0), lh=(.06, -.14, -.30), lb=40, lc=.25, lr=-20, le=(.2, 1, -.6), rh=(-.10, -.30, -.30), rc=.25, rb=30, rr=10)),
    (16.45, "io", S(x=-1.42, up=-.36, hip=(14, -66, 0), chest=(10, -24, 0), head=(8, -34, 0), lh=(.02, -.17, -.32), lb=40, lc=.25, lr=-20, le=(.2, 1, -.6), rh=(-.13, -.32, -.32), rc=.25, rb=30, rr=10)),
    (16.62, "in", S(x=-1.20, up=-.24, fwd=.14, hip=(10, -40, 0), chest=(6, -16, 0), head=(-4, 4, 0), lh=(.62, .06, .06), lb=70, lc=.0, lf=(.50, .20, 0), rf=(-.52, -.24, 0), rfp=26)),
    (17.60, "io", S(x=-1.24, up=-.26, fwd=.10, hip=(8, -40, 0), chest=(6, -16, 0), head=(-4, 4, 0), lh=(.60, .06, .05), lb=72, lc=.0, lf=(.54, .20, 0), rf=(-.48, -.24, 0), rfp=20)),
    (18.10, "io", H(x=-1.24, up=-.10, hip=(4, -30, 0), chest=(6, -4, 0), head=(6, 0, 0), lh=(.26, .16, -.30), rh=(.12, -.24, -.38), lc=.6, rc=.7, lf=(.30, .14, 0), rf=(-.26, -.16, 0), rfp=0)),
    (18.55, "io", H(x=-1.24, up=-.18, hip=(14, -20, 0), chest=(12, 0, 0), head=(12, 0, 0), lh=(.20, .02, -.24), rh=(.18, -.06, -.28), lf=(.30, .16, 0), rf=(-.28, -.18, 0), rfp=0)),
    (18.80, "snap", S(x=-1.24, up=-.23)),
    (20.10, "io", S(x=-1.24, up=-.20, head=(0, 10, 0))),
]

LIE = dict(up=-.85, tumble=90, hip=(0, 0, 0), chest=(-4, 0, 0), head=(-6, 14, 0), lh=(.02, .52, -.22), rh=(.0, -.56, -.05), lc=.3, rc=.4, le=(.0, 1, -.4), re=(.0, -1, -.4),
           lf=(.03, .22, .02), rf=(.16, -.16, .16), lfp=30, rfp=20, lfy=20, rfy=-20, lk=(1, .4, 0), rk=(1, -.3, 0))
rival = [
    (0.00, "io", R(x=1.15, up=-.05, head=(30, 0, 0), chest=(16, 0, 0), lh=(.10, .40, -.58), rh=(.06, -.40, -.58), lc=.7, rc=.7, rfp=0, lf=(.18, .18, 0), rf=(-.18, -.18, 0))),
    (2.30, "io", R(x=1.15, up=-.05, head=(30, 0, 0), chest=(16, 0, 0), lh=(.10, .40, -.58), rh=(.06, -.40, -.58), lc=.7, rc=.7, rfp=0, lf=(.18, .18, 0), rf=(-.18, -.18, 0))),
    (2.76, "io", R(x=1.15, up=-.05, hip=(-4, -16, 0), chest=(-10, 0, 0), head=(6, 6, 0), lh=(.22, .62, -.02), rh=(.18, -.62, -.02), le=(-.3, 1, -.7), re=(-.3, -1, -.7), rfp=0, lf=(.18, .20, 0), rf=(-.18, -.20, 0))),
    (2.95, "in", R(x=1.15, up=-.16, hip=(10, -16, 0), chest=(16, 0, 0), head=(10, 8, 0), lh=(.40, .115, -.20), rh=(.40, -.115, -.20), le=(-.2, 1, .0), re=(-.2, -1, .0), lr=0, rr=0, rfp=0, lf=(.20, .24, 0), rf=(-.20, -.24, 0))),
    (3.20, "io", R(x=1.15, up=-.18, hip=(12, -16, 0), chest=(16, 0, 0), head=(12, 8, 0), lh=(.39, .12, -.22), rh=(.39, -.12, -.22), le=(-.2, 1, .0), re=(-.2, -1, .0), rfp=0, lf=(.20, .24, 0), rf=(-.20, -.24, 0))),
    (3.46, "snap", R(x=1.15, up=-.12, hip=(-4, -18, 0), chest=(-18, 0, 0), head=(-14, 4, 0), lh=(.16, .62, -.36), rh=(.12, -.62, -.36), le=(-.6, .8, .3), re=(-.6, -.8, .3), rfp=0, lf=(.24, .24, 0), rf=(-.24, -.24, 0))),
    (3.94, "io", R(x=1.15, up=-.12, hip=(-2, -18, 0), chest=(-14, 0, 0), head=(-8, 4, 0), lh=(.16, .60, -.38), rh=(.12, -.60, -.38), le=(-.6, .8, .3), re=(-.6, -.8, .3), rfp=0, lf=(.24, .24, 0), rf=(-.24, -.24, 0))),
    (4.40, "io", R(x=1.15)),
    (5.30, "io", R(x=1.05)),
    (5.72, "io", R(x=1.00, up=-.13, lh=(.42, .12, -.18), rh=(.32, -.18, -.20))),
    (5.88, "snap", R(x=1.04, fwd=-.10, up=-.10, hip=(-6, -40, 0), chest=(-12, -10, 0), head=(-26, -16, 0), lh=(.36, .20, -.18), rh=(.26, -.24, -.20))),
    (6.08, "io", R(x=1.06, fwd=-.06, up=-.16, hip=(8, -30, 0), chest=(14, 0, 0), head=(14, 0, 0), lh=(.40, .06, .10), rh=(.38, -.09, .06), le=(.1, .4, -1), re=(.1, -.4, -1))),
    (6.24, "snap", R(x=1.12, fwd=-.12, up=-.18, hip=(4, -30, 0), chest=(10, 0, 0), head=(12, 0, 0), lh=(.34, .06, .10), rh=(.32, -.09, .06), le=(.1, .4, -1), re=(.1, -.4, -1), rf=(-.40, -.18, 0))),
    (6.52, "io", R(x=1.06, fwd=.0, up=-.14, hip=(4, -66, 0), chest=(4, -26, 0), rh=(-.10, -.58, .06), re=(-.8, -.6, .2), lh=(.42, .16, -.04), rfp=10)),
    (6.74, "in", R(x=.98, fwd=.14, up=-.14, hip=(10, 26, 0), chest=(10, 26, 0), head=(6, 0, 0), rh=(.62, .10, .06), re=(-.2, -1, .3), rr=70, lh=(.20, .28, -.12), lf=(.36, .14, 0), rf=(-.30, -.18, 0), rfy=-18, rfp=48)),
    (6.92, "out", R(x=.98, fwd=.12, up=-.16, hip=(16, 48, 6), chest=(14, 34, 6), head=(8, -10, 0), rh=(.30, .52, -.10), re=(.2, -1, .2), rr=70, lh=(.12, .38, -.24), lf=(.36, .14, 0), rf=(-.30, -.18, 0), rfy=-10, rfp=52)),
    (7.09, "io", R(x=.98, fwd=.06, up=-.15, hip=(10, 24, 0), chest=(10, 14, 0), head=(6, 0, 0), rh=(.36, .20, -.18), lh=(.26, .32, -.18), lf=(.36, .14, 0), rf=(-.30, -.18, 0), rfp=40)),
    (7.24, "snap", R(x=1.04, fwd=-.16, up=-.20, hip=(34, 0, 0), chest=(30, 0, 0), head=(26, 0, 0), lh=(.24, .10, -.44), rh=(.24, -.10, -.42), lf=(.32, .14, 0), rf=(-.34, -.18, 0), rfp=20)),
    (7.60, "io", R(x=1.04, fwd=-.10, up=-.18, hip=(18, -16, 0), chest=(20, 0, 0), head=(14, 0, 0), lh=(.28, .16, -.36), rh=(.26, -.16, -.34), lf=(.32, .14, 0), rf=(-.34, -.18, 0))),
    (7.78, "snap", R(x=1.20, fwd=-.10, up=-.10, hip=(-4, -60, -14), chest=(-8, -40, -16), head=(-4, -40, -26), lh=(.20, .44, -.02), rh=(.0, -.50, -.10), lc=.4, rc=.4, lf=(.26, .12, 0), rf=(-.30, -.20, 0))),
    (8.10, "out", R(x=1.95, fwd=-.12, up=-.16, hip=(-6, -40, -8), chest=(-6, -20, -10), head=(4, -20, -14), lh=(.26, .40, -.16), rh=(.02, -.50, -.20), lc=.4, rc=.4, lf=(.34, .16, 0), rf=(-.42, -.22, 0), rfp=30)),
    (8.36, "io", R(x=2.00, up=-.20, hip=(14, -30, 0), chest=(14, 0, 0), head=(20, 0, 0), lh=(.20, .34, -.40), rh=(.14, -.38, -.42), lf=(.32, .18, 0), rf=(-.36, -.2, 0))),
    (8.68, "io", R(x=2.02, up=-.36, fwd=-.04, hip=(32, -50, 0), chest=(16, -10, 0), head=(-14, 0, 0), lh=(.26, .06, -.18), rh=(-.10, -.44, -.30), lf=(.40, .16, 0), rf=(-.44, -.2, 0), rfp=40)),
    (9.00, "in", R(x=.62, up=-.28, fwd=.16, hip=(30, -62, 0), chest=(16, -18, 0), head=(2, 0, 10), lh=(.18, .04, -.26), rh=(.02, -.40, -.26), lf=(.46, .16, 0), rf=(-.52, -.2, 0), rfp=55)),
    (9.30, "out", R(x=.22, up=-.24, fwd=.14, hip=(26, -58, 0), chest=(14, -16, 0), head=(0, 0, 6), lh=(.24, .10, -.24), rh=(.06, -.40, -.24), lf=(.42, .16, 0), rf=(-.46, -.2, 0), rfp=40)),
    (9.80, "io", R(x=.10, up=-.12, hip=(4, -34, 0), chest=(2, 0, 0), head=(4, 0, 0), lh=(.28, .36, -.30), rh=(.14, -.42, -.34))),
    (10.36, "io", R(x=.10, up=-.14, hip=(6, -30, 0), chest=(4, 0, 0), lh=(.30, .34, -.30), rh=(.16, -.42, -.34))),
    # the leap and the ground smash
    (10.62, "io", R(x=.06, up=-.50, fwd=-.02, hip=(38, -14, 0), chest=(26, 0, 0), head=(-20, 0, 0), lh=(-.24, .40, -.40), rh=(-.24, -.40, -.40), lf=(.18, .20, 0), rf=(-.16, -.20, 0), lfp=10, rfp=20)),
    (10.80, "in", R(x=-.30, air=.62, up=.0, hip=(-2, -6, 0), chest=(-8, 0, 0), head=(4, 0, 0), lh=(.16, .22, .30), rh=(.16, -.22, .30), le=(.4, 1, -.2), re=(.4, -1, -.2), lf=(-.06, .14, .02), rf=(-.18, -.14, .02), lfp=50, rfp=55, lfy=0, rfy=0)),
    (11.10, "out", R(x=-1.05, air=1.36, up=.0, hip=(-16, 0, 0), chest=(-24, 0, 0), head=(14, 0, 0), lh=(-.10, .10, .52), rh=(-.10, -.10, .52), le=(.5, 1, .2), re=(.5, -1, .2), lf=(-.28, .16, .34), rf=(-.36, -.16, .28), lfp=60, rfp=60, lfy=0, rfy=0)),
    (11.28, "io", R(x=-1.45, air=1.26, up=.0, hip=(-12, 0, 0), chest=(-26, 0, 0), head=(18, 0, 0), lh=(-.14, .10, .52), rh=(-.14, -.10, .52), le=(.5, 1, .2), re=(.5, -1, .2), lf=(-.18, .18, .40), rf=(-.28, -.18, .34), lfp=60, rfp=60, lfy=0, rfy=0)),
    (11.45, "in", R(x=-1.95, up=-.50, fwd=.0, hip=(48, 0, 0), chest=(36, 0, 0), head=(-6, 0, 0), lh=(.34, .13, -.62), rh=(.34, -.13, -.62), le=(-.1, 1, .2), re=(-.1, -1, .2), lf=(.22, .28, 0), rf=(-.24, -.28, 0), lfy=14, rfy=-14, lfp=0, rfp=20)),
    (11.95, "io", R(x=-1.95, up=-.51, fwd=.0, hip=(46, 0, 0), chest=(34, 0, 0), head=(-12, 0, 0), lh=(.34, .13, -.62), rh=(.34, -.13, -.62), le=(-.1, 1, .2), re=(-.1, -1, .2), lf=(.22, .28, 0), rf=(-.24, -.28, 0), lfy=14, rfy=-14, lfp=0, rfp=20)),
    (12.55, "io", R(x=-1.92, up=-.24, hip=(20, -20, 0), chest=(18, 0, 0), head=(2, 0, 0), lh=(.36, .26, -.36), rh=(.24, -.30, -.40), lf=(.26, .22, 0), rf=(-.28, -.24, 0))),
    (12.93, "io", R(x=-1.90, up=-.16, hip=(8, -24, 0), chest=(8, 0, 0), lh=(.40, .22, -.14), rh=(.28, -.26, -.20), lf=(.28, .18, 0), rf=(-.30, -.20, 0))),
    (13.05, "snap", R(x=-1.84, fwd=-.18, up=-.18, hip=(36, 0, 0), chest=(28, 0, 0), head=(20, 0, 0), lh=(.30, .20, -.40), rh=(.26, -.22, -.40), lc=.6, rc=.6, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.18, "io", R(x=-1.82, fwd=-.10, up=-.17, hip=(18, 0, 0), chest=(16, 0, 0), head=(10, 0, 0), lh=(.28, .24, -.36), rh=(.22, -.28, -.38), lc=.6, rc=.6, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.30, "snap", R(x=-1.80, fwd=-.10, up=-.14, hip=(4, -30, -8), chest=(4, -24, -10), head=(2, -46, -16), lh=(.24, .32, -.30), rh=(.12, -.38, -.34), lc=.5, rc=.5, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.41, "io", R(x=-1.79, fwd=-.09, up=-.15, hip=(8, -20, -2), chest=(8, -10, -2), head=(6, -16, -4), lh=(.24, .32, -.32), rh=(.14, -.36, -.36), lc=.5, rc=.5, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.52, "snap", R(x=-1.77, fwd=-.10, up=-.14, hip=(4, 10, 8), chest=(4, 20, 10), head=(0, 44, 18), lh=(.18, .36, -.34), rh=(.22, -.34, -.30), lc=.5, rc=.5, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.63, "io", R(x=-1.76, fwd=-.08, up=-.15, hip=(8, -10, 2), chest=(8, 4, 2), head=(4, 14, 4), lh=(.22, .34, -.34), rh=(.18, -.36, -.34), lc=.5, rc=.5, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.74, "snap", R(x=-1.72, fwd=-.18, up=-.20, hip=(34, -10, 0), chest=(28, 0, 0), head=(24, 0, 0), lh=(.28, .16, -.42), rh=(.26, -.18, -.42), lc=.6, rc=.6, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (13.89, "io", R(x=-1.72, fwd=-.12, up=-.16, hip=(10, -14, 0), chest=(10, 0, 0), head=(6, 0, 0), lh=(.22, .32, -.32), rh=(.18, -.34, -.34), lc=.5, rc=.5, lf=(.26, .18, 0), rf=(-.34, -.20, 0))),
    (14.14, "out", R(x=-.95, fwd=-.10, up=-.18, hip=(20, -14, 0), chest=(22, 0, 0), head=(26, 0, 0), lh=(.14, .38, -.32), rh=(.12, -.38, -.34), lc=.4, rc=.4, lf=(.36, .18, 0), rf=(-.36, -.20, 0), lfp=-14)),
    (14.49, "io", R(x=-.82, fwd=-.02, up=-.18, hip=(12, -14, 0), chest=(14, 0, 0), head=(8, 0, 0), lh=(.06, .42, -.42), rh=(.04, -.42, -.44), lc=.5, rc=.5, lf=(.28, .18, 0), rf=(-.32, -.20, 0))),
    (14.72, "snap", R(x=-.66, air=.62, up=.0, tumble=26, hip=(-14, -10, 0), chest=(-20, 0, 0), head=(-34, 0, 0), lh=(.16, .52, .10), rh=(.10, -.54, .06), lc=.3, rc=.3, lf=(.12, .16, .05), rf=(-.08, -.16, .02), lfp=40, rfp=50, lfy=0, rfy=0)),
    (15.20, "out", R(x=-.20, air=1.30, up=.0, tumble=52, hip=(-10, -10, 0), chest=(-18, 0, 0), head=(-24, 0, 0), lh=(.18, .56, .16), rh=(.12, -.58, .14), lc=.3, rc=.3, lf=(.26, .16, .20), rf=(.06, -.16, .10), lfp=40, rfp=50, lfy=0, rfy=0)),
    (16.60, "lin", R(x=.75, air=1.00, up=.0, tumble=70, hip=(-6, -10, 0), chest=(-12, 0, 0), head=(-20, 0, 0), lh=(.20, .56, .10), rh=(.14, -.58, .10), lc=.3, rc=.3, lf=(.28, .16, .22), rf=(.10, -.16, .12), lfp=40, rfp=50, lfy=0, rfy=0)),
    (17.00, "io", R(x=1.00, air=.58, up=.0, tumble=66, hip=(10, -10, 0), chest=(10, 0, 0), head=(0, 0, 0), lh=(.36, .44, .0), rh=(.30, -.46, .0), lc=.3, rc=.3, lf=(.34, .16, .22), rf=(.18, -.16, .14), lfp=30, rfp=40, lfy=0, rfy=0)),
    (17.22, "out", R(x=2.10, air=.78, up=.0, tumble=64, hip=(34, 0, 0), chest=(30, 0, 0), head=(24, 0, 0), lh=(.66, .34, -.05), rh=(.62, -.36, -.06), lc=.2, rc=.2, lf=(.62, .18, .40), rf=(.54, -.18, .30), lfp=10, rfp=20, lfy=0, rfy=0)),
    (17.62, "lin", R(x=3.45, air=.36, up=.0, tumble=84, hip=(20, 0, 0), chest=(16, 0, 0), head=(16, 0, 0), lh=(.50, .44, .05), rh=(.44, -.46, .05), lc=.2, rc=.2, lf=(.50, .18, .34), rf=(.38, -.18, .22), lfp=10, rfp=20, lfy=0, rfy=0)),
    (17.80, "in", R(**{**LIE, "x": 3.95, "chest": (6, 0, 0), "head": (14, 0, 0), "lf": (.30, .20, .10), "rf": (.36, -.18, .16), "lh": (.26, .50, .0), "rh": (.22, -.52, .02)})),
    (17.96, "out", R(**{**LIE, "x": 4.15, "air": .11})),
    (18.12, "in", R(**{**LIE, "x": 4.30})),
    (18.45, "out", R(**{**LIE, "x": 4.40})),
    (20.10, "io", R(**{**LIE, "x": 4.40})),
]

# where an "aim" points: (bone, end, extra offset in metres toward/away from the attacker)
TARGET = dict(head=("head", (0, 0, .13), .10), chin=("head", (0, 0, .045), .10), belly=("spine2", (0, 0, .02), .19), chest=("chest", (0, 0, .04), .22),
              guard=("hand.R", (0, 0, 0), .10))
EASE = dict(io=lambda u: u * u * (3 - 2 * u), lin=lambda u: u, snap=lambda u: 1 - (1 - u) ** 4, out=lambda u: 1 - (1 - u) ** 2.2,
            hold=lambda u: float(u >= 1))
EASE["in"] = lambda u: u ** 2.4
LEAD = dict(hip=.10, up=.08, fwd=.08, chest=.05, lh=-.10, rh=-.10)         # hips start first, hands arrive last


class Fighter:
    def __init__(self, kind, keys, sign):
        self.kind, self.sign, self.facing = kind, sign, 90 * sign
        import rig
        self.S = rig.solver(kind)
        self.keys = [[t, e, dict(p)] for t, e, p in keys]
        if sign < 0:                                                    # so that the chest faces the camera
            for k in self.keys:
                k[2] = flip(k[2])

    def world_f(self, P, foot):
        return P["x"] + self.sign * P[foot][0]

    def pose_at(self, t):
        K = self.keys
        i = max(j for j in range(len(K)) if K[j][0] <= t + 1e-9) if t >= K[0][0] else 0
        if i == len(K) - 1:
            return dict(K[i][2])
        (t0, _, A_), (t1, e, B_) = K[i], K[i + 1]
        u = (t - t0) / (t1 - t0)
        out = {}
        w = lambda k: EASE[e](np.clip((u - max(-LEAD.get(k, 0), 0)) / (1 - abs(LEAD.get(k, 0))), 0, 1)) if e in ("in", "snap", "out") else EASE[e](u)
        for k in A_:
            a, b = np.array(A_[k], float), np.array(B_[k], float)
            v = a + (b - a) * w(k)
            if k in ("lh", "rh"):                                       # big arm swings follow an arc around the shoulder
                o = np.array([0, .19 if k == "lh" else -.19, -.05]) * self.S.J["shoulder"][2] / 1.44
                p, q = unit(a - o), unit(b - o)
                if p @ q < .3:
                    n, z = w(k), unit(p + q + np.array([.5, .8 if k == "lh" else -.8, 0]))
                    d = unit((1 - n) ** 2 * p + 2 * n * (1 - n) * 1.3 * z + n ** 2 * q)
                    v = o + d * (np.linalg.norm(a - o) * (1 - n) + np.linalg.norm(b - o) * n)
            out[k] = float(v) if v.ndim == 0 else tuple(v)
        for f in ("lf", "rf"):                                          # feet are planted on the stage, not on the body
            wa, wb = self.world_f(A_, f), self.world_f(B_, f)
            s = EASE["io"](u) if e != "in" else EASE["in"](u)
            if e in ("snap", "out", "lin"):
                s = EASE[e](u)
            x = wa + (wb - wa) * s
            a, b = np.array(A_[f]), np.array(B_[f])
            v = a + (b - a) * s
            dist = np.hypot(wb - wa, b[1] - a[1])
            grounded = max(a[2], b[2], A_["air"], B_["air"]) < .01 and not (A_["tumble"] % 360 or B_["tumble"] % 360)
            slide = self.kind == "hero" and 9.6 <= t <= 10.06
            if grounded and dist > .05 and not slide:
                v[2] = min(.03 + .22 * dist, .16) * np.sin(np.pi * s)   # take a step
            out[f] = ((x - out["x"]) * self.sign, v[1], v[2])
        return out

    def aim_all(self, other):
        for K in self.keys:
            for k, v in list(K[2].items()):
                if isinstance(v, tuple) and v and isinstance(v[0], str):
                    K[2][k] = (0, 0, 0)
                    t = K[0]
                    bone, off, away = TARGET[v[1]]
                    D = other.S.solve(other.pose_at(t), other.facing)
                    p = other.S.at(D, bone) + np.array(off)
                    p = p + np.array([-self.sign * away, 0, 0])
                    extra = np.array([self.sign * v[2][0], (1 if self.sign > 0 else -1) * v[2][1], v[2][2]])
                    p = p + extra
                    if k[1] == "f":
                        J = self.S.J["ball"]
                        K[2][k] = (self.sign * (p[0] - K[2]["x"]), 0. + self.sign * p[1], p[2] - J[2] - K[2]["air"])
                    else:
                        me = self.S.solve(K[2], self.facing)
                        base = me["chest"][:3, :3] @ self.S.J["neck"] + me["chest"][:3, 3]
                        r = p - base
                        r = r - unit(r) * (.085 * self.S.J["hand_scale"])            # stop at the knuckles, not the wrist
                        K[2][k] = (self.sign * r[0], self.sign * r[1], r[2])


def retime(t):
    """Hit-stop: freeze on impact, then quickly catch up."""
    for h, _, _, d, _ in HITS:
        if h <= t < h + d:
            return h
        if h + d <= t < h + 3 * d:
            return h + (t - h - d) * 1.5
    return t


def alive(P, t, kind):
    """Breathing and a boxer's bounce, so nobody stands perfectly still."""
    ground = P["air"] < .01 and P["tumble"] % 360 < 1 and P["up"] > -.6
    k = 1.0 if ground else 0.
    f, a = (2.1, .010) if kind == "hero" else (1.5, .009)
    P["up"] += k * a * np.sin(2 * np.pi * f * t)
    c = P["chest"]
    P["chest"] = (c[0] + 1.4 * np.sin(2 * np.pi * f * .5 * t + 1), c[1], c[2])
    for h, s in (("lh", 0.), ("rh", 1.3)):
        v = P[h]
        P[h] = (v[0] + k * .006 * np.sin(2 * np.pi * f * t + s), v[1], v[2] + k * .008 * np.sin(2 * np.pi * f * t + s + .8))
    return P


def swing(S, motion):
    """Loose cloth: each piece is a little pendulum chain pulled by gravity and dragged by the body."""
    sub, dt = 6, 1 / FPS / 6
    for name in S.tails:
        a, b, parent = S.bones[name + "1"]
        c = S.bones[name + "2"][1]
        L1, L2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
        M0 = motion[0][parent]
        ap = lambda M, p: M[:3, :3] @ p + M[:3, 3]
        q = [ap(M0, b), ap(M0, c)]
        v = [np.zeros(3), np.zeros(3)]
        last = M0
        for D in motion:
            M = D[parent]
            for i in range(sub):
                w = (i + 1) / sub
                r0, r1, r2 = [ap(last, p) * (1 - w) + ap(M, p) * w for p in (a, b, c)]
                for j, (r, k_) in enumerate(((r1, 260.), (r2, 90.))):
                    v[j] += ((r - q[j]) * k_ + np.array([0, 0, -4.])) * dt
                    v[j] *= np.exp(-7.5 * dt)
                    q[j] = q[j] + v[j] * dt
                q[0] = r0 + unit(q[0] - r0) * L1
                q[1] = q[0] + unit(q[1] - q[0]) * L2
                out = [unit(r - ap(M, np.array([0, 0, r_[2]]))) for r, r_ in ((r1, b), (r2, c))]       # never swing into the body
                for j, (r, n) in enumerate(zip((r1, r2), out)):
                    depth = (q[j] - r) @ n
                    if depth < -.012:
                        q[j] = q[j] - n * (depth + .012)
                for j in (0, 1):
                    q[j][2] = max(q[j][2], .03)
            last = M
            r0 = ap(M, a)
            Rm = M[:3, :3]
            R1 = Rbetween(Rm @ (b - a), q[0] - r0) @ Rm
            R2 = Rbetween(Rm @ (c - b), q[1] - q[0]) @ Rm
            for n, R_, at, rest in ((name + "1", R1, r0, a), (name + "2", R2, r0 + R1 @ (b - a), b)):
                X = np.eye(4)
                X[:3, :3], X[:3, 3] = R_, at - R_ @ rest
                D[n] = X


def perform():
    h, r = Fighter("hero", hero, 1), Fighter("rival", rival, -1)
    h.aim_all(r)
    out = {}
    for F in (h, r):
        poses = []
        for i in range(N + 1):
            t = i / FPS
            P = alive(F.pose_at(retime(t)), retime(t), F.kind)
            poses.append(P)
        motion = F.S.smooth_solve(poses, F.facing)
        swing(F.S, motion)
        out[F.kind] = dict(motion=motion, poses=poses)
    return h, r, out


def report(h, r, out):
    """Objective checks: do hits connect, do feet stay above the floor and stop sliding?"""
    ok = True
    for t, who, *_ in HITS[:-1]:
        att, vic = (r, h) if who == "hero" else (h, r)
        Da, Dv = att.S.solve(att.pose_at(t), att.facing), vic.S.solve(vic.pose_at(t), vic.facing)
        strikes = {STRIKE[t]: att.S.at(Da, STRIKE[t], 1)}
        body = {b: (vic.S.at(Dv, b, 0) + vic.S.at(Dv, b, 1)) / 2 for b in ("head", "chest", "spine2", "spine1", "hand.L", "hand.R", "clav.L", "clav.R", "fore2.L", "fore2.R")}
        d, a, b = min((np.linalg.norm(p - q), a, b) for a, p in strikes.items() for b, q in body.items())
        good = d < .36
        ok &= good
        print(f"hit {t:5.2f}s {'ok ' if good else 'MISS'} {a:7s} -> {b:7s} {d:.2f} m")
    for F in (h, r):
        M = out[F.kind]["motion"]
        low = min((F.S.at(D, b, e)[2], i / FPS, b) for i, D in enumerate(M) for b in ("foot.L", "foot.R", "toe.L", "toe.R", "hand.L", "hand.R", "head", "hips") for e in (0, 1))
        slide = 0
        for b in ("foot.L", "foot.R"):
            p = np.array([F.S.at(D, b, 1) for D in M])
            still = (p[1:, 2] < .03) & (p[:-1, 2] < .03)
            v = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * FPS
            slide = max(slide, float(np.mean(v[still] > .5)))
        print(f"{F.kind}: lowest point {low[0]:.3f} m at {low[1]:.2f}s ({low[2]}), frames with a sliding foot {slide:.0%}")
    return ok


if __name__ == "__main__":
    h, r, out = perform()
    report(h, r, out)
    pickle.dump({k: v["motion"] for k, v in out.items()} | {f"{k}_poses": v["poses"] for k, v in out.items()}, open(f"{BUILD}/motion.pkl", "wb"))
