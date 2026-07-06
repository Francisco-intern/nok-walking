"""Inspect the G1 USD articulation without launching Isaac Sim.

Dumps every physics joint (type, limits, drive stiffness/damping/max-force),
every rigid body, and the articulation root. Run with the Isaac Sim python
(pxr is bundled there):

    /home/ubuntu/isaacsim/python.sh scripts/g1_locomotion/inspect_g1_asset.py [--usd PATH]

The default target is the project-local G1.usd used by G1_CFG.
"""

import argparse
import os

from pxr import Usd, UsdPhysics

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_USD = os.path.join(
    PROJECT_ROOT,
    "source/G1Walking/G1Walking/tasks/manager_based/velocity_motion_prior/assets/G1/G1.usd",
)


def get_attr(prim, name, default=None):
    attr = prim.GetAttribute(name)
    if attr and attr.HasAuthoredValue():
        return attr.Get()
    return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd", default=DEFAULT_USD)
    args = parser.parse_args()

    stage = Usd.Stage.Open(args.usd)
    print(f"USD: {args.usd}")
    print(f"defaultPrim: {stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None}")

    joints = []
    bodies = []
    roots = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(prim.GetName())
        if prim.IsA(UsdPhysics.Joint):
            jtype = prim.GetTypeName()
            if jtype == "PhysicsFixedJoint":
                joints.append((prim.GetName(), "fixed", None, None, None, None, None))
                continue
            lower = get_attr(prim, "physics:lowerLimit")
            upper = get_attr(prim, "physics:upperLimit")
            # drive API can be angular (revolute) or linear (prismatic)
            stiff = damp = maxf = None
            for dtype in ("angular", "linear"):
                s = get_attr(prim, f"drive:{dtype}:physics:stiffness")
                if s is not None:
                    stiff = s
                    damp = get_attr(prim, f"drive:{dtype}:physics:damping")
                    maxf = get_attr(prim, f"drive:{dtype}:physics:maxForce")
                    break
            joints.append((prim.GetName(), jtype, lower, upper, stiff, damp, maxf))

    print(f"\narticulation roots: {roots}")
    print(f"rigid bodies: {len(bodies)}")
    for b in bodies:
        print(f"  {b}")

    movable = [j for j in joints if j[1] not in ("fixed", "PhysicsFixedJoint")]
    print(f"\nphysics joints: {len(joints)} total, {len(movable)} movable")
    hdr = f"{'idx':>3} {'joint name':<32} {'type':<22} {'lower':>9} {'upper':>9} {'stiff':>8} {'damp':>7} {'maxF':>7}"
    print(hdr)
    print("-" * len(hdr))
    for i, (name, jtype, lo, hi, st, dp, mf) in enumerate(joints):
        fmt = lambda v: f"{v:9.3f}" if isinstance(v, float) else f"{'-':>9}"
        fmt2 = lambda v, w: f"{v:{w}.1f}" if isinstance(v, float) else f"{'-':>{w}}"
        print(f"{i:>3} {name:<32} {jtype:<22} {fmt(lo)} {fmt(hi)} {fmt2(st,8)} {fmt2(dp,7)} {fmt2(mf,7)}")


if __name__ == "__main__":
    main()
