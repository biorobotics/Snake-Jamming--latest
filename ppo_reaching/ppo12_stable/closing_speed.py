"""Closest-point approach penalties on the same STL hulls as the collision checker."""
import mujoco as mj
import numpy as np

PARAMETERS = {
    "influence_distance_m": 0.030,
    "safe_distance_m": 0.005,
    "reference_speed_m_s": 0.15,
    "scale_per_second": 8.0,
}


def pair_cost(gap, closing, mode, settings):
    influence = settings["influence_distance_m"]
    if gap >= influence:
        return 0.
    safe = settings["safe_distance_m"]
    speed = closing / settings["reference_speed_m_s"]
    if mode == "approach":
        w = np.clip((influence - gap) / (influence - safe), 0., 1.) ** 2
        return float(w * max(0., speed) ** 2)
    permitted = np.clip((gap - safe) / (influence - safe), 0., 1.)
    return float(max(0., speed - permitted) ** 2)


class ClosingSpeed:
    def __init__(self, model, settings):
        self.points = np.zeros(6)
        self.jacobian = np.zeros((3, model.nv))
        self.settings = settings

    def cost(self, env):
        model, data, geometry = env.m, env.d, env.geometry
        influence = self.settings["influence_distance_m"]
        delta = data.geom_xpos[geometry.robot, None, :] - data.geom_xpos[geometry.obstacles]
        lower_bound = np.linalg.norm(delta, axis=2) - geometry.robot_radii[:, None] - geometry.obstacle_radii
        total = 0.
        for i, j in zip(*np.where(lower_bound < influence)):
            robot = int(geometry.robot[i])
            obstacle = int(geometry.obstacles[j])
            gap = mj.mj_geomDistance(model, data, obstacle, robot, influence, self.points)
            if gap <= 1e-9 or gap >= influence:
                continue
            outward = (self.points[3:] - self.points[:3]) / gap
            mj.mj_jac(model, data, self.jacobian, None, self.points[3:], int(model.geom_bodyid[robot]))
            closing = -float(outward @ (self.jacobian @ data.qvel))
            total += pair_cost(gap, closing, self.settings["mode"], self.settings)
        return total * self.settings["scale_per_second"] * env.cfg["timestep"] * env.cfg["substeps"]
