# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-Navigation-v0: drive the base to a goal pose among obstacles, and stop there.

Task 4 of the HSRLab benchmark, deliberately simple: it exists to validate the
mobile half of the robot before MobilePickPlace combines it with the arm, not
to propose a navigation method.

- **Base**: omnidirectional, commanded as body-frame (vx, vy, wz) through the
  odom joints (hsrlab.mdp.actions). The HSR's real base is a steerable
  differential drive; the planar-joint model is a known simplification
  (internal note known_issues).
- **Goal**: an (x, y, yaw) pose 1.5-3.0 m from the start, clear of obstacles.
- **Obstacles**: three kinematic boxes scattered around the start each episode.
- **Success**: within 10 cm and 0.15 rad of the goal pose AND stopped, for 0.5 s.
- **Collision**: filtered contact between base_link and any obstacle ends the episode.

The arm is held at the home pose throughout. Success does not terminate the
episode (see hsrlab.mdp.navigation).
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import hsrlab.mdp as mdp
from hsrlab.robots import hsr as H
from hsrlab.tasks.manager_based.reach.reach_env_cfg import HSRPhysicsCfg

OBSTACLE_NAMES = ["obstacle_0", "obstacle_1", "obstacle_2"]
OBSTACLE_SIZE = (0.40, 0.40, 0.60)
ARENA_HALF_EXTENT = 2.5
"""Obstacles are scattered in a 5 x 5 m square centred on the start."""

NAV_CRITERIA = dict(
    position_tolerance=0.10,
    yaw_tolerance=0.15,
    stop_speed=0.05,
    stop_yaw_rate=0.10,
    stable_steps=30,
    collision_force=1.0,
)

BASE_MAX_LIN_VEL = 0.3
BASE_MAX_ANG_VEL = 0.6


def _obstacle_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name.capitalize(),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 3.0, OBSTACLE_SIZE[2] / 2), rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.CuboidCfg(
            size=OBSTACLE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=20.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35)),
        ),
    )


@configclass
class NavigationSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.95), intensity=2500.0),
    )
    robot: ArticulationCfg = MISSING
    obstacle_0: RigidObjectCfg = _obstacle_cfg("obstacle_0")
    obstacle_1: RigidObjectCfg = _obstacle_cfg("obstacle_1")
    obstacle_2: RigidObjectCfg = _obstacle_cfg("obstacle_2")
    base_contact: ContactSensorCfg = MISSING


@configclass
class ActionsCfg:
    base_velocity = mdp.HSRBaseVelocityActionCfg(
        asset_name="robot", joint_names=H.BASE_JOINTS,
        max_lin_vel=BASE_MAX_LIN_VEL, max_ang_vel=BASE_MAX_ANG_VEL,
    )


@configclass
class CommandsCfg:
    nav_goal = mdp.NavGoalCommandCfg(
        resampling_time_range=(1.0e6, 1.0e6),
        debug_vis=True,
        base_joint_names=H.BASE_JOINTS,
        obstacle_names=OBSTACLE_NAMES,
        distance_range=(1.5, 3.0),
        obstacle_clearance=0.7,
        position_tolerance=NAV_CRITERIA["position_tolerance"],
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Localization (goal in base frame), odometry, laser-derived obstacle positions, last action."""

        goal = ObsTerm(func=mdp.goal_in_base_frame, noise=Unoise(n_min=-0.01, n_max=0.01))
        base_velocity = ObsTerm(func=mdp.base_velocity_b, noise=Unoise(n_min=-0.02, n_max=0.02))
        obstacles = ObsTerm(func=mdp.obstacles_in_base_frame, noise=Unoise(n_min=-0.02, n_max=0.02))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        base_pose = ObsTerm(func=mdp.base_pose_e)
        obstacles = ObsTerm(func=mdp.obstacle_positions_flat)
        flags = ObsTerm(func=mdp.nav_stage_flags)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    # Start heading within +/-pi/2 (see NavGoalCommandCfg.yaw_range): odom_t_joint is bounded at +/-pi,
    # and scripted validation found 5 of 20 trials parked on the goal position, unable to turn across
    # the limit to the goal heading.
    reset_base = EventTerm(func=mdp.reset_base_pose, mode="reset",
                           params={"joint_names": H.BASE_JOINTS, "yaw_range": (-1.5708, 1.5708)})
    reset_obstacles = EventTerm(
        func=mdp.reset_obstacles, mode="reset",
        params={"names": OBSTACLE_NAMES, "half_extent": ARENA_HALF_EXTENT,
                "min_start_distance": 0.8, "min_separation": 0.9},
    )


@configclass
class RewardsCfg:
    """Per-second weights (Isaac Lab multiplies by the 1/60 s step)."""

    distance = RewTerm(func=mdp.nav_distance, weight=-1.0)
    distance_coarse = RewTerm(func=mdp.nav_distance_tanh, weight=2.0, params={"std": 1.0})
    distance_fine = RewTerm(func=mdp.nav_distance_tanh, weight=4.0, params={"std": 0.2})
    heading = RewTerm(func=mdp.nav_heading_near_goal, weight=3.0, params={"std": 0.3, "radius": 0.3})
    stopped_at_goal = RewTerm(func=mdp.nav_stopped_at_goal, weight=20.0)
    success_bonus = RewTerm(func=mdp.nav_progress, weight=100.0)
    obstacle_proximity = RewTerm(func=mdp.nav_obstacle_proximity, weight=-2.0, params={"radius": 0.6})
    collision = RewTerm(func=mdp.nav_collision, weight=-300.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    collision = DoneTerm(func=mdp.nav_collision)


@configclass
class HSRNavigationEnvCfg(ManagerBasedRLEnvCfg):
    scene: NavigationSceneCfg = NavigationSceneCfg(num_envs=512, env_spacing=7.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 25.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = HSRPhysicsCfg()
        self.viewer.eye = (5.0, -5.0, 4.5)
        self.viewer.lookat = (0.0, 0.0, 0.3)
        self.nav_criteria = dict(NAV_CRITERIA)
        self.obstacle_names = list(OBSTACLE_NAMES)
        self.scene.robot = H.hsr_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot", contact_report_bodies=["base_link"])
        self.scene.base_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS["base_link"],
            filter_prim_paths_expr=["{ENV_REGEX_NS}/" + name.capitalize() for name in OBSTACLE_NAMES],
            update_period=0.0,
            history_length=1,
        )


@configclass
class HSRNavigationEnvCfg_PLAY(HSRNavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
