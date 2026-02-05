try:
    # Third Party
    import isaacsim
except ImportError:
    pass

# Third Party
import torch
a = torch.zeros(4, device="cuda:0")

# Standard Library
import argparse
import os
import sys
parser = argparse.ArgumentParser()
parser.add_argument(
    "--headless_mode",
    type=str,
    default=None,
    help="To run headless, use one of [native, websocket], webrtc might not work.",
)
parser.add_argument(
    "--robot",
    type=str,
    default="lumi_w_robotiq.yml",
    help="robot configuration to load"
    )
parser.add_argument(
    "--external_asset_path",
    type=str,
    default=None,
    help="Path to external assets when loading an externally located robot",
)
parser.add_argument(
    "--external_robot_configs_path",
    type=str,
    default=None,
    help="Path to external robot config when loading an external robot",
)

parser.add_argument(
    "--visualize_spheres",
    action="store_true",
    help="When True, visualizes robot spheres",
    default=False,
)
parser.add_argument(
    "--reactive",
    action="store_true",
    help="When True, runs in reactive mode",
    default=False,
)

parser.add_argument(
    "--constrain_grasp_approach",
    action="store_true",
    help="When True, approaches grasp with fixed orientation and motion only along z axis.",
    default=False,
)

parser.add_argument(
    "--reach_partial_pose",
    nargs=6,
    metavar=("qx", "qy", "qz", "x", "y", "z"),
    help="Reach partial pose",
    type=float,
    default=None,
)
parser.add_argument(
    "--hold_partial_pose",
    nargs=6,
    metavar=("qx", "qy", "qz", "x", "y", "z"),
    help="Hold partial pose while moving to goal",
    type=float,
    default=None,
)
parser.add_argument(
    "--no_world_collision",
    action="store_true",
    help="Disable world collision checking (debug)",
    default=False,
)

args = parser.parse_args()

############################################################

# Third Party
from omni.isaac.kit import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": args.headless_mode is not None,
        "width": "1920",
        "height": "1080",
    }
)

# Standard Library
from typing import Dict

# Third Party
import carb
import numpy as np

# Ensure we can import Isaac Sim example utilities (e.g., add_extensions).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CUROBO_SRC_DIR = os.path.join(_THIS_DIR, "src")
if _CUROBO_SRC_DIR not in sys.path:
    sys.path.insert(0, _CUROBO_SRC_DIR)
_ISAAC_SIM_EXAMPLE_DIR = os.path.join(_THIS_DIR, "examples", "isaac_sim")
if _ISAAC_SIM_EXAMPLE_DIR not in sys.path:
    sys.path.append(_ISAAC_SIM_EXAMPLE_DIR)

from helper import add_extensions  # noqa: E402
from isaacsim.core.api.world.world import World
from isaacsim.core.api.objects import cuboid, sphere

ISAAC_SIM_45 = False
try:
    # isaac sim 2022.2
    from omni.isaac.urdf import _urdf  # type: ignore
except ImportError:
    try:
        # isaac sim 2023.1+
        from omni.importer.urdf import _urdf  # type: ignore
    except ImportError:
        # isaac sim 4.5+
        from isaacsim.asset.importer.urdf import _urdf  # type: ignore

        ISAAC_SIM_45 = True
from isaacsim.core.api.robots.robot import Robot

########### OV #################
from omni.isaac.core.utils.types import ArticulationAction

# CuRobo
# from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.geom.transform import pose_inverse, pose_multiply
from curobo.types.robot import JointState
from curobo.types.state import JointState
from curobo.util.logger import log_error, setup_curobo_logger
from curobo.util.usd_helper import UsdHelper, set_prim_transform
from curobo.util_file import (
    get_assets_path,
    get_filename,
    get_path_of_dir,
    get_robot_configs_path,
    get_world_configs_path,
    join_path,
    load_yaml,
)
from curobo.wrap.reacher.motion_gen import (
    MotionGen,
    MotionGenConfig,
    MotionGenPlanConfig,
    PoseCostMetric,
)

############################################################

def add_robot_to_scene_mod(
    robot_config: Dict,
    my_world: World,
    load_from_usd: bool = False,
    subroot: str = "",
    robot_name: str = "robot",
    position: np.array = np.array([0, 0, 0]),
    orientation: np.array = np.array([1.0, 0.0, 0.0, 0.0]),
    usd_path: str = "",
):

    if load_from_usd:
        import omni.usd

        stage = my_world.scene.stage if hasattr(my_world, "scene") else my_world.stage
        robot_root_path = "/World/Lumi"
        robot_prim = stage.DefinePrim(robot_root_path, "Xform")
        robot_prim.GetReferences().AddReference(usd_path)
        base_link_name = robot_config["kinematics"]["base_link"]
        base_prim = stage.GetPrimAtPath(robot_root_path + "/" + base_link_name)
        if not base_prim.IsValid():
            for prim in stage.Traverse():
                if prim.GetName() == base_link_name:
                    base_prim = prim
                    break
        if base_prim.IsValid():
            robot_base_path = base_prim.GetPath().pathString
        else:
            robot_base_path = robot_root_path

        robot_p = Robot(
            prim_path=robot_base_path,
            name=robot_name,
        )
        set_prim_transform(robot_prim, [position[0], position[1], position[2],
                                        orientation[0], orientation[1], orientation[2], orientation[3]])
        robot = my_world.scene.add(robot_p)
        if hasattr(my_world, "initialize_physics"):
            my_world.initialize_physics()
        if hasattr(robot, "initialize"):
            robot.initialize()
        return robot, robot_root_path

    urdf_interface = _urdf.acquire_urdf_interface()
    # Set the settings in the import config
    import_config = _urdf.ImportConfig()
    import_config.merge_fixed_joints = False
    import_config.convex_decomp = False
    import_config.fix_base = True
    import_config.make_default_prim = True
    import_config.self_collision = False
    import_config.create_physics_scene = True
    import_config.import_inertia_tensor = False
    import_config.default_drive_strength = 1047.19751
    import_config.default_position_drive_damping = 52.35988
    import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
    import_config.distance_scale = 1
    import_config.density = 0.0

    asset_path = get_assets_path()
    if (
        "external_asset_path" in robot_config["kinematics"]
        and robot_config["kinematics"]["external_asset_path"] is not None
    ):
        asset_path = robot_config["kinematics"]["external_asset_path"]
    full_path = join_path(asset_path, robot_config["kinematics"]["urdf_path"])
    robot_path = get_path_of_dir(full_path)
    filename = get_filename(full_path)
    if ISAAC_SIM_45:
        import omni.kit.commands
        import omni.usd

        root_path = robot_path
        file_name = filename
        dest_path = join_path(root_path, get_filename(file_name, remove_extension=True) + "_temp.usd")
        _result, robot_path_rel = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path="{}/{}".format(root_path, file_name),
            import_config=import_config,
            dest_path=dest_path,
        )
        stage = my_world.scene.stage if hasattr(my_world, "scene") else my_world.stage
        prim_path = omni.usd.get_stage_next_free_path(
            stage,
            str(stage.GetDefaultPrim().GetPath()) + robot_path_rel,
            False,
        )
        robot_prim = stage.OverridePrim(prim_path)
        robot_prim.GetReferences().AddReference(dest_path)
        robot_path = prim_path
    else:
        imported_robot = urdf_interface.parse_urdf(robot_path, filename, import_config)
        dest_path = subroot
        robot_path = urdf_interface.import_robot(
            robot_path,
            filename,
            imported_robot,
            import_config,
            dest_path,
        )

    base_link_name = robot_config["kinematics"]["base_link"]

    robot_p = Robot(
        prim_path=robot_path + "/" + base_link_name,
        name=robot_name,
    )

    robot_prim = robot_p.prim
    stage = robot_prim.GetStage()
    linkp = stage.GetPrimAtPath(robot_path)
    set_prim_transform(linkp, [position[0], position[1], position[2],
                               orientation[0], orientation[1], orientation[2], orientation[3]])

    robot = my_world.scene.add(robot_p)
    if ISAAC_SIM_45:
        # Newer Isaac Sim versions often require explicit init.
        if hasattr(my_world, "initialize_physics"):
            my_world.initialize_physics()
        if hasattr(robot, "initialize"):
            robot.initialize()
    return robot, robot_path

def main():
    # create a curobo motion gen instance:
    num_targets = 0
    # assuming obstacles are in objects_path:
    my_world = World(stage_units_in_meters=1.0)
    stage = my_world.stage

    xform = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(xform)
    stage.DefinePrim("/curobo", "Xform")
    stage = my_world.stage


    # Make a target to follow
    target = cuboid.VisualCuboid(
        "/World/target",
        # A reachable default target pose for LUMI base-at-origin setup:
        position=np.array([0.5, 0.0, 0.5]),
        orientation=np.array([0.0, 1.0, 0.0, 0.0]),
        color=np.array([1.0, 0, 0]),
        size=0.02,
    )

    setup_curobo_logger("warn")
    past_pose = None
    n_obstacle_cuboids = 30
    n_obstacle_mesh = 100

    # warmup curobo instance
    usd_help = UsdHelper()
    target_pose = None

    tensor_args = TensorDeviceType()
    robot_cfg_path = get_robot_configs_path()
    if args.external_robot_configs_path is not None:
        robot_cfg_path = args.external_robot_configs_path
    robot_cfg = load_yaml(join_path(robot_cfg_path, args.robot))["robot_cfg"]

    if args.external_asset_path is not None:
        robot_cfg["kinematics"]["external_asset_path"] = args.external_asset_path
    if args.external_robot_configs_path is not None:
        robot_cfg["kinematics"]["external_robot_configs_path"] = args.external_robot_configs_path
    j_names = robot_cfg["kinematics"]["cspace"]["joint_names"]
    default_config = robot_cfg["kinematics"]["cspace"]["retract_config"]

    robot, robot_prim_path = add_robot_to_scene_mod(robot_config=robot_cfg,
                                                    my_world=my_world,
                                                    position=np.array([0.0, 0.0, 0.4], float),
                                                    orientation=np.array([1.0, 0.0, 0.0, 0.0], float),
                                                    load_from_usd=True,
                                                    usd_path="/data/Final-Year-Project/usd/lumi_w_graph.usd",
                                                   )
    # Debug: print sim joint names and limits for mismatch checks
    try:
        print("[DEBUG] sim dof_names:", robot.dof_names)
        if hasattr(robot, "get_joint_limits"):
            print("[DEBUG] sim joint_limits (low/high):", robot.get_joint_limits())
    except Exception as e:
        print("[DEBUG] failed to read sim joint info:", e)

    articulation_controller = None
    sim_dof_names = list(robot.dof_names)
    sim_name_set = set(sim_dof_names)
    missing_in_sim = [n for n in j_names if n not in sim_name_set]
    if missing_in_sim:
        print("[ERROR] 以下关节在USD中不存在，导致规划关节维度不一致：", missing_in_sim)
        print("[ERROR] 请检查USD/URDF/robot_cfg是否一致，或改用匹配的robot配置文件。")
        simulation_app.close()
        return
    name_to_idx = {n: robot.get_dof_index(n) for n in sim_dof_names}
    idx_list_init = []
    init_positions = []
    for name, val in zip(j_names, default_config):
        idx_list_init.append(name_to_idx[name])
        init_positions.append(val)

    if args.no_world_collision:
        world_cfg = WorldConfig()
    else:
        world_cfg_table = WorldConfig.from_dict(
            load_yaml(join_path(get_world_configs_path(), "collision_table.yml"))
        )
        world_cfg_table.cuboid[0].pose[2] -= 0.02
        world_cfg1 = WorldConfig.from_dict(
            load_yaml(join_path(get_world_configs_path(), "collision_table.yml"))
        ).get_mesh_world()
        world_cfg1.mesh[0].name += "_mesh"
        world_cfg1.mesh[0].pose[2] = -10.5
        world_cfg = WorldConfig(cuboid=world_cfg_table.cuboid, mesh=world_cfg1.mesh)

    trajopt_dt = None
    optimize_dt = True
    trajopt_tsteps = 32
    trim_steps = None
    max_attempts = 2
    interpolation_dt = 0.05
    enable_finetune_trajopt = True
    if args.reactive:
        trajopt_tsteps = 40
        trajopt_dt = 0.04
        optimize_dt = False
        max_attempts = 1
        trim_steps = [1, None]
        interpolation_dt = trajopt_dt
        enable_finetune_trajopt = False
    # Disable self-collision to debug planning failures
    robot_cfg["kinematics"]["self_collision_ignore"] = {}
    robot_cfg["kinematics"]["self_collision_buffer"] = {}
    motion_gen_config = MotionGenConfig.load_from_robot_config(
        robot_cfg,
        world_cfg,
        tensor_args,
        collision_checker_type=CollisionCheckerType.MESH,
        num_trajopt_seeds=12,
        num_graph_seeds=12,
        interpolation_dt=interpolation_dt,
        collision_cache={"obb": n_obstacle_cuboids, "mesh": n_obstacle_mesh},
        optimize_dt=optimize_dt,
        trajopt_dt=trajopt_dt,
        trajopt_tsteps=trajopt_tsteps,
        trim_steps=trim_steps,
        self_collision_check=False,
        self_collision_opt=False,
        store_debug_in_result=True,
        store_trajopt_debug=True,
    )
    motion_gen = MotionGen(motion_gen_config)
    # Debug: print curobo joint names and limits
    curobo_limits = None
    try:
        print("[DEBUG] curobo joint_names:", motion_gen.kinematics.joint_names)
        curobo_limits = motion_gen.kinematics.get_joint_limits()
        print("[DEBUG] curobo joint_limits (low/high):", curobo_limits)
    except Exception as e:
        print("[DEBUG] failed to read curobo joint info:", e)
    if not args.reactive:
        print("warming up...")
        motion_gen.warmup(enable_graph=True, warmup_js_trajopt=False)

    print("Curobo is Ready")

    # Cache robot base pose in world to convert goals into robot base frame.
    base_world_pos, base_world_quat = robot.get_world_pose()
    base_world_pos_t = tensor_args.to_device(np.array(base_world_pos, dtype=np.float32)).unsqueeze(0)
    base_world_quat_t = tensor_args.to_device(np.array(base_world_quat, dtype=np.float32)).unsqueeze(0)
    base_inv_pos_t, base_inv_quat_t = pose_inverse(base_world_pos_t, base_world_quat_t)

    add_extensions(simulation_app, args.headless_mode)

    def sample_reachable_target(ee_pos=None, ee_quat=None):
        # Prefer sampling near current EE pose to keep goals reachable.
        if ee_pos is not None:
            jitter = np.array([0.12, 0.12, 0.12])
            pos = ee_pos + np.random.uniform(-jitter, jitter)
            pos[2] = max(pos[2], 0.25)
            quat = ee_quat if ee_quat is not None else np.array([1.0, 0.0, 0.0, 0.0])
            return pos, quat
        if curobo_limits is None:
            return np.array([0.4, 0.0, 0.4]), np.array([1.0, 0.0, 0.0, 0.0])
        low = curobo_limits.position[0]
        high = curobo_limits.position[1]
        span = high - low
        # keep samples away from limits to reduce IK/trajopt failures
        margin = 0.1
        sample_low = low + margin * span
        sample_high = high - margin * span
        q = sample_low + torch.rand_like(sample_low) * (sample_high - sample_low)
        state = motion_gen.kinematics.compute_kinematics_from_joint_position(q)
        pos = state.ee_position[0].detach().cpu().numpy()
        quat = state.ee_quaternion[0].detach().cpu().numpy()
        return pos, quat

    def set_new_target(ee_pos=None, ee_quat=None):
        pos, quat = sample_reachable_target(ee_pos, ee_quat)
        target.set_world_pose(position=pos, orientation=quat)
        return pos, quat

    plan_config = MotionGenPlanConfig(
        enable_graph=True,
        enable_graph_attempt=4,
        max_attempts=max_attempts,
        enable_finetune_trajopt=enable_finetune_trajopt,
        time_dilation_factor=0.5,
    )

    usd_help.load_stage(my_world.stage)
    if not args.no_world_collision:
        usd_help.add_world_to_stage(world_cfg, base_frame="/World")

    cmd_plan = None
    cmd_idx = 0
    my_world.scene.add_default_ground_plane()
    i = 0
    spheres = None
    past_cmd = None
    target_orientation = None
    past_orientation = None
    # Relax orientation: only constrain position (xyz), ignore rotation (rpy)
    pose_metric = PoseCostMetric(
        reach_partial_pose=True,
        reach_vec_weight=tensor_args.to_device([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    )
    reach_threshold = 0.05
    force_new_plan = True
    initialized = False
    printed_invalid_limits = False
    while simulation_app.is_running():
        my_world.step(render=True)
        if not my_world.is_playing():
            if i % 100 == 0:
                print("**** Click Play to start simulation *****")
            i += 1
            continue

        step_index = my_world.current_time_step_index

        if articulation_controller is None:
            # robot.initialize()
            articulation_controller = robot.get_articulation_controller()

        if initialized == False and step_index < 20:
            my_world.reset()
            robot._articulation_view.initialize()
            robot.set_joint_positions(init_positions, idx_list_init)

            robot._articulation_view.set_max_efforts(
                values=np.array([5000 for i in range(len(idx_list_init))]), joint_indices=idx_list_init
            )
            initialized = True
            print(f"initialized:{initialized}")
            # Debug: check for joint limit violations at start state
            if (not printed_invalid_limits) and curobo_limits is not None:
                sim_js = robot.get_joints_state()
                if sim_js is not None:
                    cu_js = JointState(
                        position=tensor_args.to_device(sim_js.positions),
                        velocity=tensor_args.to_device(sim_js.velocities),
                        acceleration=tensor_args.to_device(sim_js.velocities) * 0.0,
                        jerk=tensor_args.to_device(sim_js.velocities) * 0.0,
                        joint_names=robot.dof_names,
                    )
                    cu_js = cu_js.get_ordered_joint_state(motion_gen.kinematics.joint_names)
                    # JointLimits stores limits in position[0]=low, position[1]=high
                    low = curobo_limits.position[0]
                    high = curobo_limits.position[1]
                    pos = cu_js.position
                    bad_mask = (pos < low) | (pos > high)
                    if bad_mask.any():
                        bad_indices = bad_mask.nonzero(as_tuple=False).flatten().tolist()
                        bad_joints = [motion_gen.kinematics.joint_names[i] for i in bad_indices]
                        bad_vals = [float(pos[i].item()) for i in bad_indices]
                        bad_low = [float(low[i].item()) for i in bad_indices]
                        bad_high = [float(high[i].item()) for i in bad_indices]
                        print("[DEBUG] invalid start joints:", list(zip(bad_joints, bad_vals, bad_low, bad_high)))
                    else:
                        print("[DEBUG] start state within curobo limits")
                    printed_invalid_limits = True

        if step_index < 20:
            # Hold initial joint positions to avoid drift before planning starts
            robot.set_joint_positions(init_positions, idx_list_init)
            continue
        else:
            initialized = False

        # position and orientation of target virtual cube:
        cube_position, cube_orientation = target.get_world_pose()

        if past_pose is None:
            past_pose = cube_position
        if target_pose is None:
            target_pose = cube_position
        if target_orientation is None:
            target_orientation = cube_orientation
        if past_orientation is None:
            past_orientation = cube_orientation

        sim_js = robot.get_joints_state()
        if sim_js is None:
            print("sim_js is None")
            continue
        sim_js_names = robot.dof_names
        if np.any(np.isnan(sim_js.positions)):
            log_error("isaac sim has returned NAN joint position values.")
        cu_js = JointState(
            position=tensor_args.to_device(sim_js.positions),
            velocity=tensor_args.to_device(sim_js.velocities),  # * 0.0,
            acceleration=tensor_args.to_device(sim_js.velocities) * 0.0,
            jerk=tensor_args.to_device(sim_js.velocities) * 0.0,
            joint_names=sim_js_names,
        )

        if not args.reactive:
            cu_js.velocity *= 0.0
            cu_js.acceleration *= 0.0

        if args.reactive and past_cmd is not None:
            cu_js.position[:] = past_cmd.position
            cu_js.velocity[:] = past_cmd.velocity
            cu_js.acceleration[:] = past_cmd.acceleration
        cu_js = cu_js.get_ordered_joint_state(motion_gen.kinematics.joint_names)
        ee_state = motion_gen.kinematics.compute_kinematics_from_joint_state(cu_js)
        ee_position = ee_state.ee_position[0].detach().cpu().numpy()
        ee_quat = ee_state.ee_quaternion[0].detach().cpu().numpy()

        if args.visualize_spheres and step_index % 2 == 0:
            sph_list = motion_gen.kinematics.get_robot_as_spheres(cu_js.position)

            if spheres is None:
                spheres = []
                # create spheres:

                for si, s in enumerate(sph_list[0]):
                    sp = sphere.VisualSphere(
                        prim_path="/curobo/robot_sphere_" + str(si),
                        position=np.ravel(s.position),
                        radius=float(s.radius),
                        color=np.array([0, 0.8, 0.2]),
                    )
                    spheres.append(sp)
            else:
                for si, s in enumerate(sph_list[0]):
                    if not np.isnan(s.position[0]):
                        spheres[si].set_world_pose(position=np.ravel(s.position))
                        spheres[si].set_radius(float(s.radius))

        # If we reached the current target, move the cube to a new reachable point
        if cmd_plan is None and np.linalg.norm(ee_position - cube_position) < reach_threshold:
            set_new_target()
            force_new_plan = True
            cube_position, cube_orientation = target.get_world_pose()

        if force_new_plan:
            set_new_target(ee_position, ee_quat)
            cube_position, cube_orientation = target.get_world_pose()

        if (
            force_new_plan
            or
            (
                np.linalg.norm(cube_position - target_pose) > 1e-3
                or np.linalg.norm(cube_orientation - target_orientation) > 1e-3
            )
            and np.linalg.norm(past_pose - cube_position) == 0.0
            and np.linalg.norm(past_orientation - cube_orientation) == 0.0
        ):
            ee_translation_goal = cube_position
            ee_orientation_teleop_goal = cube_orientation
            goal_pos_t = tensor_args.to_device(ee_translation_goal).unsqueeze(0)
            goal_quat_t = tensor_args.to_device(ee_orientation_teleop_goal).unsqueeze(0)
            goal_pos_t, goal_quat_t = pose_multiply(
                base_inv_pos_t, base_inv_quat_t, goal_pos_t, goal_quat_t
            )
            ee_translation_goal = goal_pos_t.squeeze(0)
            ee_orientation_teleop_goal = goal_quat_t.squeeze(0)
            ik_goal = Pose(
                position=ee_translation_goal,
                quaternion=ee_orientation_teleop_goal,
            )
            plan_config.pose_cost_metric = pose_metric
            result = motion_gen.plan_single(cu_js.unsqueeze(0), ik_goal, plan_config)
            succ = result.success.item()
            print(f"succ:{succ}")
            if succ:
                num_targets += 1
                cmd_plan = result.get_interpolated_plan()
                cmd_plan = motion_gen.get_full_js(cmd_plan)
                # get only joint names that are in both:
                idx_list = []
                common_js_names = []
                for x in sim_js_names:
                    if x in cmd_plan.joint_names:
                        idx_list.append(robot.get_dof_index(x))
                        common_js_names.append(x)

                cmd_plan = cmd_plan.get_ordered_joint_state(common_js_names)

                cmd_idx = 0

            else:
                carb.log_warn("Plan did not converge to a solution: " + str(result.status))
                try:
                    print(
                        "[DEBUG] valid_query:",
                        result.valid_query,
                        "attempts:",
                        result.attempts,
                        "trajopt_attempts:",
                        result.trajopt_attempts,
                    )
                    if result.debug_info is not None:
                        traj = result.debug_info.get("trajopt_result", None)
                        finetune = result.debug_info.get("finetune_trajopt_result", None)
                        if traj is not None:
                            succ_cnt = int(torch.count_nonzero(traj.success).item())
                            print("[DEBUG] trajopt_success:", succ_cnt)
                            if traj.position_error is not None:
                                print("[DEBUG] trajopt_pos_err:", traj.position_error.detach().cpu().tolist())
                            if traj.rotation_error is not None:
                                print("[DEBUG] trajopt_rot_err:", traj.rotation_error.detach().cpu().tolist())
                            if traj.cspace_error is not None:
                                print("[DEBUG] trajopt_cspace_err:", traj.cspace_error.detach().cpu().tolist())
                            if traj.optimized_dt is not None:
                                print("[DEBUG] trajopt_dt:", traj.optimized_dt.detach().cpu().tolist())
                            if traj.debug_info is not None and "dt_exception" in traj.debug_info:
                                print("[DEBUG] trajopt_dt_exception:", traj.debug_info["dt_exception"])
                        if finetune is not None:
                            succ_cnt = int(torch.count_nonzero(finetune.success).item())
                            print("[DEBUG] finetune_success:", succ_cnt)
                            if finetune.position_error is not None:
                                print(
                                    "[DEBUG] finetune_pos_err:",
                                    finetune.position_error.detach().cpu().tolist(),
                                )
                            if finetune.rotation_error is not None:
                                print(
                                    "[DEBUG] finetune_rot_err:",
                                    finetune.rotation_error.detach().cpu().tolist(),
                                )
                            if finetune.cspace_error is not None:
                                print(
                                    "[DEBUG] finetune_cspace_err:",
                                    finetune.cspace_error.detach().cpu().tolist(),
                                )
                            if finetune.optimized_dt is not None:
                                print("[DEBUG] finetune_dt:", finetune.optimized_dt.detach().cpu().tolist())
                            if finetune.debug_info is not None and "dt_exception" in finetune.debug_info:
                                print("[DEBUG] finetune_dt_exception:", finetune.debug_info["dt_exception"])
                except Exception as e:
                    print("[DEBUG] failed to dump debug info:", e)
                # Resample a new nearby reachable target and retry next tick
                set_new_target(ee_position, ee_quat)
                force_new_plan = True
            target_pose = cube_position
            target_orientation = cube_orientation
            force_new_plan = False
        past_pose = cube_position
        past_orientation = cube_orientation
        if cmd_plan is not None:
            cmd_state = cmd_plan[cmd_idx]
            past_cmd = cmd_state.clone()
            # get full dof state
            art_action = ArticulationAction(
                cmd_state.position.cpu().numpy(),
                cmd_state.velocity.cpu().numpy(),
                joint_indices=idx_list,
            )
            # set desired joint angles obtained from IK:
            articulation_controller.apply_action(art_action)
            cmd_idx += 1
            for _ in range(2):
                my_world.step(render=False)
            if cmd_idx >= len(cmd_plan.position):
                cmd_idx = 0
                cmd_plan = None
                past_cmd = None
    simulation_app.close()


if __name__ == "__main__":
    main()
