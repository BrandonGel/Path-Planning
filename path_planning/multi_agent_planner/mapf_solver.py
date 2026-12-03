from path_planning.agent import Agent
from path_planning.multi_agent_planner.centralized.cbs.cbs import Environment, CBS
from path_planning.multi_agent_planner.centralized.icbs.icbs import IEnvironment, ICBS
from path_planning.multi_agent_planner.centralized.lacam.lacam import LaCAM
from path_planning.multi_agent_planner.centralized.lacam.lacam_random import LaCAM as LaCAM_random
from path_planning.multi_agent_planner.centralized.sipp.sipp import SippPlanner
from path_planning.multi_agent_planner.centralized.ccbs.ccbs import CCBS, Environment as CCBS_Environment
from path_planning.multi_agent_planner.centralized.lacam.utility import set_starts_goals_config, is_valid_mapf_solution
from typing import List, Tuple
import numpy as np
import time
from path_planning.utils.checker import _xyz, check_collision, check_collision_bodies
from path_planning.utils.util import agents_yaml_to_roadmap_frame

#: The solvers ``solve_mapf`` runs (the Neural-ATTF planners are MAPD planners: see ``solve_mapd``).
MAPF_SOLVERS = ("cbs", "icbs", "ccbs", "sipp", "lacam", "lacam_random")
#: The lifelong MAPD planners ``solve_mapd`` runs (``mapf_solver_name``; default ``neural_attf``).
MAPD_SOLVERS = ("neural_attf", "continuous_neural_attf", "token_passing", "cplp")
#: Solvers that take ``Agent`` bodies from the agent dicts.
BODY_SOLVERS = ("cbs", "icbs", "ccbs", "sipp", "continuous_neural_attf")
#: Solvers restricted to point particles (agent_radius 0, no ``"agent"``): LaCAM.
POINT_SOLVERS = ("lacam", "lacam_random")
#: Of the body solvers, the ones that plan in continuous time: their bodies also carry the speed.
TIMED_SOLVERS = ("ccbs", "sipp", "continuous_neural_attf")


def solver_supports(mapf_solver_name: str, agent_radius: float, agent_velocity: float, road_map_type: str) -> bool:
    """Whether ``mapf_solver_name`` can run this setting, so batch scripts can skip the ones it cannot:
    LaCAM plans point particles on a grid in unit steps; CBS / ICBS plan in unit steps (no velocity);
    CCBS needs a body."""
    if mapf_solver_name in POINT_SOLVERS:
        return agent_radius == 0.0 and agent_velocity == 0.0 and road_map_type == "grid"
    if mapf_solver_name in ("cbs", "icbs"):
        return agent_velocity == 0.0
    if mapf_solver_name == "ccbs":
        return agent_radius > 0.0
    return True


def config_agent(mapf_solver_config: dict, mapf_solver_name: str):
    """The ``Agent`` every agent of ``mapf_solver_name`` gets unless its dict carries its own: the config's
    ``"agent"`` (any shape), else a disc / sphere of ``agent_radius`` (with the optional ``agent_clearance``
    buffer and ``agent_max_rotation``: a finite rate makes it turn before changing direction), else None
    (point particles). Continuous-time solvers also get the speed ``agent_velocity`` (0 or None: one time
    unit per move) unless the config's ``"agent"`` already has one."""
    agent_radius = mapf_solver_config.get("agent_radius") or 0.0
    body = mapf_solver_config.get("agent") or (
        Agent(agent_radius, max_rotation=mapf_solver_config.get("agent_max_rotation"), type="disc",
              clearance=float(mapf_solver_config.get("agent_clearance", 0.0))) if agent_radius > 0 else None)
    velocity = mapf_solver_config.get("agent_velocity")
    if body is not None and mapf_solver_name in TIMED_SOLVERS and body.max_speed is None and velocity:
        body = body.replace(max_speed=float(velocity))
    return body


def preprocess_disks(map_, agents: list, mapf_solver_config: dict):
    """The config's ``preprocess_disk_collision`` option: sweep the roadmap once for the fleet before
    planning (``GraphSampler.preprocess_disk_collision``, as CPLP preprocesses its graph), so the planner
    looks its roadmap moves and waits up. Plans are the same with it on or off. The fleet must be equal
    discs (one radius, clearance and speed). Returns the build time in seconds (None: option off).

    ``"exact"`` instead of True: the table also holds CPLP's pairwise intervals (exactly when two discs on
    two moves meet), and SIPP and continuous Neural-ATTF plan with them (:func:`exact_edges`). Plans
    then differ: an edge is no longer closed whenever another disc is near any part of it."""
    mode = mapf_solver_config.get("preprocess_disk_collision")
    if not mode:
        return None
    if mode is not True and mode != "exact":
        raise ValueError(f"preprocess_disk_collision must be True or 'exact', got {mode!r}")
    return map_.preprocess_disk_collision([a.get("agent") for a in agents], exact=mode == "exact").build_time


def exact_edges(mapf_solver_config: dict) -> bool:
    """Whether SIPP plans disc agents with exact pairwise intervals: ``sipp_exact_edges``, or
    ``preprocess_disk_collision: "exact"`` (which also precomputes them)."""
    return bool(mapf_solver_config.get("sipp_exact_edges")) or mapf_solver_config.get("preprocess_disk_collision") == "exact"


def with_bodies(agents: list, mapf_solver_config: dict, mapf_solver_name: str) -> list:
    """``agents`` with the config's body (:func:`config_agent`) added to every dict without an ``"agent"``,
    for the solvers that take bodies; unchanged otherwise."""
    body = config_agent(mapf_solver_config, mapf_solver_name)
    if body is None or mapf_solver_name not in BODY_SOLVERS:
        return agents
    return [{"agent": body, **a} for a in agents]


def _bodies_of(agents: list) -> dict | None:
    """``{name: Agent}`` when the agents carry bodies, else None (point particles)."""
    bodies = {a["name"]: a.get("agent") for a in agents}
    return bodies if any(b is not None for b in bodies.values()) else None


def _snap_agents_to_nodes(map_, agents_rt):
    """Snap each agent's start/goal to the nearest roadmap node.

    Topology-rebuilding roadmaps (cdt/rrg) and some prm builds do not include the
    requested start/goal as nodes, so a point that isn't a node would make SIPP
    KeyError on ``sipp_graph[start]`` and make CBS/ICBS fail instantly (no neighbors
    from an off-node state). The nearest node is typically <1 cell away. Points that
    are already nodes are left untouched (grid/halton), so this is a no-op there.
    """

    nodes = getattr(map_, "nodes", None)
    if not nodes:
        return agents_rt
    nidx = getattr(map_, "pos_index_dict", {})
    pts = [tuple(float(c) for c in n.current) for n in nodes]
    kdt = None

    def snap(p):
        nonlocal kdt
        p = tuple(float(x) for x in p)
        if p in nidx:
            return p
        if kdt is None:
            from scipy.spatial import KDTree
            kdt = KDTree(pts)
        return pts[int(kdt.query(np.asarray(p))[1])]

    return [{**a, "start": snap(a["start"]), "goal": snap(a["goal"])} for a in agents_rt]


def _agents_off_nodes(map_, agents_rt) -> List[str]:
    """Return a description of every agent start/goal that is not an exact roadmap node."""

    nidx = getattr(map_, "pos_index_dict", {}) or {}
    off = []
    for a in agents_rt:
        s = tuple(float(x) for x in a["start"])
        g = tuple(float(x) for x in a["goal"])
        if s not in nidx:
            off.append(f"{a.get('name', 'agent')} start {s}")
        if g not in nidx:
            off.append(f"{a.get('name', 'agent')} goal {g}")
    return off


def solve_mapf(map_, agents,mapf_solver_config:dict) -> Tuple[dict, float]:
    mapf_solver_name = mapf_solver_config['mapf_solver_name'].lower()
    agent_radius = mapf_solver_config['agent_radius']
    time_limit = mapf_solver_config['time_limit']
    max_iterations = mapf_solver_config['max_iterations']
    heuristic_type = mapf_solver_config['heuristic_type']
    # YAML stores world starts/goals. Convert them into the roadmap's native node
    # frame so the start/goal coincide with actual nodes: discrete/grid maps key
    # nodes by integer cell indices, continuous maps by world coords.
    # agents_yaml_to_roadmap_frame already dispatches on use_discrete_space, so call
    # it unconditionally. (Previously discrete mode passed world ".5" cell-center
    # coords through unchanged; those don't match the integer-index grid nodes, so
    # SIPP KeyErrored on sipp_graph[start] and CBS/ICBS silently failed instantly.)
    agents_rt = agents_yaml_to_roadmap_frame(map_, agents)
    if mapf_solver_name == 'sipp':
        # SIPP runs on the instance's true start/goal nodes only. Snapping to the nearest
        # node silently changes the instance, and on pruned roadmaps it can land on an
        # isolated node or merge two agents onto one node, so an off-node start/goal is
        # reported as a failure (with the reason) instead of being patched over. Roadmaps
        # generated from the instance embed every start/goal as a node, so this only
        # triggers when the roadmap and the instance are out of sync.
        off_nodes = _agents_off_nodes(map_, agents_rt)
        if off_nodes:
            solution_info = {
                "success": False,
                "runtime": 0.0,
                "total_iterations": 0,
                "low_level_iterations": 0,
                "failure_reason": "start/goal not a roadmap node: " + "; ".join(off_nodes),
            }
            solution_info = check_solution_collision({}, agent_radius, solution_info)
            return summarize_solution({}, solution_info, mapf_solver_config, map_,
                                      _bodies_of(with_bodies(agents_rt, mapf_solver_config, mapf_solver_name)))
    else:
        # cdt/rrg/prm roadmaps may not include the exact start/goal as nodes; snap to the
        # nearest node so CBS/ICBS/LaCAM/CCBS have an on-node start/goal. No-op for
        # grid/halton where they already are nodes.
        agents_rt = _snap_agents_to_nodes(map_, agents_rt)
    # Low-level A* (inside CBS/ICBS) may need a larger budget than the high-level CBS iteration cap,
    # especially once constraints are introduced (time-expanded state space).
    num_nodes = len(getattr(map_, "nodes", []))
    low_level_astar_max_iterations = max(int(max_iterations or 0), num_nodes * 5, 10000)   # None: no cap given
    low_level_cap = mapf_solver_config.get("low_level_astar_max_iterations")
    if low_level_cap is not None:
        low_level_astar_max_iterations = min(low_level_astar_max_iterations, int(low_level_cap))

    if mapf_solver_name in POINT_SOLVERS and (
            (mapf_solver_config.get("agent_radius") or 0.0) > 0 or mapf_solver_config.get("agent") is not None
            or any(a.get("agent") is not None for a in agents_rt)):
        raise ValueError(f"{mapf_solver_name} plans point particles only: use agent_radius 0 and no agent bodies")
    # The body goes in each agent's dict (agent dicts may carry their own); see config_agent.
    agents_rt = with_bodies(agents_rt, mapf_solver_config, mapf_solver_name)
    bodies = _bodies_of(agents_rt)
    preprocess_time = preprocess_disks(map_, agents_rt, mapf_solver_config)

    if mapf_solver_name in ('cbs', 'icbs'):
        env = (Environment if mapf_solver_name == 'cbs' else IEnvironment)(
            map_,
            agents_rt,
            astar_max_iterations=low_level_astar_max_iterations,
            heuristic_type=heuristic_type,
            move_parked_agents=bool(mapf_solver_config.get("move_parked_agents", True)),
            conflict_span=mapf_solver_config.get("conflict_span", "window"),        # agents with bodies: "window" | "step"
            goal_conflicts=bool(mapf_solver_config.get("goal_conflicts", False)),   # agents with bodies
        )
    if mapf_solver_name == 'cbs':
        solution, solution_info = CBS(env, time_limit=time_limit, max_iterations=max_iterations, verbose=False).search()
    elif mapf_solver_name == 'icbs':
        icbs = ICBS(
            env,
            time_limit=time_limit,
            max_iterations=max_iterations,
            verbose=False,
            disjoint=bool(mapf_solver_config.get("icbs_disjoint", False)),          # point agents only
            merge_bound=mapf_solver_config.get("icbs_merge_bound"),                 # point agents only; None: no meta-agents
        )
        solution, solution_info = icbs.search()
    elif mapf_solver_name in POINT_SOLVERS:
        # Point particles on the roadmap (one vertex per agent per step); checked for vertex and swap
        # conflicts and roadmap moves by LaCAM's own validator (the disc / body checks do not apply).
        starts, goals = set_starts_goals_config(
            [a["start"] for a in agents_rt],
            [a["goal"] for a in agents_rt],
            map_,
        )
        planner = LaCAM() if mapf_solver_name == 'lacam' else LaCAM_random()
        solution_config = planner.solve(map_, starts, goals,seed=0,time_limit_ms=1000*time_limit,max_iterations=max_iterations,verbose=0)
        solution, solution_info = planner.get_solution_dict(solution_config, [a["name"] for a in agents_rt])
        solution_info["collision"] = False
        if solution and not is_valid_mapf_solution(map_, starts, goals, solution_config):
            solution_info.update(success=False, collision=True)
        summary = summarize_solution(solution, solution_info, mapf_solver_config, map_)
        return summary
    elif mapf_solver_name == 'sipp':
        dynamic_obstacles = dict()
        sipp_planner = SippPlanner(map_, agents_rt, dynamic_obstacles=dynamic_obstacles, heuristic_type=heuristic_type,
                                   time_limit=time_limit, max_iterations=max_iterations,
                                   exact_vertices=bool(mapf_solver_config.get("sipp_exact_vertices", False)),
                                   exact_edges=exact_edges(mapf_solver_config))
        solution,solution_info = sipp_planner.compute_plan()
    elif mapf_solver_name == 'ccbs':
        # One solver with switches: ccbs_use_cardinal (cardinal conflicts first), ccbs_disjoint, ccbs_hlh.
        env = CCBS_Environment(map_, agents_rt)
        ccbs = CCBS(
            env,
            time_limit=time_limit,
            max_iterations=max_iterations,
            verbose=False,
            use_cardinal=bool(mapf_solver_config.get("ccbs_use_cardinal", False)),
            disjoint=bool(mapf_solver_config.get("ccbs_disjoint", False)),
            hlh=mapf_solver_config.get("ccbs_hlh"),                                 # None | "lp" | "greedy"; needs cardinal
        )
        solution, solution_info = ccbs.search()
    else:
        raise ValueError(f"Invalid algorithm: {mapf_solver_name}")
    solution_info = check_solution_collision(solution, agent_radius, solution_info, bodies, map_)
    summary = summarize_solution(solution, solution_info, mapf_solver_config, map_, bodies)
    if preprocess_time is not None:
        summary["preprocess_time"] = preprocess_time
    return summary


def solve_mapd(map_, agents, tasks, non_task_endpoints, mapf_solver_config: dict, rng=None) -> dict:
    """Life-long MAPD, executed by the MAPD environment (``path_planning.envs.mapd``: ``MAPDParallelEnv``),
    with ``mapf_solver_name`` (see ``MAPD_SOLVERS``): ``"neural_attf"`` (default; ``NeuralATTFPolicy``:
    Neural-ATTF's token passing on a grid for point particles; ``neural_attf_options`` = more ``NeuralATTF``
    keyword arguments, e.g. ``encoder`` + ``grid_overlay``) or ``"continuous_neural_attf"``
    (``ContinuousNeuralATTFPolicy``: the same token passing with a continuous-time SIPP low level, for
    points or agents with bodies on any roadmap; ``continuous_neural_attf_options``) or ``"token_passing"`` (``TokenPassingPolicy``: Lodz97's
    TP / k-TP / p-TP, and TPTS with ``task_swaps``; point agents on a grid; ``token_passing_options`` = its
    ``k``, ``p_max``, ``pd``, ``p_iter``, ``task_swaps``, ``replan_every_k_delays``, ...) or ``"cplp"``
    (``CPLPPolicy``: Combrink et al.'s continuous-time prioritised planner for equal discs; ``cplp_options`` =
    its ``radius`` (point agents), ``speed``, ``delta``, ``ccbs_time_limit``, ``clearance_margin``).

    Inputs are in the roadmap frame (see ``util.mapd_agents_to_roadmap_frame`` / ``points_to_roadmap_frame``):
    ``agents`` (``name``, ``start``, optionally ``yaw``, their own ``"agent"`` and ``type``), ``tasks`` and
    the parking spots ``non_task_endpoints``. ``tasks`` is a list of dicts with ``task_name``,
    ``start_time`` and ``waypoints`` (world coordinates or the roadmap frame; wrapped with
    ``TaskGenerator.from_list``), or a
    ``TaskGenerator`` (``path_planning/tasks``), which creates the tasks as the run goes and says when
    it is finished (its ``mode``); the run uses a copy, so the caller's generator is left as it was (the
    tasks created are in the summary's ``tasks_created``). Config keys: the body as for ``solve_mapf``
    (``agent`` / ``agent_radius`` / ``agent_velocity`` / ``agent_clearance``; ``"neural_attf"``, a grid
    planner for point particles, raises for bodies or a continuous roadmap), ``heuristic_type`` (default "euclidean"), ``horizon`` (ticks, default 2000),
    ``time_limit`` (wall seconds; default none), ``timestep_duration`` (default 1), ``delay_probability``
    (default 0), scheduled delays (``delay_times``, or ``n_delays_per_agent`` with ``delay_interval``: see
    ``MAPDParallelEnv``), ``seed`` (default 0; or pass ``rng``, a ``random.Random``, which then seeds the
    delays) and ``preprocess_disk_collision`` (default False; also a ``solve_mapf`` key: sweep the roadmap once for a
    fleet of equal discs before planning, see :func:`preprocess_disks`; ``preprocess_time`` in the summary;
    ``"exact"``: with exact pairwise intervals, which SIPP then plans with, as ``sipp_exact_edges`` alone does).

    A task counts as completed on the tick its agent reaches the last waypoint (the environment's rule).

    Returns a summary like ``solve_mapf``'s: ``schedule`` (the executed paths), costs, ``completed_tasks``,
    ``n_tasks`` (tasks created), ``target_tasks`` (how many finish the run; None: endless),
    ``completed_tasks_times``, ``n_replans``, SIPP effort, ``runtime`` (wall) and ``algo_time`` (planner),
    ``success`` (the target reached, or for an endless stream the run got to its horizon or time limit;
    collision-free) and ``collision`` from the exact check, plus the environment's ``task_stats``."""
    from path_planning.envs.mapd.env import MAPDParallelEnv
    from path_planning.envs.mapd.policies.continuous_neural_attf import ContinuousNeuralATTFPolicy
    from path_planning.envs.mapd.policies.neural_attf import NeuralATTFPolicy
    from path_planning.envs.mapd.policies.cplp import CPLPPolicy
    from path_planning.envs.mapd.policies.token_passing import TokenPassingPolicy

    name = mapf_solver_config.get("mapf_solver_name", "neural_attf")
    if name not in MAPD_SOLVERS:
        raise ValueError(f"solve_mapd: mapf_solver_name must be one of {MAPD_SOLVERS}, got {name!r}")
    if name == "neural_attf":
        why = ("agent bodies" if (mapf_solver_config.get("agent") is not None
                                  or (mapf_solver_config.get("agent_radius") or 0.0) > 0
                                  or any(a.get("agent") is not None for a in agents)) else
               "a continuous roadmap" if not getattr(map_, "use_discrete_space", False) else
               'low_level "sipp"' if mapf_solver_config.get("low_level") == "sipp" else None)
        if why:
            raise ValueError(f'solve_mapd: "neural_attf" plans point particles on a grid, not {why}: use '
                             'mapf_solver_name "continuous_neural_attf"')
    agents = with_bodies(list(agents), mapf_solver_config, name)
    dt = float(mapf_solver_config.get("timestep_duration", 1.0))
    horizon = int(mapf_solver_config.get("horizon", 2000))
    time_limit = mapf_solver_config.get("time_limit") or float("inf")
    seed = rng.getrandbits(32) if rng is not None else int(mapf_solver_config.get("seed", 0))
    preprocess_time = preprocess_disks(map_, agents, mapf_solver_config)
    env = MAPDParallelEnv(map_, tasks, agents=agents, parking=non_task_endpoints,
                          config={"dt": dt, "horizon": horizon, "seed": seed, "observations": "none",
                                  "delay_probability": float(mapf_solver_config.get("delay_probability", 0.0)),
                                  **{key: mapf_solver_config[key] for key in ("delay_times", "n_delays_per_agent",
                                                                              "delay_interval")
                                     if mapf_solver_config.get(key) is not None}})
    if name == "cplp":
        policy = CPLPPolicy(map_, agents, non_task_endpoints,
                            **{"dt": dt, "seed": seed, **mapf_solver_config.get("cplp_options", {})})
    elif name == "token_passing":
        policy = TokenPassingPolicy(map_, agents, non_task_endpoints,
                                    **{"seed": seed, **mapf_solver_config.get("token_passing_options", {})})
    elif name == "continuous_neural_attf":
        policy = ContinuousNeuralATTFPolicy(
            map_, agents, non_task_endpoints, heuristic_type=mapf_solver_config.get("heuristic_type", "euclidean"),
            timestep_duration=dt, **{"exact_edges": exact_edges(mapf_solver_config),
                                     **mapf_solver_config.get("continuous_neural_attf_options", {})})
    else:
        policy = NeuralATTFPolicy(map_, agents, non_task_endpoints,
                                  heuristic_type=mapf_solver_config.get("heuristic_type", "euclidean"),
                                  **mapf_solver_config.get("neural_attf_options", {}))
    st = time.perf_counter()
    obs, infos = env.reset(seed=seed)
    while env.agents and time.perf_counter() - st < time_limit:
        obs, _, _, _, infos = env.step(policy.act(obs, infos, env.world()))
    extra = {**policy.stats(), "runtime": time.perf_counter() - st, "tasks_created": list(env.generator.created)}
    if preprocess_time is not None:
        extra["preprocess_time"] = preprocess_time
    config = {"mapf_solver_name": name, "agent_radius": 0.0, "agent_velocity": 0.0, "time_limit": None,
              "max_iterations": None, "heuristic_type": "euclidean", **mapf_solver_config}
    return env.summary(extra, config)


def computer_solution_cost(solution:dict):
    cost_dict = {}
    flowtime = 0
    total_travel_time = 0
    total_wait_time = 0
    makespan = 0
    success = True if solution is not None and solution != {} and solution != False else False
    if success:
        for agent, path in solution.items():
            path_array = np.array([_xyz(p) for p in path], dtype=float)  # (N, D): positions only, not yaw / pitch
            dist_travel = np.linalg.norm(path_array[1:] - path_array[:-1], axis=1) # (N-1,)
            time_stamp = np.array([p["t"] for p in path], dtype=float) # (N,)
            delta_time = np.diff(time_stamp) # (N-1,)

            wait_time = delta_time[dist_travel == 0]
            travel_time = delta_time[dist_travel > 0]

            flowtime += dist_travel.sum().item()
            total_travel_time += travel_time.sum().item()
            total_wait_time += wait_time.sum().item()
            makespan = max(makespan, path[-1]["t"] - path[0]["t"])

            cost_dict[agent] = {}
            cost_dict[agent]["path_length"] = dist_travel.sum().item()
            cost_dict[agent]["flowtime"] = travel_time.sum().item()
            cost_dict[agent]["wait_time"] = wait_time.sum().item()
            cost_dict[agent]["makespan"] = path[-1]["t"] - path[0]["t"]
        solution_temp = {}
        for agent, path in solution.items():
            solution_temp[agent] = []
            for state in path:
                for key, value in state.items():
                    if isinstance(value, (int, float, np.floating, np.integer)):
                        state[key] = float(value)
                solution_temp[agent].append(state)
        solution = solution_temp
    all_cost_dict = {}
    all_cost_dict["path_length"] = flowtime
    all_cost_dict["flowtime"] = total_travel_time
    all_cost_dict["wait_time"] = total_wait_time
    all_cost_dict["makespan"] = makespan
    all_cost_dict["success"] = success
    return cost_dict, all_cost_dict

def check_solution_collision(solution, agent_radius, solution_info, bodies=None, map_=None, require_success=True):
    """``solution_info`` plus ``collision`` (and ``success`` False when there is one). Agents with bodies
    (``bodies``: name -> ``Agent``) get the exact check (``check_collision_bodies``, with ``map_``'s sweep),
    which uses the planners' own contact rule; otherwise the disc check at ``agent_radius`` (none at 0;
    LaCAM's point particles are validated by LaCAM itself). Only a successful solution is checked unless
    ``require_success`` is False."""
    solution_info_collision = solution_info.copy()
    solution_info_collision["collision"] = False
    if not solution or (require_success and not solution_info["success"]):
        return solution_info_collision
    if bodies:
        collisions = check_collision_bodies(solution, bodies, map_, verbose=False)
    elif agent_radius:
        collisions = check_collision(solution, agent_radius, verbose=False)
    else:
        collisions = {}
    if collisions:
        solution_info_collision["success"] = False
        solution_info_collision["collision"] = True
        solution_info_collision["collisions"] = {f"{a}|{b}": float(t) if np.isscalar(t) else t
                                                 for (a, b), t in collisions.items()}
    return solution_info_collision

def summarize_solution(solution, solution_info, mapf_solver_config, map_, bodies=None):
    agent_cost, total_cost = computer_solution_cost(solution)
    summary = {}
    summary["schedule"] = solution
    summary["schedule_cost"] = agent_cost
    summary.update(total_cost)
    summary.update(solution_info)
    summary["mapf_solver_name"] = mapf_solver_config["mapf_solver_name"]
    summary["agent_radius"] = mapf_solver_config["agent_radius"]
    summary["agent_velocity"] = mapf_solver_config["agent_velocity"]
    summary["time_limit"] = mapf_solver_config["time_limit"]
    summary["max_iterations"] = mapf_solver_config["max_iterations"]
    summary["heuristic_type"] = mapf_solver_config["heuristic_type"]
    if mapf_solver_config.get("low_level_astar_max_iterations") is not None:
        summary["low_level_astar_max_iterations"] = int(mapf_solver_config["low_level_astar_max_iterations"])
    if bodies:                                   # each agent's body, for checking the schedule later
        summary["agents"] = {name: body.to_dict() for name, body in bodies.items()}
    summary["num_nodes"] = len(map_.nodes)
    summary["num_edges"] = len(map_.edges)
    return summary