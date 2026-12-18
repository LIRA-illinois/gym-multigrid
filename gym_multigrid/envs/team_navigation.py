from ast import literal_eval
from collections import defaultdict
from collections.abc import Generator
from itertools import combinations, product
from os.path import dirname, join
from typing import Any, Literal, Optional
from warnings import warn

import numpy as np
import pandas as pd
import yaml
from cv2 import INTER_NEAREST, putText, rectangle, resize
from gymnasium import spaces
from numpy.typing import NDArray

from gym_multigrid.core.agent import (
    AlternativeNavigationActions,
    LBFAgent,
    SimpleNavigationActions,
)
from gym_multigrid.core.grid import Grid
from gym_multigrid.core.object import Detector, DetectorGroup, Goal, Wall, WorldObj
from gym_multigrid.core.world import TeamNavigationWorld
from gym_multigrid.multigrid import MultiGridEnv
from gym_multigrid.typing_utils import Position
from gym_multigrid.utils.rendering import (
    FontConfig,
)
from gym_multigrid.utils.subtasks import NavigationTaskCatalog, PositionDist

RENDER_TEXT_CONFIG = {
    "fontFace": FontConfig.fontFace,
    "fontScale": 0.4,
    "color": (0, 0, 0),
    "thickness": 1,
    "lineType": FontConfig.lineType,
}

HEADER_TEXT_CONFIG = RENDER_TEXT_CONFIG | {"thickness": 2}


class TeamNavigationEnv(MultiGridEnv):
    """
    Environment in which the agents have to reach goals. Supports::
        - multiple rooms and a hierarchical representation of "tasks" in the environment
        - pure navigation tasks with assigned and non-assigned goals
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4,
    }

    world = TeamNavigationWorld
    avail_action_sets = {
        "AlternativeNavigationActions": AlternativeNavigationActions,
        "SimpleNavigationActions": SimpleNavigationActions,
    }

    class RewardConfig:
        def __init__(
            self,
            simultaneous_goal_reward_type: Literal[
                "terminal_sparse_all_simultaneous",
                "terminal_shaped_hit_times",
                "dense_shaped_hit_times",
                "terminal_shaped_largest_group_arrival",
                "per_step_arrival_group_size",
            ]
            | None = None,
            time_penalty: float = -0.01,
            partial_arrival_penalty: float = -0.05,
        ) -> None:
            """
            ----------
            num_agents : int
            all_agents_reach_goal_proportion_per_agent : float, optional
                _description_, by default 2.0
            """
            self.simultaneous_goal_reward_type = simultaneous_goal_reward_type
            self.time_penalty = time_penalty
            self.partial_arrival_penalty = partial_arrival_penalty
            self.task_completed_bonus = 1.0

            self.base_hit_reward = 1.0
            self.detection_penalty = -0.025

    class TransitionProbs:
        def __init__(
            self,
            p_chosen_move: float,
            actions: AlternativeNavigationActions | SimpleNavigationActions,
        ) -> None:
            # define events that can happen (support) and their probabilities
            # based on Frozen Lake-style stochastic movement.
            self._p_chosen_move = p_chosen_move
            self._slide_prob = (1 - p_chosen_move) / 2

            if actions == AlternativeNavigationActions:
                self.trans = {
                    actions.STAY: {
                        "possible_action": [actions.STAY],
                        "prob": [1.0],
                    },
                    actions.LEFT: {
                        "possible_action": [
                            actions.LEFT,
                            actions.UP,
                            actions.DOWN,
                        ],
                        "prob": [
                            self._p_chosen_move,
                            self._slide_prob,
                            self._slide_prob,
                        ],
                    },
                    actions.RIGHT: {
                        "possible_action": [
                            actions.RIGHT,
                            actions.UP,
                            actions.DOWN,
                        ],
                        "prob": [
                            self._p_chosen_move,
                            self._slide_prob,
                            self._slide_prob,
                        ],
                    },
                    actions.UP: {
                        "possible_action": [
                            actions.UP,
                            actions.LEFT,
                            actions.RIGHT,
                        ],
                        "prob": [
                            self._p_chosen_move,
                            self._slide_prob,
                            self._slide_prob,
                        ],
                    },
                    actions.DOWN: {
                        "possible_action": [
                            actions.DOWN,
                            actions.LEFT,
                            actions.RIGHT,
                        ],
                        "prob": [
                            self._p_chosen_move,
                            self._slide_prob,
                            self._slide_prob,
                        ],
                    },
                }
            elif actions == SimpleNavigationActions:
                self.trans = {
                    actions.STAY: {
                        "possible_action": [actions.STAY],
                        "prob": [1.0],
                    },
                    actions.LEFT: {
                        "possible_action": [
                            actions.LEFT,
                        ],
                        "prob": [
                            self._p_chosen_move,
                        ],
                    },
                    actions.RIGHT: {
                        "possible_action": [
                            actions.RIGHT,
                        ],
                        "prob": [
                            self._p_chosen_move,
                        ],
                    },
                }

            self._possible_actions = tuple(
                self.trans[action]["possible_action"] for action in actions
            )
            self._action_probs = tuple(self.trans[action]["prob"] for action in actions)

        def get_stochastic_action(self, action: int, np_random: Generator) -> int:
            # handles environment randomness as it affects the agent's actual movement
            # for internal env use only
            # EX: agent takes "UP", but slips so ends up moving "RIGHT"
            # in this case, we replace "UP" with "RIGHT" when doing move_agent() and other internal step() methods
            return int(
                np_random.choice(
                    self._possible_actions[action], p=self._action_probs[action]
                )
            )

    def __init__(
        self,
        map_name: Optional[str] = None,
        width: Optional[int] = 10,
        height: Optional[int] = 10,
        n_agents: int = 4,
        state_type: Literal[
            "simple_navigation_features"
        ] = "simple_navigation_features",
        obs_type: Literal["simple_navigation_features"] = "simple_navigation_features",
        goal_type: Literal["simultaneous_arrival"] | None = None,
        chosen_move_prob: float = 1.0,
        n_agents_delay: int = 1,
        agent_delay_prob: float | None = None,
        team_delay_prob: float | None = None,
        highlight_visible_cells: bool = False,
        reward_config: dict[str, float | bool] = {
            "simultaneous_goal_reward_type": None,
        },
        episode_limit: int | None = None,
        navigation_tasks: list[dict[str, Any]]
        | dict[int, dict[str, Any]]
        | None = None,
        navigation_task_catalog: NavigationTaskCatalog | None = None,
        hallway: bool | None = None,
    ) -> None:
        """
        Initialize the env.

        ``n_agents_delay`` selects a fixed per-episode candidate set. With
        ``team_delay_prob``, it is the probability that at least one candidate
        is delayed on each step.
        """
        self._map_name = map_name or ""
        self._near_goal_start = False
        self._episode_delay_steps = 0
        self.hallway = "_hall" in self._map_name if hallway is None else hallway

        self.num_agents = n_agents
        if not isinstance(n_agents_delay, (int, np.integer)):
            raise ValueError("n_agents_delay must be an integer.")
        if not 0 <= n_agents_delay <= self.num_agents:
            raise ValueError("n_agents_delay must be between 0 and n_agents.")
        if team_delay_prob is not None and (agent_delay_prob is not None):
            raise ValueError(
                "Pass either team_delay_prob or an individual delay probability."
            )
        if team_delay_prob is not None:
            if not 0.0 <= team_delay_prob <= 1.0:
                raise ValueError("team_delay_prob must be between 0.0 and 1.0.")
            if n_agents_delay == 0:
                if team_delay_prob != 0.0:
                    raise ValueError(
                        "team_delay_prob must be 0 when n_agents_delay is 0."
                    )
                agent_delay_prob = 0.0
            else:
                agent_delay_prob = 1.0 - (1.0 - team_delay_prob) ** (
                    1.0 / n_agents_delay
                )
        elif agent_delay_prob is None:
            agent_delay_prob = 0.0
        if not 0.0 <= agent_delay_prob <= 1.0:
            raise ValueError("agent_delay_prob must be between 0.0 and 1.0.")
        self.n_agents_delay = n_agents_delay
        self.agent_delay_prob = agent_delay_prob
        self._delay_candidate_agents = np.zeros(self.num_agents, dtype=bool)
        self._delayed_agents = np.zeros(self.num_agents, dtype=bool)
        self.reward_config = self.RewardConfig(**reward_config)
        self.goal_type = goal_type

        # only use episode_limit for internal class logic,
        # do NOT use for episode truncation (use standard gymnasium wrapper for that)
        self._episode_limit = episode_limit

        # multi-room support
        self.field_map: pd.DataFrame | None = None
        self.current_task = 0
        self.room_coords: dict[int, tuple] = {}
        self.num_rooms: int
        self.room_has_goals: dict[int, bool] = {0: False}

        if map_name is not None:
            if width is not None or height is not None:
                warn("(height, width) and field map provided, using field map size.")

            self.field_map = self._load_field_map(map_name)
            height, width = self.field_map.shape

        else:
            # add 2 b/c of the outer wall that automatically spawns
            # when no map is specified
            self.num_rooms = 1
            width = width + 2
            height = height + 2

            self.room_coords = {
                0: {
                    "x_limits": (0, width),
                    "y_limits": (0, height),
                }
            }

        # obs options for this specific env
        self.state_type = state_type
        self.env_obs_type = obs_type
        if self.env_obs_type != "simple_navigation_features":
            raise NotImplementedError(
                f"Observation type {obs_type!r} is not implemented."
            )

        self._spawn_attempts: int = 1000

        # initial encoding for objects in the observation
        if navigation_task_catalog is not None and navigation_tasks is not None:
            raise ValueError(
                "Pass either navigation_tasks or navigation_task_catalog, not both."
            )
        if navigation_tasks is not None:
            navigation_task_catalog = NavigationTaskCatalog.from_configs(
                navigation_tasks,
                num_agents=self.num_agents,
                width=width,
                height=height,
            )
        self.navigation_task_catalog = navigation_task_catalog
        self._include_all_goal_positions = bool(
            navigation_task_catalog
            and any(
                navigation_task_catalog[transition].goal_assignment
                in {"one_to_one", "shared_goal_set"}
                or navigation_task_catalog[transition].has_multiple_goal_options
                for transition in navigation_task_catalog
            )
        )
        self._goal_feature_count = (
            max(
                len(navigation_task_catalog[transition].goal_positions)
                for transition in navigation_task_catalog
            )
            if self._include_all_goal_positions
            else 1
        )
        self._active_navigation_goal_positions: tuple[Position, ...] = ()
        self._active_goal_assignment = "per_agent"
        self._include_navigation_failure_state = bool(
            navigation_task_catalog
            and any(
                navigation_task_catalog[transition].failure_probability > 0.0
                for transition in navigation_task_catalog
            )
        )
        self._active_navigation_failure_probability = 0.0
        self._active_navigation_failure_region: tuple[int, int, int, int] | None = None
        self._active_navigation_failure_checked = False
        self._navigation_failure_occurred = False

        # init agents
        agents = [
            LBFAgent(
                world=self.world,
                index=i,
                show_index_level=False,
            )
            for i in range(self.num_agents)
        ]

        super().__init__(
            width=width,
            height=height,
            world=self.world,
            see_through_walls=False,
            agents=agents,
            actions_set=SimpleNavigationActions
            if self.hallway
            else AlternativeNavigationActions,
            render_mode="rgb_array",
            obs_type="symmetrical",
            tile_size=32,
            highlight_visible_cells=highlight_visible_cells,
        )

        # objects that disappear when a given room is completed
        self.room_despawn_objects: dict[int, list]

        # stochastic transition dynamics
        self.transition_prob = self.TransitionProbs(
            chosen_move_prob, actions=self.actions
        )

        self._coordinate_scale = np.array(
            [max(self.width - 2, 1), max(self.height - 2, 1)], dtype=np.float32
        )

        self.active_task_state = 0

    # grid generation
    def _load_field_map(self, map_name: str) -> pd.DataFrame:
        # read the room layout yaml file to compose the rooms into a cohesive env
        map_dir = join(dirname(__file__), "maps", "team_navigation", map_name)
        config_path = join(map_dir, "config.yaml")
        with open(config_path) as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        # grab all the rooms arranged in a grid
        rooms = defaultdict(list)
        self.room_coords = {}
        x_min, y_min = 0, 0
        room_idx = 0
        for j, row in enumerate(config["room_layout"]):
            for i, room_config in enumerate(row):
                room_load_path = join(map_dir, f"{room_config}.csv")
                room = pd.read_csv(room_load_path, header=None).astype(object)
                rooms[j].append(room)

                x_min, x_max = x_min, x_min + room.shape[1]
                y_min, y_max = y_min, y_min + room.shape[0]

                self.room_coords[room_idx] = {
                    "x_limits": (x_min, x_max),
                    "y_limits": (y_min, y_max),
                }
                self.room_has_goals[room_idx] = False

                x_min = x_max
                room_idx += 1

            y_min = y_max

        # concat all the rooms into a single env
        rows = [pd.concat(rooms[i], axis=1, ignore_index=True) for i in rooms]
        field_map = pd.concat(rows, axis=0, ignore_index=True)
        self.num_rooms = room_idx

        # astype(object) allows literal_eval to convert strings to tuples where needed
        for y, row in field_map.iterrows():
            for x in row.index:
                cell = field_map.loc[y, x]
                if pd.isnull(cell):
                    continue
                elif isinstance(cell, str) and len(cell) > 1:
                    # insert quotes so ast sees the object encoding as a valid string
                    cell = f'{cell[0:1]}"{cell[1:2]}"{cell[2:]}'
                    # convert to tuple data types from strings
                    field_map.at[y, x] = literal_eval(cell)
                else:
                    pass

        return field_map

    def _gen_grid(
        self,
        width: int,
        height: int,
        start_task: int = 0,
        navigation_task_transition: tuple[int, int] | None = None,
        navigation_init_state_dist: PositionDist | None = None,
    ) -> None:
        # Create a blank grid for this episode
        self.grid = Grid(width, height, self.world)

        # remove all objects in room_despawn_objects[room_idx] when that room is completed
        self.room_despawn_objects: dict[int, list] = defaultdict(list)
        self.detector_groups: dict[int, set[Position]] = {}

        # place objects from field_map
        if self.field_map is not None:
            obj_place = ["w", "D"] if self.navigation_task_catalog else ["w", "g", "D"]
            self._parse_field_map(obj_place=obj_place)
        else:
            # add outer wall to stop agents from going off the edge of the env
            self.grid.wall_rect(x=0, y=0, w=self.width, h=self.height)

        if self.navigation_task_catalog:
            transition = navigation_task_transition or (start_task, start_task)
            self._place_navigation_task_goals(*transition)

        # objects spawned before init_grid is initialized will respawn after an agent steps on them and leaves that cell
        # need separate logic to modify self.init_grid to despawn those objects if desired
        self.init_grid: Grid = self.grid.copy()

        # spawn agents
        if self.navigation_task_catalog:
            transition = navigation_task_transition or (start_task, start_task)
            self._spawn_navigation_agents(
                *transition, init_state_dist=navigation_init_state_dist
            )
        else:
            self._spawn_agents()

        # If a start_task was provided prior to grid generation, apply adjustments
        # via helper that encapsulates the logic for starting mid-episode.
        if start_task > 0 and not self.navigation_task_catalog:
            self._apply_start_task_adjustments(start_task)

    def activate_navigation_task(
        self,
        from_state: int,
        to_state: int,
        init_state_dist: PositionDist | dict | None = None,
        near_goal_start: bool | None = None,
    ) -> None:
        """Switch the active catalog task without resetting the episode clock."""
        if not self.navigation_task_catalog:
            raise RuntimeError("No state-keyed navigation task catalog is configured.")
        self.navigation_task_catalog.task_for(from_state, to_state)
        if near_goal_start is not None:
            if not isinstance(near_goal_start, (bool, np.bool_)):
                raise TypeError("near_goal_start must be a boolean.")
            self._near_goal_start = bool(near_goal_start)

        if isinstance(init_state_dist, dict):
            init_state_dist = PositionDist(
                states=tuple(
                    tuple(tuple(position) for position in joint_state)
                    for joint_state in init_state_dist["states"]
                ),
                probs=tuple(float(prob) for prob in init_state_dist["probs"]),
            )

        for obj in self.room_despawn_objects.get(self.active_task_state, []):
            self.despawn_object(obj)
        for agent in self.agents:
            if agent.pos is not None:
                self.despawn_object(agent)
            agent.t_first_hit_goal = -1

        self._place_navigation_task_goals(from_state, to_state)
        self._spawn_navigation_agents(
            from_state, to_state, init_state_dist=init_state_dist
        )

    def _place_navigation_task_goals(self, from_state: int, to_state: int) -> None:
        if self.navigation_task_catalog is None:
            raise ValueError("No navigation task catalog is configured.")
        task = self.navigation_task_catalog.task_for(from_state, to_state)

        self.active_task_state = to_state
        self.current_task = to_state
        self.room_despawn_objects[to_state] = []
        self._active_navigation_goal_positions = task.goal_positions
        self._active_goal_assignment = task.goal_assignment
        self._active_navigation_failure_probability = task.failure_probability
        self._active_navigation_failure_region = task.failure_region
        self._navigation_failure_occurred = False
        if task.goal_assignment in {"one_to_one", "shared_goal_set"}:
            for goal_position in task.goal_positions:
                goal = Goal(self.world, color="dark_yellow")
                self.place_object(goal, pos=goal_position)
                if hasattr(self, "init_grid"):
                    self.init_grid.set(*goal_position, goal)
                self.room_despawn_objects[to_state].append(goal)
            goal_array = np.asarray(task.goal_positions, dtype=np.int_)
            for agent in self.agents:
                agent.task_goals = {to_state: goal_array}
        else:
            if task.has_multiple_goal_options:
                for agent, goal_options in zip(
                    self.agents,
                    task.goal_position_options_by_agent,
                    strict=True,
                ):
                    goal_array = np.asarray(goal_options, dtype=np.int_)
                    agent.task_goals = {to_state: goal_array}
                    for goal_position in goal_options:
                        goal = Goal(
                            self.world,
                            color="dark_yellow",
                            assigned_agent_index=agent.index,
                            render_assigned_agent_index=False,
                        )
                        self.place_object(goal, pos=goal_position)
                        if hasattr(self, "init_grid"):
                            self.init_grid.set(*goal_position, goal)
                        self.room_despawn_objects[to_state].append(goal)
            else:
                for agent, goal_position in zip(self.agents, task.goal_positions):
                    goal = Goal(
                        self.world,
                        color="dark_yellow",
                        assigned_agent_index=agent.index,
                        render_assigned_agent_index=False,
                    )
                    self.place_object(goal, pos=goal_position)
                    if hasattr(self, "init_grid"):
                        self.init_grid.set(*goal_position, goal)
                    agent.task_goals = {
                        to_state: np.asarray([goal_position], dtype=np.int_)
                    }
                    self.room_despawn_objects[to_state].append(goal)

    def _one_to_one_goal_set_is_occupied(self) -> bool:
        return {agent.pos for agent in self.agents} == set(
            self._active_navigation_goal_positions
        )

    def _spawn_navigation_agents(
        self,
        from_state: int,
        to_state: int,
        init_state_dist: PositionDist | None = None,
    ) -> None:
        if self.navigation_task_catalog is None:
            raise ValueError("No navigation task catalog is configured.")
        task = self.navigation_task_catalog.task_for(from_state, to_state)

        # Dependent subtasks override the catalog's fixed spawn distribution with
        # the predecessor subtask's learned successful final-state distribution.
        spawn_dist = init_state_dist or task.init_state_dist
        if spawn_dist is None:
            raise ValueError(
                f"Navigation task {from_state}->{to_state} has no initial state "
                "distribution; train a predecessor task first or configure one."
            )
        joint_positions = spawn_dist.states[
            self.np_random.choice(len(spawn_dist.states), p=spawn_dist.probs)
        ]
        if len(joint_positions) != self.num_agents:
            raise ValueError(
                f"Navigation task {from_state}->{to_state} must define one spawn position per agent."
            )

        for agent, position in zip(self.agents, joint_positions):
            if not self._check_valid_pos(position, spawn=True):
                raise ValueError(
                    f"Navigation task {from_state}->{to_state} has an invalid spawn position {position}."
                )
            agent.reset(init_pos=position)
            self.place_agent(agent, pos=position, init_grid=self.init_grid)

    def _parse_field_map(self, obj_place: Optional[list] = None) -> dict:
        """
        obj_place: list of object types to place
        """
        num_spawned_objects = defaultdict(int)

        detector_groups: dict[int, list] = defaultdict(list)

        for y, row in self.field_map.iterrows():
            for x in row.index:
                cell = row[x]
                room_idx = self._get_object_room((x, y))

                if pd.isnull(cell):
                    # empty cells
                    continue

                if isinstance(cell, tuple):
                    obj_type, *obj_args = cell

                    # spawn goals, doors, and walls first so they're in init_grid
                    # do agents after init_grid is defined
                    if obj_type in obj_place:
                        match obj_type:
                            case "a":
                                # place agents
                                agent_idx = obj_args[0]
                                for agent in self.agents:
                                    if agent.index == agent_idx:
                                        agent.reset(init_pos=(x, y))
                                        self.place_agent(
                                            agent, pos=(x, y), init_grid=self.init_grid
                                        )
                                        num_spawned_objects["a"] += 1
                                        break

                            case "g":
                                # place goals + assign to agents
                                assigned_agent_idx = obj_args[0]
                                obj = Goal(
                                    self.world,
                                    color="dark_yellow",
                                    assigned_agent_index=assigned_agent_idx,
                                    render_assigned_agent_index=False,
                                )
                                self.place_object(obj, pos=(x, y))
                                for agent in self.agents:
                                    if agent.index == assigned_agent_idx:
                                        agent.add_goal_pos((x, y), room_idx)
                                self.room_has_goals[room_idx] = True
                                self.room_despawn_objects[room_idx].append(obj)

                            case "D":
                                detector_group_idx = obj_args[0]
                                pos = (x, y)
                                detector_groups[detector_group_idx].append(pos)

                elif isinstance(cell, str):
                    match cell:
                        case "g":
                            obj = Goal(self.world, color="dark_yellow")
                            self.place_object(obj, pos=(x, y))

                            # each goal assigned to all agents
                            for agent in self.agents:
                                agent.add_goal_pos((x, y), room_idx)
                            self.room_has_goals[room_idx] = True
                            self.room_despawn_objects[room_idx].append(obj)

                        case "w":
                            obj = Wall(self.world, type="wall", color="grey")
                            self.place_object(obj, pos=(x, y))

                else:
                    raise NotImplementedError("invalid object in field map config file")

        self._place_detectors(detector_groups)

        return num_spawned_objects

    def _place_detectors(self, detector_groups: dict[int, list[Position]]) -> None:
        """Create detectors for each configured group of sensor tiles.

        Each detector covers the set of positions assigned to its group and fires
        probabilistically when an agent occupies any of those cells. This keeps the
        detector logic lightweight while still matching the stochastic detection
        pattern used elsewhere in the multigrid codebase.
        """

        for group_idx, positions in sorted(detector_groups.items()):
            unique_positions = set(tuple(pos) for pos in positions)
            detector_color = "blue" if group_idx == 0 else "purple"

            # TODO set the detection probs correctly
            detectors = []

            for pos in unique_positions:
                obj = Detector(
                    world=self.world,
                    visual_detect_prob=1.0,
                    radio_detect_prob=1.0,
                    color=detector_color,
                )
                self.place_object(obj, pos=pos)
                detectors.append(obj)

            self.detector_groups[group_idx] = DetectorGroup(detectors)

    def _apply_start_task_adjustments(self, start_task: int) -> None:
        """Apply adjustments to the grid and agents so the environment appears
        as if earlier rooms were already completed.
        """
        # Despawn objects, update counters for previous rooms
        self._despawn_previous_room_objects(start_task)

        # Place agents on the goals/waypoints of the most recent completed room
        self._place_agents_for_start_task(start_task)

    def _despawn_previous_room_objects(self, start_task: int) -> None:
        # Also despawn room-specific objects (doors, waypoints)
        for room_idx in range(start_task):
            for obj in list(self.room_despawn_objects.get(room_idx, [])):
                try:
                    self.despawn_object(obj)
                except Exception:
                    pass

    def _place_agents_for_start_task(self, start_task: int) -> None:
        # Choose most-recent completed room
        completed_rooms = [
            r
            for r in range(self.num_rooms)
            if (r < start_task and self.room_has_goals.get(r, False))
        ]
        if len(completed_rooms) > 0:
            prev_room = max(completed_rooms)
        else:
            prev_room = start_task - 1

        for agent in self.agents:
            if prev_room in agent.task_goals and len(agent.task_goals[prev_room]) > 0:
                goal_pos = tuple(agent.task_goals[prev_room][0])
                try:
                    if agent.pos is not None:
                        self.despawn_object(agent)
                except Exception:
                    pass

                agent.reset(init_pos=goal_pos)
                self.place_agent(agent, pos=goal_pos, init_grid=self.init_grid)

    def _get_object_room(self, pos: Position) -> int:
        x, y = pos
        for room_idx, room_coords in self.room_coords.items():
            x_min, x_max = room_coords["x_limits"]
            y_min, y_max = room_coords["y_limits"]

            if (x_min <= x < x_max) and (y_min <= y < y_max):
                return room_idx

    def _spawn_agents(
        self,
    ) -> None:

        num_spawned_agents = 0

        if self.field_map is not None:
            # parse field map to spawn any agents defined there
            num_spawned_agents = self._parse_field_map(obj_place=["a"])["a"]

        if num_spawned_agents < self.num_agents:
            for agent in self.agents:
                attempts = 0
                while attempts < self._spawn_attempts:
                    # make sure the agents spawn in the room associated w/ the current task
                    x_min, x_max = self.room_coords[self.current_task]["x_limits"]

                    if self.hallway:
                        # hardcode each agent's starting y position to place it in the right hallway
                        # this doesn't quite work if you want to have rooms above and below each other, but
                        # it works if you just have rooms to the left and right of each other
                        y_min = 2 * agent.index + 1
                        # do + 1 here since np random excludes the high value from its choice
                        y_max = y_min + 1
                    else:
                        y_min, y_max = self.room_coords[self.current_task]["y_limits"]

                    pos = (
                        self.np_random.integers(x_min, x_max),
                        self.np_random.integers(y_min, y_max),
                    )

                    if self._check_valid_pos(pos, spawn=True):
                        agent.reset(init_pos=pos)
                        self.place_agent(agent, pos=pos, init_grid=self.init_grid)
                        break

                    attempts += 1

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[NDArray[np.int_], dict[str, Any]]:
        # despawn any agents from the previous episode
        self._reset_gym(seed=seed)
        project_route_hazard_checked = (
            options.get("project_route_hazard_checked", False)
            if options is not None
            else False
        )
        if not isinstance(project_route_hazard_checked, (bool, np.bool_)):
            raise TypeError("project_route_hazard_checked must be a boolean.")
        self._active_navigation_failure_checked = bool(
            project_route_hazard_checked
        )

        # used to render actions
        self._pre_step_actions: NDArray = np.full(self.num_agents, None)
        self._t_render = 0

        self._t = 0

        near_goal_start = options.get("near_goal_start", False) if options else False
        if not isinstance(near_goal_start, (bool, np.bool_)):
            raise TypeError("near_goal_start must be a boolean.")
        self._near_goal_start = bool(near_goal_start)
        self._episode_delay_steps = 0

        # current room / task
        self.current_task = 0
        self.active_task_state = 0
        navigation_task_transition = None
        navigation_init_state_dist = None
        if options is not None and "navigation_task_transition" in options:
            navigation_task_transition = tuple(
                int(state) for state in options["navigation_task_transition"]
            )
        if options is not None and "navigation_init_state_dist" in options:
            spawn_config = options["navigation_init_state_dist"]
            navigation_init_state_dist = PositionDist(
                states=tuple(
                    tuple(tuple(position) for position in joint_state)
                    for joint_state in spawn_config["states"]
                ),
                probs=tuple(float(prob) for prob in spawn_config["probs"]),
            )
        if options is not None and "navigation_task_state" in options:
            self.current_task = int(options["navigation_task_state"])
            self.active_task_state = self.current_task
        elif options is not None and "hl_start_state" in options:
            self.current_task = int(options["hl_start_state"])
            self.active_task_state = self.current_task

        if navigation_task_transition is not None:
            self.current_task = navigation_task_transition[1]
            self.active_task_state = self.current_task
        elif self.navigation_task_catalog:
            navigation_task_transition = self.navigation_task_catalog.first_transition(
                self.current_task
            )
            self.current_task = navigation_task_transition[1]
            self.active_task_state = self.current_task

        # generate new env layout
        self._gen_grid(
            self.width,
            self.height,
            start_task=self.current_task,
            navigation_task_transition=navigation_task_transition,
            navigation_init_state_dist=navigation_init_state_dist,
        )
        self._sample_episode_delay_agents()
        self._sample_agent_delays()

        obs: NDArray[np.int_] = self.obs
        info: dict[str, Any] = self._get_info()

        return obs, info

    # step
    def step(
        self,
        action: NDArray[np.int_] | np.int_,
    ) -> tuple[NDArray[np.int_], float, bool, bool, dict[str, Any]]:
        """
        Take a step in the environment.

        Parameters
        ----------
        action :
            The action to take.

        Returns
        -------
        observation : NDArray[np.int_]
            The observation of the environment.
        reward : float
            The reward for the action.
        terminated: bool
            Whether the episode has terminated.
        truncated: bool
            Whether the episode has been truncated (out of time).
        info : dict[str, Any]
            Additional information about the environment.
        """
        terminated: bool = False
        if any(
            self._delayed_agents[agent.index]
            and not agent.in_goal_set(self.current_task)
            for agent in self.agents
        ):
            self._episode_delay_steps += 1
        for a in self.agents:
            a.reward = 0.0

        actions: list[int] = np.asarray(action, dtype=np.int_).reshape(-1).tolist()
        next_positions: dict[Position, tuple[int, LBFAgent]] = {}

        # check if actions are valid, replace with STAY if not valid
        for agent, action in zip(self.agents, actions):
            # get stochastic action
            action = self.transition_prob.get_stochastic_action(
                action,
                self.np_random,
            )

            next_pos = self._get_next_pos(agent, action)
            if action != self.actions.STAY and not self._check_valid_pos(next_pos):
                action = self.actions.STAY
                next_pos = agent.pos
            if next_pos in next_positions:
                collision_count, first_agent = next_positions[next_pos]
                next_positions[next_pos] = (collision_count + 1, first_agent)
            else:
                next_positions[next_pos] = (1, agent)

        # move agents
        self._move_agents(next_positions)

        route_hazard_triggered, navigation_failure = (
            self._check_navigation_route_failure()
        )
        self._navigation_failure_occurred = navigation_failure

        # check if the task was completed
        task_completed = False if navigation_failure else self._update_task()

        # check if the episode terminates for any reason
        terminated = navigation_failure or self._terminated(task_completed)

        # truncated handled by TimeLimit wrapper
        truncated = False

        self._sample_agent_delays()
        obs: NDArray[np.int_] = self.obs

        # add up cumulative rewards for this step
        reward: float = 0.0

        # per-step time penalty
        # reward += self.reward_config.time_penalty
        # reward += self._reward_partial_arrival()

        # if task_completed:
        #     reward += self.reward_config.task_completed_bonus

        if self.goal_type == "simultaneous_arrival":
            reward += self._simultaneous_arrival_reward(
                terminated and not navigation_failure
            )

        # check if agents are detected, update rewards if they are
        # have it only be assigned to the agent that is
        ## doesn't really matter b/c it's summed at the end over all agents, but helps w/ scaling
        # for agent in self._detected_agents:
        #     agent.reward += self.reward_config.detection_penalty

        agent_rewards = float(sum(a.reward for a in self.agents))
        reward += agent_rewards

        info = self._get_info(
            task_completed=task_completed,
            route_hazard_triggered=route_hazard_triggered,
            navigation_failure=navigation_failure,
        )

        self._t += 1

        return (
            obs,
            reward,
            terminated,
            truncated,
            info,
        )

    def _reward_partial_arrival(self) -> float:
        n_agents_at_goal = sum(agent.t_first_hit_goal != -1 for agent in self.agents)

        # only penalizes if part of the team arrives at different times
        if 0 < n_agents_at_goal < self.num_agents:
            return self.reward_config.partial_arrival_penalty

        return 0.0

    def _simultaneous_arrival_reward(self, terminated: bool):
        if (
            self.reward_config.simultaneous_goal_reward_type
            == "terminal_sparse_all_simultaneous"
        ):
            return float(terminated)

        if (
            self.reward_config.simultaneous_goal_reward_type
            == "terminal_shaped_largest_group_arrival"
            and (self._t == self._episode_limit - 1 or terminated)
        ):
            # reward based on the number of agents in the largest "group" that arrives simultaneously
            hit_times = [
                agent.t_first_hit_goal
                for agent in self.agents
                if agent.t_first_hit_goal != -1
            ]
            if not hit_times:
                return 0.0

            simultaneous_reach_counts = [
                hit_times.count(hit_time) for hit_time in set(hit_times)
            ]
            return max(simultaneous_reach_counts) / self.num_agents

        if self.reward_config.simultaneous_goal_reward_type in [
            "terminal_shaped_hit_times",
            "dense_shaped_hit_times",
        ]:
            # get reward / penalty for simultaneous arrival
            hit_reward: float = 0.0
            not_hit_reward: float = 0.0

            if (
                self.reward_config.simultaneous_goal_reward_type
                == "terminal_shaped_hit_times"
                and ((self._t == self._episode_limit - 1) or terminated)
            ):
                # reward for the agents that arrived at their goals
                # penalty for arriving at different times
                agents_hit = set([a for a in self.agents if a.t_first_hit_goal != -1])
                if len(agents_hit) > 0:
                    # get all unique pairs of agents, then sum over them
                    agent_combos = list(combinations(agents_hit, r=2))
                    for combo in agent_combos:
                        # use self._episode_limit - 1 b/c agents cannot spawn on top of their goals
                        hit_reward += np.abs(
                            combo[0].t_first_hit_goal - combo[1].t_first_hit_goal
                        )

                    hit_reward /= self.max_reward_simultaneous_arrival

                # terminal penalty for agents that did not arrive
                agents_not_hit = set(self.agents) - agents_hit
                not_hit_reward = len(agents_not_hit) / len(self.agents)

            elif (
                self.reward_config.simultaneous_goal_reward_type
                == "dense_shaped_hit_times"
            ):
                agents_hit_goal_prev = set([
                    a for a in self.agents if 0 <= a.t_first_hit_goal < self._t
                ])
                agents_hit_goal_curr = set([
                    a for a in self.agents if a.t_first_hit_goal == self._t
                ])

                # compute rewards
                if len(agents_hit_goal_prev) > 0 and len(agents_hit_goal_curr) > 0:
                    agent_combos = list(
                        product(agents_hit_goal_prev, agents_hit_goal_curr)
                    )
                    for combo in agent_combos:
                        hit_reward += np.abs(
                            combo[0].t_first_hit_goal - combo[1].t_first_hit_goal
                        )
                hit_reward /= self.max_reward_simultaneous_arrival

                # add the terminal penalty for agents that don't hit the goals
                agents_hit_goal_prev |= agents_hit_goal_curr
                if self._t == self._episode_limit - 1:
                    agents_not_hit = set(self.agents) - agents_hit_goal_prev
                    not_hit_reward = len(agents_not_hit) / len(self.agents)

            reward = -1 * (0.5 * hit_reward + 0.5 * not_hit_reward)
            return reward

        if (
            self.reward_config.simultaneous_goal_reward_type
            == "per_step_arrival_group_size"
        ):
            # get n of agents that arrive at this time
            # the info in this set could also be constructed by taking the previous state + the state after moving the agents, and figuring out which agents just arrived at their goal states, this was just an easier implementation :P
            arrived_agents = [
                agent for agent in self.agents if agent.t_first_hit_goal == self._t
            ]

            # exponential might cause numerical issues, really blows up around 20 agents or so
            # return 2 ** len(arrived_agents) / (2**self.num_agents)
            return len(arrived_agents) ** 2 / (self.num_agents**2)

        return 0.0

    def _move_agents(
        self, next_positions: dict[Position, tuple[int, LBFAgent]]
    ) -> None:
        # if two or more agents try to move to the same position they all fail and stay at their current position
        for next_pos, (collision_count, agent) in next_positions.items():
            # make sure only one agent will arrive at the cell
            if collision_count == 1 and self._check_valid_pos(next_pos):
                # do movements for non colliding players
                # Move agent
                agent.move(
                    next_pos=next_pos,
                    grid=self.grid,
                    init_grid=self.init_grid,
                    current_task=self.current_task,
                    t=self._t,
                )

    def _update_task(self) -> bool:
        # task only successfully completed if all agents reach goal at the same time
        simultaneous_goal_reached = all(
            agent.t_first_hit_goal == self._t for agent in self.agents
        )
        if self._active_goal_assignment == "one_to_one":
            simultaneous_goal_reached &= self._one_to_one_goal_set_is_occupied()

        if simultaneous_goal_reached:
            for obj in self.room_despawn_objects[self.active_task_state]:
                self.despawn_object(obj)

        return simultaneous_goal_reached

    def _check_navigation_route_failure(self) -> tuple[bool, bool]:
        """Draw the task's one-shot route hazard when the team enters its region."""
        region = self._active_navigation_failure_region
        if region is None or self._active_navigation_failure_checked:
            return False, False

        x_min, x_max, y_min, y_max = region
        team_in_region = any(
            x_min <= agent.pos[0] <= x_max and y_min <= agent.pos[1] <= y_max
            for agent in self.agents
        )
        if not team_in_region:
            return False, False

        self._active_navigation_failure_checked = True
        failed = (
            self.np_random.random() < self._active_navigation_failure_probability
        )
        return True, bool(failed)

        # TODO figure out how you want to do this w/ possibly branching task graphs
        ## probably don't do this update in this method, but do it as part of the env's reset method or something, pass the current task into this env class from the outer wrapper
        # # move on to the next room if it exists
        # room_completed = True
        # if self.num_rooms > 1:
        #     self.current_task += 1

    def _get_next_pos(self, agent: LBFAgent, action: int) -> tuple[int, int]:
        x, y = agent.pos
        match action:
            case self.actions.STAY:
                return x, y

            case self.actions.LEFT:
                return x - 1, y

            case self.actions.RIGHT:
                return x + 1, y

            case self.actions.UP:
                return x, y - 1

            case self.actions.DOWN:
                return x, y + 1

        raise ValueError(f"Unknown navigation action: {action}")

    def _terminated(self, task_completed: bool) -> bool:
        # episode can terminate for different reasons
        # task was completed
        # all agents reached the goals (absorbing states), so they can't do anything else and the episode is essentially over
        all_agents_in_goal_set = (
            self._one_to_one_goal_set_is_occupied()
            if self._active_goal_assignment == "one_to_one"
            else all(agent.in_goal_set(self.current_task) for agent in self.agents)
        )
        if task_completed or all_agents_in_goal_set:
            return True

        return False

        # TODO implement this for the HL stuff
        ## for training the HL policy want the option to run each subtask in isolation
        # if self.navigation_task_catalog:
        #     return (
        #         task_completed
        #         and self.active_task_state == self.navigation_task_catalog.last_state()
        #     )

        # Terminate the episode if all rooms have been completed
        # project is completed when you reach the end of the final room
        # TODO needs to be updated to handle non-sequential rooms
        # if self.num_rooms > 1:
        #     return task_completed and self.current_task == self.num_rooms

    def _get_info(
        self,
        task_completed: bool = False,
        route_hazard_triggered: bool = False,
        navigation_failure: bool = False,
    ) -> dict:
        # step info
        info = {}

        agents_hit = [agent for agent in self.agents if agent.t_first_hit_goal != -1]
        info["sum_goal_hit_time_difference"] = sum(
            abs(agent_a.t_first_hit_goal - agent_b.t_first_hit_goal)
            for agent_a, agent_b in combinations(agents_hit, r=2)
        )

        # TODO this doesn't quite work for the multi-task case, need to figure that out
        info["task_completed"] = task_completed
        info["near_goal_start"] = int(self._near_goal_start)
        info["near_goal_task_completed"] = int(
            self._near_goal_start and task_completed
        )
        info["full_start_task_completed"] = int(
            not self._near_goal_start and task_completed
        )
        info["episode_delay_steps"] = self._episode_delay_steps
        info["episode_had_delay"] = int(self._episode_delay_steps > 0)
        info["navigation_task_state"] = self.active_task_state
        info["final_state"] = tuple(tuple(agent.pos) for agent in self.agents)
        info["route_hazard_triggered"] = route_hazard_triggered
        info["route_hazard_checked"] = self._active_navigation_failure_checked
        info["navigation_failure"] = navigation_failure

        return info

    # state
    @property
    def state(self) -> NDArray[tuple[int]] | NDArray:
        # define as a class attribute so you can access the state using env.state
        # no matter how many layers of wrappers are around this env
        # return a state of size (n_state_features)

        # use multigrid's basic state for now, come back to this later
        match self.state_type:
            case "simple_navigation_features":
                agent_features = np.concatenate([
                    self._get_navigation_agent_features(i)
                    for i in range(self.num_agents)
                ])
                state = np.concatenate((
                    agent_features,
                    np.concatenate([
                        self._get_navigation_goal_positions(i)
                        for i in range(self.num_agents)
                    ]),
                    # self._get_elapsed_time_obs(),
                ))

            case _:
                raise NotImplementedError

        state = np.concatenate([state, self._delayed_agents.astype(np.float32)])
        if self._include_navigation_failure_state:
            state = np.concatenate((
                state,
                np.asarray(
                    [self._active_navigation_failure_checked],
                    dtype=np.float32,
                ),
            ))

        return state

    def _get_state_size(self) -> int:
        """standard function to interface with EPyMARL training loop,
        returns the flattened size of the global state."""
        return self.state.shape[0]

    # obs
    @property
    def obs(self) -> NDArray:
        """get the team's joint observation

        Returns
        -------
        NDArray
            obs of size (num_agents, num_obs_features

        """
        obs = np.zeros(
            (self.num_agents, 3 + 2 * self._goal_feature_count),
            dtype=np.float32,
        )
        all_goal_features = (
            self._get_all_navigation_goal_features()
            if self._include_all_goal_positions
            else None
        )
        for i, agent in enumerate(self.agents):
            agent_x, agent_y = agent.pos
            obs[i, 0] = agent_x / self._coordinate_scale[0]
            obs[i, 1] = agent_y / self._coordinate_scale[1]

            if all_goal_features is not None:
                obs[i, 2:-1] = all_goal_features
            else:
                goal_positions = agent.task_goals.get(self.current_task)
                if goal_positions is not None and len(goal_positions) > 0:
                    goal_x, goal_y = goal_positions[0]
                    obs[i, 2] = goal_x / self._coordinate_scale[0]
                    obs[i, 3] = goal_y / self._coordinate_scale[1]

            obs[i, -1] = self._delayed_agents[i]
        return obs

    def _sample_agent_delays(self) -> None:
        self._delayed_agents.fill(False)
        candidate_agents = np.flatnonzero(self._delay_candidate_agents)
        if len(candidate_agents) > 0:
            self._delayed_agents[candidate_agents] = (
                self.np_random.random(len(candidate_agents)) < self.agent_delay_prob
            )

    def _sample_episode_delay_agents(self) -> None:
        self._delay_candidate_agents.fill(False)
        if self.n_agents_delay > 0:
            delayed_agent_indices = self.np_random.choice(
                self.num_agents,
                size=self.n_agents_delay,
                replace=False,
            )
            self._delay_candidate_agents[delayed_agent_indices] = True

    def _get_navigation_agent_features(self, agent_idx: int) -> NDArray[np.float32]:
        agent_x, agent_y = self.agents[agent_idx].pos
        return np.array(
            [
                agent_x / self._coordinate_scale[0],
                agent_y / self._coordinate_scale[1],
            ],
            dtype=np.float32,
        )

    def _get_navigation_goal_positions(self, agent_idx: int) -> NDArray[np.float32]:
        if self._include_all_goal_positions:
            return self._get_all_navigation_goal_features()

        goal_positions = self.agents[agent_idx].task_goals.get(self.current_task)
        if goal_positions is None or len(goal_positions) == 0:
            return np.zeros(2, dtype=np.float32)
        goal_x, goal_y = goal_positions[0]
        return np.array(
            [
                goal_x / self._coordinate_scale[0],
                goal_y / self._coordinate_scale[1],
            ],
            dtype=np.float32,
        )

    def _get_all_navigation_goal_features(self) -> NDArray[np.float32]:
        goal_features = np.zeros((self._goal_feature_count, 2), dtype=np.float32)
        if self._active_navigation_goal_positions:
            goal_features[: len(self._active_navigation_goal_positions)] = (
                np.asarray(self._active_navigation_goal_positions, dtype=np.float32)
                / self._coordinate_scale
            )
        return goal_features.flatten()

    def _get_obs_size(self) -> int:
        """standard function to interface with EPyMARL training loop, returns the flattened size of a single agent's observation."""
        return self.observation_space.shape[1]

    def _set_observation_space(self) -> spaces.Space:
        return spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_agents, 3 + 2 * self._goal_feature_count),
            dtype=np.float32,
        )

    # actions
    @property
    def avail_actions(self) -> list[list[int]]:
        # added this method to interface with PYMARL training loop
        # returns list of agent lists, where each agent's list has binary values representing
        # available actions
        _avail_actions_team = []
        for agent in self.agents:
            if (
                agent.in_goal_set(self.current_task)
                or self._delayed_agents[agent.index]
            ):
                # prevent agents from moving if they are in their goal state or delayed
                avail_actions_dict = {
                    action.name: action == self.actions.STAY for action in self.actions
                }
            else:
                # all actions are available
                avail_actions_dict = {action.name: True for action in self.actions}

            _avail_actions_team.append(list(avail_actions_dict.values()))
        return _avail_actions_team

    def _set_action_space(self) -> tuple[spaces.Space, int]:
        env_agent_action_space = spaces.Discrete(len(self.actions))
        action_space = [env_agent_action_space] * len(self.agents)
        ac_dim = len(self.actions)

        # if self.team_bandwidth_allocation_action:
        #     comms_action_space = spaces.Box(low=0, high=1)
        #     action_space.append(comms_action_space)
        #     ac_dim = ac_dim + 1

        # convert from list of spaces to gymnasium space
        action_space = spaces.Tuple(action_space)

        return action_space, ac_dim

    # rendering
    def render_grid(self):
        """Render the base environment grid without diagnostic panels."""
        return self._render_navigation_failure_region(super().render())

    def render(self):
        img = self._render_navigation_failure_region(super().render())
        env_width = img.shape[1]

        # Render timestep, pre-step actions, and observations in one sidebar table.
        sidebar_width = max(12 * self.tile_size, self.num_agents * 2 * self.tile_size)

        # ensure pre_step_actions is a 1D array
        if len(self._pre_step_actions.shape) > 1:
            self._pre_step_actions = self._pre_step_actions.flatten()

        observation_img = self._render_agent_observations(sidebar_width)
        sidebar_shape = (
            observation_img.shape[0],
            sidebar_width,
            3,
        )
        if (
            not hasattr(self, "_render_sidebar")
            or self._render_sidebar.shape != sidebar_shape
        ):
            self._render_sidebar = np.empty(sidebar_shape, dtype=img.dtype)
        sidebar = self._render_sidebar
        sidebar[:] = observation_img
        canvas_height = max(img.shape[0], sidebar.shape[0])
        canvas_width = img.shape[1] + sidebar.shape[1]
        canvas_shape = (canvas_height, canvas_width, img.shape[2])
        if (
            not hasattr(self, "_render_canvas")
            or self._render_canvas.shape != canvas_shape
            or self._render_canvas.dtype != img.dtype
        ):
            self._render_canvas = np.empty(canvas_shape, dtype=img.dtype)
        canvas = self._render_canvas
        canvas.fill(255)
        canvas[: img.shape[0], : img.shape[1]] = img
        canvas[: sidebar.shape[0], img.shape[1] :] = sidebar
        img = canvas

        # upscale until at least 480p
        upscale_mult = 1
        min_target_dims = (480, 854)
        while (upscale_mult * img.shape[0] < min_target_dims[0]) or (
            upscale_mult * img.shape[1] < min_target_dims[1]
        ):
            upscale_mult += 1

        new_dims = (
            img.shape[1] * upscale_mult,
            img.shape[0] * upscale_mult,
        )
        img = resize(img, new_dims, interpolation=INTER_NEAREST)

        # Draw text after upscaling so glyphs are rasterized at the output
        # resolution instead of being enlarged from the 32-pixel base canvas.
        self._render_agent_observations_text(
            img,
            origin=(env_width * upscale_mult, 0),
            width=sidebar_width,
            scale=upscale_mult,
            navigation_failure=self._navigation_failure_occurred,
        )

        return img

    def _render_navigation_failure_region(
        self,
        img: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        """Tint the active route hazard in rendered frames without changing observations."""
        region = self._active_navigation_failure_region
        if region is None:
            return img

        x_min, x_max, y_min, y_max = region
        red = np.array([228, 3, 3], dtype=np.uint16)
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                x_start = x * self.tile_size
                y_start = y * self.tile_size
                tile = img[
                    y_start : y_start + self.tile_size,
                    x_start : x_start + self.tile_size,
                ]
                interior = tile[2:-2, 2:-2]
                interior[:] = ((interior.astype(np.uint16) * 4 + red) // 5).astype(
                    np.uint8
                )
        if self._navigation_failure_occurred:
            rectangle(
                img,
                (x_min * self.tile_size, y_min * self.tile_size),
                (
                    (x_max + 1) * self.tile_size - 1,
                    (y_max + 1) * self.tile_size - 1,
                ),
                (255, 255, 255),
                thickness=max(2, self.tile_size // 16),
            )
        return img

    def _render_agent_observations(self, width: int) -> NDArray[np.uint8]:
        """Create the background for the agent observation panel."""
        line_height = int(self.tile_size * 0.5)
        observations = np.asarray(self.obs)
        n_features = observations.shape[1]
        panel_height = 2 * self.tile_size + (10 + n_features) * line_height
        panel_shape = (panel_height, width, 3)
        if (
            not hasattr(self, "_render_observation_panel")
            or self._render_observation_panel.shape != panel_shape
        ):
            self._render_observation_panel = np.empty(panel_shape, dtype=np.uint8)
        panel = self._render_observation_panel
        panel.fill(255)

        return panel

    def _put_scaled_text(
        self,
        img: NDArray[np.uint8],
        text: str,
        position: tuple[int, int],
        scale: int,
        header: bool = False,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        config = (HEADER_TEXT_CONFIG if header else RENDER_TEXT_CONFIG).copy()
        config["fontScale"] *= scale
        config["thickness"] = max(1, config["thickness"] * scale)
        if color is not None:
            config["color"] = color
        putText(
            img,
            text,
            (position[0] * scale, position[1] * scale),
            **config,
        )

    def _render_agent_observations_text(
        self,
        img: NDArray[np.uint8],
        origin: tuple[int, int],
        width: int,
        scale: int,
        navigation_failure: bool = False,
    ) -> None:
        """Render observation text directly at the final image resolution."""
        observations = np.asarray(self.obs)
        line_height = int(self.tile_size * 0.5)
        origin_x = origin[0] // scale
        origin_y = origin[1] // scale
        feature_labels = self._observation_feature_labels(observations.shape[1])
        source_indices = self._observation_feature_source_indices(observations.shape[1])

        self._put_scaled_text(
            img,
            f"t : {self._t_render}",
            (origin_x + 5, origin_y + line_height),
            scale,
            header=True,
        )
        if navigation_failure:
            self._put_scaled_text(
                img,
                "ROUTE FAILURE",
                (origin_x + 5, origin_y + 2 * line_height),
                scale,
                header=True,
                color=(255, 0, 0),
            )

        y_text = 3 * line_height
        feature_col_width = max(5 * self.tile_size, width // 4)
        agent_col_width = (width - feature_col_width) // self.num_agents
        self._put_scaled_text(
            img,
            "",
            (origin_x + 5, origin_y + y_text),
            scale,
            header=True,
        )
        for agent_index in range(self.num_agents):
            x_offset = feature_col_width + agent_index * agent_col_width
            self._put_scaled_text(
                img,
                "Agent",
                (origin_x + x_offset + 5, origin_y + y_text),
                scale,
                header=True,
            )
        y_text += line_height

        self._put_scaled_text(
            img,
            "pre_step_action",
            (origin_x + 5, origin_y + y_text),
            scale,
            header=True,
        )
        for agent_index, action in enumerate(self._pre_step_actions):
            x_offset = feature_col_width + agent_index * agent_col_width
            rendered_action = (
                "None" if action is None else self.actions(action).name.title()
            )
            self._put_scaled_text(
                img,
                rendered_action,
                (origin_x + x_offset + 5, origin_y + y_text),
                scale,
            )
        y_text += line_height

        self._put_scaled_text(
            img,
            "----------------",
            (origin_x + 5, origin_y + y_text),
            scale,
            header=True,
        )
        y_text += line_height
        self._put_scaled_text(
            img,
            "Obs. Feature",
            (origin_x + 5, origin_y + y_text),
            scale,
            header=True,
        )
        y_text += line_height

        for feature_index, (feature_label, source_index) in enumerate(
            zip(feature_labels, source_indices)
        ):
            self._put_scaled_text(
                img,
                feature_label,
                (origin_x + 5, origin_y + y_text),
                scale,
            )
            for agent_index, observation in enumerate(observations):
                x_offset = feature_col_width + agent_index * agent_col_width
                rendered_value = self._format_observation_feature_value(
                    source_index,
                    float(observation[source_index]),
                    len(feature_labels),
                    feature_label,
                )
                self._put_scaled_text(
                    img,
                    rendered_value,
                    (origin_x + x_offset + 5, origin_y + y_text),
                    scale,
                )
            y_text += line_height

    def _observation_feature_labels(self, n_features: int) -> list[str]:
        labels = ["agent_x", "agent_y", "delay"]
        for goal_feature_index in range(n_features - 3):
            goal_index = goal_feature_index // 2
            coordinate = "x" if goal_feature_index % 2 == 0 else "y"
            labels.append(f"g{goal_index}_{coordinate}")
        return labels

    def _observation_feature_source_indices(self, n_features: int) -> list[int]:
        return [0, 1, n_features - 1, *range(2, n_features - 1)]

    def _format_observation_feature_value(
        self,
        feature_index: int,
        value: float,
        n_features: int,
        feature_label: str,
    ) -> str:
        if feature_label == "delay":
            return "ON" if value > 0.5 else "OFF"
        if feature_label in ("agent_x", "agent_y"):
            axis = 0 if feature_label == "agent_x" else 1
            return str(int(round(value * self._coordinate_scale[axis])))
        if feature_label.startswith("g") and feature_label.endswith("_x"):
            return str(int(round(value * self._coordinate_scale[0])))
        if feature_label.startswith("g") and feature_label.endswith("_y"):
            return str(int(round(value * self._coordinate_scale[1])))
        return f"{value:.2f}"

    @property
    def t_render(self) -> str:
        return self._t_render

    @t_render.setter
    def t_render(self, t) -> None:
        self._t_render = t

    # helper methods
    def _get_neighborhood(
        self,
        row: int,
        col: int,
        radius: int = 1,
        ignore_diag: bool = False,
        return_object_type: Literal["agent"] | None = None,
    ) -> list[WorldObj] | NDArray:
        # neighborhood not same thing as adjacent, it's more general
        # get global coords to use
        x_min, x_max = max(row - radius, 0), min(row + radius + 1, self.width)
        y_min, y_max = max(col - radius, 0), min(col + radius + 1, self.height)

        if return_object_type is not None:
            objects = []
            # directly get the objects of the specified type from the grid
            for i in range(x_min, x_max):
                for j in range(y_min, y_max):
                    cell = self.grid.get(i, j)
                    if cell is not None and cell.type == return_object_type:
                        objects.append(cell)

            return objects

        grid = self.grid.encode()

        if ignore_diag:
            # get object encodings in a plus-shape centered on (row, col)
            grids = []
            grids.append(grid[x_min:x_max, col, :])
            grids.append(grid[row, y_min:y_max, :])
            return np.concatenate(grids)

        # get object encodings in a square centered on (row, col)
        return grid[x_min:x_max, y_min:y_max, :]

    def _check_valid_pos(self, pos: tuple[int, int], spawn: bool = False) -> bool:

        cell = self.grid.get(*pos)

        if spawn:
            # only allow agents to spawn on empty spaces
            # spawning on other objects causes those objects to permanently despawn
            return cell is None

        else:
            return cell is None or cell.can_overlap()
