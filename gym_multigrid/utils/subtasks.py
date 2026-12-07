from abc import ABC
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any, Literal, TypeVar

import numpy as np

from gym_multigrid.core.grid import Grid
from gym_multigrid.core.object import AgentGoal, Door, Wall, WorldObj, Zone
from gym_multigrid.core.world import World
from gym_multigrid.typing_utils import Position


def expand_independent_position_options(
    options: list[list[list[int]]] | tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Expand per-agent position options into uniformly weighted joint states."""
    normalized_options = tuple(
        tuple(tuple(position) for position in agent_options)
        for agent_options in options
    )
    if not normalized_options or any(
        len(agent_options) == 0 for agent_options in normalized_options
    ):
        raise ValueError("Each agent must have at least one initial position option.")
    return tuple(
        tuple(position for position in joint_state)
        for joint_state in product(*normalized_options)
    )


def expand_shared_position_options(
    options: list[list[int]] | tuple[tuple[int, int], ...],
    num_agents: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Expand a common position support into exchangeable joint states."""
    normalized_options = tuple(tuple(position) for position in options)
    if num_agents <= 0:
        raise ValueError("The number of agents must be positive.")
    if not normalized_options:
        raise ValueError("Shared initial-position options cannot be empty.")
    if len(set(normalized_options)) != len(normalized_options):
        raise ValueError("Shared initial-position options must be unique.")
    if len(normalized_options) < num_agents:
        raise ValueError(
            "Shared initial-position options must contain at least one "
            "distinct position per agent."
        )
    return tuple(
        tuple(position for position in joint_state)
        for joint_state in combinations(normalized_options, num_agents)
    )


def expand_grouped_shared_position_options(
    groups: list[list[list[int]]] | tuple[tuple[tuple[int, int], ...], ...],
    num_agents: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Expand shared support while selecting at most one position per group."""
    normalized_groups = tuple(
        tuple(tuple(position) for position in group)
        for group in groups
    )
    if not normalized_groups or any(not group for group in normalized_groups):
        raise ValueError("Shared initial-position groups cannot be empty.")
    if num_agents <= 0:
        raise ValueError("The number of agents must be positive.")
    if len(normalized_groups) < num_agents:
        raise ValueError(
            "Shared initial-position groups must contain at least one group "
            "per agent."
        )
    all_positions = [
        position
        for group in normalized_groups
        for position in group
    ]
    if len(set(all_positions)) != len(all_positions):
        raise ValueError("Shared initial-position groups must be disjoint.")

    states = []
    for selected_groups in combinations(range(len(normalized_groups)), num_agents):
        for selected_positions in product(
            *(normalized_groups[index] for index in selected_groups)
        ):
            states.append(tuple(sorted(selected_positions)))
    return tuple(states)


@dataclass
class EnvObjectGroup:
    """configure a set of env objects
    Parameters
    ----------
    obj_type : str
        type of object
    group_index : int
        unique index for the group of objects
    pos : tuple[tuple[int, int], ...]
        object position
    color : str
        object color
    spawned_subtask_indices : tuple[int, ...]
        tuple of subtasks where the objects appear in the environment
    fill_mode : Literal["empty", "filled"]] | None
        empty places objects at the positions in the list, filled makes a filled-in square of the objects
    """

    obj_type: str
    group_index: int
    pos: tuple[tuple[int, int], ...]
    color: str
    spawned_subtask_indices: tuple[int, ...]
    fill_mode: Literal["empty", "filled"] | None


@dataclass
class PositionDist:
    """
    Discrete state distribution

    Parameters
    ----------
    states : tuple[tuple[int, int], ...]
        States
    probs : list[float]
        Probabilities of each state
    """

    states: tuple[tuple[int, int], ...]
    probs: tuple[float, ...]

    def __post_init__(self) -> None:
        if not np.isclose(np.sum(self.probs), 1.0):
            raise ValueError("Position distribution probabilities must sum to 1.")

    @classmethod
    def uniform_independent(
        cls,
        options: list[list[list[int]]] | tuple[tuple[tuple[int, int], ...], ...],
    ) -> "PositionDist":
        states = expand_independent_position_options(options)
        probability = 1.0 / len(states)
        return cls(states=states, probs=(probability,) * len(states))

    @classmethod
    def uniform_shared(
        cls,
        options: list[list[int]] | tuple[tuple[int, int], ...],
        num_agents: int,
    ) -> "PositionDist":
        states = expand_shared_position_options(options, num_agents)
        probability = 1.0 / len(states)
        return cls(states=states, probs=(probability,) * len(states))

    @classmethod
    def uniform_grouped_shared(
        cls,
        groups: list[list[list[int]]]
        | tuple[tuple[tuple[int, int], ...], ...],
        num_agents: int,
    ) -> "PositionDist":
        states = expand_grouped_shared_position_options(groups, num_agents)
        probability = 1.0 / len(states)
        return cls(states=states, probs=(probability,) * len(states))


@dataclass
class SubtaskData:
    """manages HLMDP subtask data
    edge: tuple[int, int]
        edge in the HLMDP that this subtask is associated with
    idx: int
        unique index for this subtask
    final_state: tuple[tuple[int, int], ...]
        final state the agents reach to complete the subtask
    termination_condition: Literal["reach_assigned_final_state"]
        possible conditions to end the subtask. "reach_assigned_final_state" is the only supported condition
    init_state_dist: tuple[tuple[float, tuple[tuple[int, int], ...]], ...] | None
        initial state distribution for this subtask
    """

    # directed edge, defines predecessor and successor state to this subtask
    edge: tuple[int, int]
    idx: int
    final_state: tuple[tuple[int, int], ...]
    termination_condition: Literal["reach_assigned_final_state"]

    # stuff that only needs to be specified when interfacing with a gymnasium env
    init_state_dist: PositionDist | None = None


@dataclass(frozen=True)
class NavigationTaskData:
    """Concrete navigation task selected by a directed HL transition."""

    from_state: int
    to_state: int
    goal_positions: tuple[Position, ...]
    init_state_dist: PositionDist | None
    task_id: str | None = None
    goal_assignment: Literal[
        "per_agent", "one_to_one", "shared_goal_set"
    ] = "per_agent"
    goal_position_options_by_agent: tuple[tuple[Position, ...], ...] = ()
    failure_probability: float = 0.0
    failure_region: tuple[int, int, int, int] | None = None

    @property
    def state(self) -> int:
        """Destination-state alias for older callers."""
        return self.to_state

    def __post_init__(self) -> None:
        if len(self.goal_positions) == 0:
            raise ValueError("A navigation task must assign at least one goal.")

        if len(set(self.goal_positions)) != len(self.goal_positions):
            raise ValueError("Navigation task goal positions must be unique.")

        if self.goal_assignment not in {
            "per_agent",
            "one_to_one",
            "shared_goal_set",
        }:
            raise ValueError(
                "Navigation task goal_assignment must be 'per_agent', "
                "'one_to_one', or 'shared_goal_set'."
            )
        if self.goal_assignment == "one_to_one" and len(
            self.goal_position_options_by_agent
        ) not in {0, len(self.goal_positions)}:
            raise ValueError(
                "One-to-one navigation tasks cannot use per-agent goal options."
            )

        if self.init_state_dist is not None and len(self.init_state_dist.states) == 0:
            raise ValueError("A navigation task must define spawn positions.")

        failure_probability = float(self.failure_probability)
        if not np.isfinite(failure_probability) or not 0.0 <= failure_probability <= 1.0:
            raise ValueError("Navigation task failure_probability must be in [0, 1].")
        if failure_probability > 0.0 and self.failure_region is None:
            raise ValueError(
                "A navigation task with a nonzero failure_probability must define "
                "a failure_region."
            )
        if self.failure_region is not None:
            x_min, x_max, y_min, y_max = self.failure_region
            if x_min > x_max or y_min > y_max:
                raise ValueError("Navigation task failure_region bounds are invalid.")
        object.__setattr__(self, "failure_probability", failure_probability)

    @property
    def has_multiple_goal_options(self) -> bool:
        """Whether at least one agent has more than one assigned goal option."""
        return bool(
            self.goal_position_options_by_agent
            and any(
                len(options) > 1
                for options in self.goal_position_options_by_agent
            )
        )


class NavigationTaskCatalog:
    """Validated mapping from directed HL transitions to navigation tasks."""

    def __init__(self, tasks: dict[tuple[int, int], NavigationTaskData]) -> None:
        self._tasks = dict(tasks)
        self._validate_successor_initial_states()

    def _validate_successor_initial_states(self) -> None:
        for predecessor in self._tasks.values():
            successors = [
                task
                for task in self._tasks.values()
                if task is not predecessor and task.from_state == predecessor.to_state
            ]
            for successor in successors:
                if successor.init_state_dist is None:
                    continue
                if predecessor.goal_assignment == "one_to_one":
                    valid_successor_states = all(
                        len(state) == len(predecessor.goal_positions)
                        and set(state) == set(predecessor.goal_positions)
                        for state in successor.init_state_dist.states
                    )
                    if not valid_successor_states:
                        raise ValueError(
                            "Successor navigation task "
                            f"{successor.from_state}->{successor.to_state} must "
                            "start from one-to-one assignments of the predecessor "
                            "task's goal positions: "
                            f"{predecessor.from_state}->{predecessor.to_state}."
                        )
                    continue
                if predecessor.has_multiple_goal_options:
                    valid_successor_states = all(
                        len(state) == len(predecessor.goal_position_options_by_agent)
                        and all(
                            position in predecessor.goal_position_options_by_agent[
                                agent_index
                            ]
                            for agent_index, position in enumerate(state)
                        )
                        for state in successor.init_state_dist.states
                    )
                    if not valid_successor_states:
                        raise ValueError(
                            "Successor navigation task "
                            f"{successor.from_state}->{successor.to_state} must "
                            "start from per-agent options of the predecessor "
                            "task's goal positions: "
                            f"{predecessor.from_state}->{predecessor.to_state}."
                        )
                    continue
                expected_states = (predecessor.goal_positions,)
                expected_probs = (1.0,)
                if successor.init_state_dist.states != expected_states or (
                    successor.init_state_dist.probs != expected_probs
                ):
                    raise ValueError(
                        "Successor navigation task "
                        f"{successor.from_state}->{successor.to_state} must start "
                        "from the predecessor task's goal positions: "
                        f"{predecessor.from_state}->{predecessor.to_state}."
                    )

    @classmethod
    def from_configs(
        cls,
        task_configs: list[dict[str, Any]] | dict[int, dict[str, Any]] | dict[str, Any],
        num_agents: int,
        width: int,
        height: int,
    ) -> "NavigationTaskCatalog":
        if isinstance(task_configs, dict) and "tasks" in task_configs:
            configs = task_configs["tasks"]
        elif isinstance(task_configs, dict):
            configs = task_configs.values()
        else:
            configs = task_configs

        tasks: dict[tuple[int, int], NavigationTaskData] = {}
        for config in configs:
            to_state = int(
                config["to_state"] if "to_state" in config else config["state"]
            )
            from_state = int(
                config["from_state"] if "from_state" in config else to_state
            )
            raw_goal_positions = config["goal_positions"]
            goal_assignment = config.get("goal_assignment", "per_agent")
            nested_goal_positions = bool(
                raw_goal_positions
                and isinstance(raw_goal_positions[0], (list, tuple))
                and any(
                    isinstance(value, (list, tuple))
                    for value in raw_goal_positions[0]
                )
            )
            if nested_goal_positions:
                goal_position_options_by_agent = tuple(
                    tuple(tuple(position) for position in agent_options)
                    for agent_options in raw_goal_positions
                )
                goal_positions = tuple(dict.fromkeys(
                    position
                    for agent_options in goal_position_options_by_agent
                    for position in agent_options
                ))
            else:
                goal_positions = tuple(
                    tuple(position) for position in raw_goal_positions
                )
                if goal_assignment == "shared_goal_set":
                    goal_position_options_by_agent = ()
                else:
                    goal_position_options_by_agent = tuple(
                        (position,) for position in goal_positions
                    )
            if goal_assignment == "shared_goal_set":
                if nested_goal_positions:
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} with "
                        "shared_goal_set must define a flat goal_positions list."
                    )
                goal_position_options_by_agent = tuple(
                    goal_positions for _ in range(num_agents)
                )
            spawn_config = config.get("init_state_dist")
            spawn_options = config.get("init_state_options")
            shared_spawn_options = config.get("shared_init_state_options")
            grouped_shared_spawn_options = config.get("shared_init_state_groups")
            configured_spawn_sources = sum(
                source is not None
                for source in (
                    spawn_config,
                    spawn_options,
                    shared_spawn_options,
                    grouped_shared_spawn_options,
                )
            )
            if configured_spawn_sources > 1:
                raise ValueError(
                    f"Navigation task {from_state}->{to_state} cannot define "
                    "multiple initial-state specifications."
                )
            raw_failure_region = config.get("failure_region")
            failure_region = None
            if raw_failure_region is not None:
                if not isinstance(raw_failure_region, dict):
                    raise TypeError(
                        f"Navigation task {from_state}->{to_state} failure_region "
                        "must define x and y bounds."
                    )
                x_bounds = raw_failure_region.get("x")
                y_bounds = raw_failure_region.get("y")
                if (
                    not isinstance(x_bounds, (list, tuple))
                    or len(x_bounds) != 2
                    or not isinstance(y_bounds, (list, tuple))
                    or len(y_bounds) != 2
                ):
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} failure_region "
                        "must provide two inclusive bounds for x and y."
                    )
                bounds = tuple(x_bounds) + tuple(y_bounds)
                if any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in bounds
                ):
                    raise TypeError("Navigation task failure_region bounds must be integers.")
                failure_region = (
                    int(x_bounds[0]),
                    int(x_bounds[1]),
                    int(y_bounds[0]),
                    int(y_bounds[1]),
                )
                if (
                    failure_region[0] < 0
                    or failure_region[1] >= width
                    or failure_region[2] < 0
                    or failure_region[3] >= height
                ):
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} failure_region "
                        "must be within the environment bounds."
                    )
            spawn_states = ()
            if configured_spawn_sources == 0:
                init_state_dist = None
            elif spawn_config is not None:
                spawn_states = tuple(
                    tuple(tuple(position) for position in joint_state)
                    for joint_state in spawn_config["states"]
                )
                init_state_dist = PositionDist(
                    states=spawn_states,
                    probs=tuple(spawn_config["probs"]),
                )
            elif spawn_options is not None:
                if len(spawn_options) != num_agents:
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} must define "
                        "one initial-position option list per agent."
                    )
                init_state_dist = PositionDist.uniform_independent(spawn_options)
            else:
                if shared_spawn_options is not None:
                    init_state_dist = PositionDist.uniform_shared(
                        shared_spawn_options,
                        num_agents,
                    )
                else:
                    init_state_dist = PositionDist.uniform_grouped_shared(
                        grouped_shared_spawn_options,
                        num_agents,
                    )
            task = NavigationTaskData(
                from_state=from_state,
                to_state=to_state,
                goal_positions=goal_positions,
                init_state_dist=init_state_dist,
                task_id=config.get("id"),
                goal_assignment=goal_assignment,
                goal_position_options_by_agent=goal_position_options_by_agent,
                failure_probability=config.get("failure_probability", 0.0),
                failure_region=failure_region,
            )
            if (
                task.goal_assignment == "one_to_one"
                and len(goal_positions) != num_agents
            ):
                raise ValueError(
                    f"Navigation task {from_state}->{to_state} with one-to-one "
                    "goals must define exactly one goal position per agent."
                )
            if nested_goal_positions:
                if len(goal_position_options_by_agent) != num_agents:
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} must define "
                        "one goal-position option list per agent."
                    )
                for agent_options in goal_position_options_by_agent:
                    if len(agent_options) == 0:
                        raise ValueError(
                            f"Navigation task {from_state}->{to_state} must define "
                            "at least one goal position per agent."
                        )
            elif (
                goal_assignment != "shared_goal_set"
                and len(goal_positions) != num_agents
            ):
                raise ValueError(
                    f"Navigation task {from_state}->{to_state} must define exactly "
                    "one goal position per agent."
                )
            if any(len(joint_state) != num_agents for joint_state in spawn_states):
                raise ValueError(
                    f"Navigation task {from_state}->{to_state} must define one spawn per agent."
                )
            validation_positions = goal_positions + tuple(
                position
                for agent_options in goal_position_options_by_agent
                for position in agent_options
            ) + tuple(
                position for joint_state in spawn_states for position in joint_state
            )
            for position in validation_positions:
                x, y = position
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(
                        f"Navigation task {from_state}->{to_state} contains out-of-bounds position {position}."
                    )
            key = (from_state, to_state)
            if key in tasks:
                raise ValueError(f"Duplicate navigation task transition: {key}")
            tasks[key] = task
        return cls(tasks)

    def __contains__(self, state_or_transition: int | tuple[int, int]) -> bool:
        if isinstance(state_or_transition, tuple):
            return state_or_transition in self._tasks
        return any(to_state == state_or_transition for _, to_state in self._tasks)

    def __getitem__(
        self, state_or_transition: int | tuple[int, int]
    ) -> NavigationTaskData:
        if isinstance(state_or_transition, tuple):
            return self._tasks[state_or_transition]

        matches = [
            task
            for _, task in self._tasks.items()
            if task.to_state == state_or_transition
        ]
        if len(matches) != 1:
            raise KeyError(
                f"Destination state {state_or_transition} is ambiguous; provide (from_state, to_state)."
            )
        return matches[0]

    def __bool__(self) -> bool:
        return bool(self._tasks)

    def __iter__(self):
        return iter(self._tasks)

    def task_for(self, from_state: int, to_state: int) -> NavigationTaskData:
        task = self._tasks.get((from_state, to_state))
        if task is not None:
            return task

        matches = [task for _, task in self._tasks.items() if task.to_state == to_state]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"No navigation task configured for {from_state}->{to_state}.")

    def first_transition(self, from_state: int | None = None) -> tuple[int, int]:
        transitions = sorted(self._tasks)
        if from_state is not None:
            transitions = [
                transition for transition in transitions if transition[0] == from_state
            ]
        if not transitions:
            raise KeyError(f"No navigation task configured from {from_state}.")
        return transitions[0]

    def first_state(self) -> int:
        if not self._tasks:
            raise ValueError("Navigation task catalog is empty.")
        return min(task.to_state for task in self._tasks.values())

    def last_state(self) -> int:
        if not self._tasks:
            raise ValueError("Navigation task catalog is empty.")
        return max(task.to_state for task in self._tasks.values())


@dataclass
class StateData:
    """Manages HLMDP state data"""

    # data for a single HLMDP state
    idx: int
    outgoing_init_state_dist: PositionDist

    # incoming_subtask_indices: list | None = None
    # outgoing_subtask_indices: list | None = None

    # not necessary for training in independent subtasks
    # def __post_init__(self):
    #     # it is bad practice to have lists as default function args (say, in __init__), so we do that here instead
    #     # __post_init__ is called after everything else in __init__ for dataclasses
    #     self.incoming_subtask_indices = []
    #     self.outgoing_subtask_indices = []


@dataclass
class HLMDPConfig:
    """Manages HLMDP state and subtask data"""

    state_data_tuple: tuple[StateData, ...]
    subtask_data_tuple: tuple[SubtaskData, ...]

    state_data: dict[int, StateData] | None = None
    subtask_data: dict[int, SubtaskData] | None = None

    def __post_init__(self) -> None:
        self._build_data_dicts()
        # self._add_edge_data()
        self._add_init_state_dist_data()

    def _build_data_dicts(self) -> None:
        self.state_data = {state.idx: state for state in self.state_data_tuple}
        self.subtask_data = {
            subtask.idx: subtask for subtask in self.subtask_data_tuple
        }

    # def _add_edge_data(self):
    #     """adds outgoing and incoming edges to the state data
    #     """
    #     for subtask in self.subtask_data:
    #         predecessor_state_index = subtask.edge[0]
    #         successor_state_index = subtask.edge[1]

    #         for state in self.state_data:
    #             if state.idx == predecessor_state_index:
    #                 state.outgoing_subtask_indices.append(subtask.idx)
    #             elif state.idx == successor_state_index:
    #                 state.incoming_subtask_indices.append(subtask.idx)

    def _add_init_state_dist_data(self) -> None:
        # adds initial state distribution data to the subtask data based on its outgoing edge
        if self.subtask_data is None or self.state_data is None:
            raise ValueError("Subtask data is not initialized.")
        for _, data in self.subtask_data.items():
            outgoing_state_index = data.edge[0]
            data.init_state_dist = self.state_data[
                outgoing_state_index
            ].outgoing_init_state_dist


class ObjectGroup(ABC):
    def __init__(
        self,
        obj_type: str,
        group_index: int,
        pos: tuple[tuple[int, int] | tuple[int, int, int, int], ...],
        spawned_subtask_indices: tuple[int, ...],
        color: str,
        fill_mode: Literal["empty", "filled"] = "filled",
        object_options: dict[str, type[WorldObj]] = {
            "goal": AgentGoal,
            "door": Door,
            "zone": Zone,
            "wall": Wall,
        },
    ) -> None:
        """
        Initializes the object group.

        Parameters
        ----------
        obj_type : str
            Type of the object.
        group_index : int
            Group index of the object.
        spawned_subtask_indices: tuple[int, ...]
            tuple of ints that tell which subtasks this group of objects will spawn during
        pos : tuple[tuple[int, int] | tuple[int, int, int, int], ...]
            Positions of the objects.
            A tuple element can be either a tuple of two integers or a tuple of four integers.
            - (x, y): Position of the object.
            - (x, y, w, h): Position and size of the object.
        fill_mode : Literal["empty", "filled"] = "filled"
            Fill mode of the object.
            - "empty": Empty fill mode.
            - "filled": Filled fill mode.
        """
        self.obj_type: str = obj_type
        self.group_index: int = group_index
        self.spawned_subtask_indices = spawned_subtask_indices
        self.color: str = color
        self.object_options: dict[str, type[WorldObj]] = object_options

        pos_list: list[tuple[int, int]] = []
        for p in pos:
            if len(p) == 2:
                pos_list.append(p)
            elif len(p) == 4:
                if fill_mode == "empty":
                    pos_list += self._rect_empty(*p)
                elif fill_mode == "filled":
                    pos_list += self._rect_filled(*p)
                else:
                    raise ValueError(f"Invalid fill mode: {fill_mode}")
            else:
                raise ValueError(f"Invalid position: {p}. The length should be 2 or 4.")

        self.pos: tuple[Position, ...] = tuple(pos_list)

    def put_objects(self, grid: Grid, world: World) -> None:
        """
        Places the objects on the grid.

        Parameters
        ----------
        grid : Grid
            Global grid from the env to place the objects.
        world : World
            World to place the objects.
        """
        for pos in self.pos:
            obj: WorldObj = self._init_obj(world)
            self._put_obj(grid, pos, obj)

    def _init_obj(self, world: World) -> WorldObj:
        """
        Defines the initialization of the object.
        """
        return self.object_options[self.obj_type](
            world, type=self.obj_type, color=self.color
        )

    def _put_obj(self, grid: Grid, pos: tuple[int, int], obj: WorldObj) -> None:
        """
        Places the object on the grid.

        Parameters
        ----------
        grid : Grid
            Global grid from the env to place the object.
        pos : tuple[int, int]
            Position to place the object.
        obj : WorldObj
            Object to place.
        """

        obj.init_pos = pos
        obj.pos = pos
        grid.set(*pos, obj)

    def apply_obj_action(
        self, action: str, grid: Grid, args: dict[str, Any] = {}
    ) -> Any:
        """
        Applies the action to each object in the group.

        Parameters
        ----------
        action : str
            Action to apply.
        args : dict[str, Any] = {}
            Arguments for the action.

        Returns
        -------
        outputs : list[Any]
            Outputs of the action for each object in the group.
        """
        outputs: list[Any] = []
        for pos in self.pos:
            obj: WorldObj | None = grid.get(*pos)
            outputs.append(getattr(obj, action)(**args))

        return outputs

    def call_action(self, action: str, args: dict[str, Any] = {}) -> Any:
        return getattr(self, action)(**args)

    def _horz_fill(
        self,
        x: int,
        y: int,
        length: int,
    ) -> list[tuple[int, int]]:
        pos_list: list[tuple[int, int]] = [(x + i, y) for i in range(length)]
        return pos_list

    def _vert_fill(
        self,
        x: int,
        y: int,
        length: int,
    ) -> list[tuple[int, int]]:
        pos_list: list[tuple[int, int]] = [(x, y + i) for i in range(length)]
        return pos_list

    def _rect_empty(self, x: int, y: int, w: int, h: int) -> list[tuple[int, int]]:
        pos_list: list[tuple[int, int]] = (
            self._horz_fill(x, y, w)
            + self._horz_fill(x, y + h - 1, w)
            + self._vert_fill(x, y, h)
            + self._vert_fill(x + w - 1, y, h)
        )

        return pos_list

    def _rect_filled(self, x: int, y: int, w: int, h: int) -> list[tuple[int, int]]:
        pos_list: list[tuple[int, int]] = [
            (x + i, y + j) for i in range(w) for j in range(h)
        ]

        return pos_list


ObjGroupT = TypeVar("ObjGroupT", bound=ObjectGroup)
