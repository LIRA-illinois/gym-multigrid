from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv


def test_three_agent_two_hallway_map_uses_three_upper_and_five_merge_goals():
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=3,
        team_delay_prob=0.4,
    )

    try:
        tasks = env.navigation_task_catalog
        upper_start = tasks.task_for(0, 1)
        lower_start = tasks.task_for(0, 3)
        upper_merge = tasks.task_for(1, 2)
        lower_merge = tasks.task_for(3, 2)
        project_goal = tasks.task_for(2, 4)

        assert env.field_map.shape == (13, 14)
        assert len(task_config["tasks"]) == 5
        assert [
            (edge["from_state"], edge["to_state"])
            for edge in task_config["mdp"]["transitions"]
        ] == [(0, 1), (0, 3), (1, 2), (3, 2), (2, 4)]
        assert env.actions.UP is not None
        assert env.actions.DOWN is not None
        assert upper_start.goal_positions == tuple((6, y) for y in range(1, 4))
        assert lower_start.goal_positions == tuple((7, y) for y in range(7, 12))
        assert (
            upper_merge.goal_positions
            == lower_merge.goal_positions
            == tuple((9, y) for y in range(4, 9))
        )
        assert project_goal.goal_positions == tuple((12, y) for y in range(4, 9))
        assert upper_start.init_state_dist is not None
        assert len(upper_start.init_state_dist.states) == 20
        assert lower_start.init_state_dist is not None
        assert len(lower_start.init_state_dist.states) == 20
        assert upper_merge.init_state_dist is not None
        assert len(upper_merge.init_state_dist.states) == 1
        assert lower_merge.init_state_dist is not None
        assert len(lower_merge.init_state_dist.states) == 10
        assert project_goal.init_state_dist is not None
        assert len(project_goal.init_state_dist.states) == 10
        staging_positions = {
            (x, y)
            for x in (1, 2)
            for y in (5, 6, 7)
        }
        assert all(
            set(state).issubset(staging_positions)
            for state in upper_start.init_state_dist.states
        )
        assert all(
            state in lower_start.init_state_dist.states
            for state in upper_start.init_state_dist.states
        )
        assert all(
            pd.isna(env.field_map.iloc[y, x])
            for task in (
                upper_start,
                lower_start,
                upper_merge,
                project_goal,
            )
            for x, y in task.goal_positions
        )
        assert all(
            pd.isna(env.field_map.iloc[y, x])
            for task in task_config["tasks"]
            for x, y in task.get("shared_init_state_options", [])
        )
        wall_row = [
            x for x in range(env.field_map.shape[1]) if env.field_map.iloc[6, x] == "w"
        ]
        assert wall_row == [
            0,
            4,
            5,
            6,
            13,
        ]
        assert all(
            [x for x in range(env.field_map.shape[1]) if env.field_map.iloc[y, x] == "w"]
            == wall_row
            for y in (4, 5)
        )
        assert all(
            env.navigation_task_catalog[transition].failure_probability == 0.1
            and env.navigation_task_catalog[transition].failure_region
            == (4, 4, 7, 11)
            for transition in env.navigation_task_catalog
        )

        env.reset(options={"navigation_task_transition": [0, 1]})
        assert env.detector_groups == {}
        assert env._delay_candidate_agents.sum() == 3
    finally:
        env.close()


@pytest.mark.parametrize("n_agents", [3, 5, 7])
def test_team_size_layouts_support_matched_task_graph(n_agents):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    if n_agents == 5:
        task_config_name = "navigation_two_hallway_merge_5_agents.yaml"
        map_name = "2h_merge_project_goal_5_agents"
    elif n_agents == 7:
        task_config_name = "navigation_two_hallway_merge_7_agents.yaml"
        map_name = "2h_merge_project_goal_7_agents_large"
    else:
        task_config_name = "navigation_two_hallway_merge_3_agents.yaml"
        map_name = "2h_merge_project_goal_3_agents"
    task_config = yaml.safe_load((map_root / task_config_name).read_text())
    expected_shape = {3: (13, 14), 5: (23, 15), 7: (29, 17)}[n_agents]
    env = TeamNavigationEnv(
        map_name=map_name,
        width=None,
        height=None,
        n_agents=n_agents,
        hallway=False,
        goal_type="simultaneous_arrival",
        navigation_tasks=task_config["tasks"],
        n_agents_delay=n_agents,
        team_delay_prob=0.1,
    )

    try:
        transitions = [(0, 1), (0, 3), (1, 2), (3, 2), (2, 4)]
        assert task_config["n_agents"] == n_agents
        assert env.field_map.shape == expected_shape
        if n_agents == 3:
            wall_x, wall_rows = range(4, 7), range(4, 7)
        elif n_agents == 5:
            wall_x, wall_rows = range(5, 8), range(6, 15)
        elif n_agents == 7:
            wall_x, wall_rows = range(7, 10), range(8, 19)
        assert all(
            not pd.isna(env.field_map.iloc[y, x])
            for y in wall_rows
            for x in wall_x
        )
        assert [
            (edge["from_state"], edge["to_state"])
            for edge in task_config["mdp"]["transitions"]
        ] == transitions
        assert len(task_config["tasks"]) == len(transitions)

        for transition in transitions:
            task = env.navigation_task_catalog.task_for(*transition)
            assert task.goal_assignment == "shared_goal_set"
            if n_agents == 7:
                goal_x, goal_rows = {
                    (0, 1): (9, range(1, 8)),
                    (0, 3): (10, range(19, 28)),
                    (1, 2): (12, range(10, 19)),
                    (3, 2): (12, range(10, 19)),
                    (2, 4): (15, range(10, 19)),
                }[transition]
            elif n_agents == 5:
                goal_x, goal_rows = {
                    (0, 1): (7, range(1, 6)),
                    (0, 3): (8, range(15, 22)),
                    (1, 2): (10, range(8, 15)),
                    (3, 2): (10, range(8, 15)),
                    (2, 4): (13, range(8, 15)),
                }[transition]
            elif transition == (0, 1):
                goal_x, goal_rows = 6, range(1, 4)
            elif transition == (0, 3):
                goal_x, goal_rows = 7, range(7, 12)
            elif transition in ((1, 2), (3, 2)):
                goal_x, goal_rows = 9, range(4, 9)
            else:
                goal_x, goal_rows = 12, range(4, 9)
            expected_goals = tuple((goal_x, y) for y in goal_rows)
            assert len(task.goal_positions) == len(expected_goals)
            assert len(set(task.goal_positions)) == len(expected_goals)
            assert task.goal_positions == expected_goals
            assert task.init_state_dist is not None
            task_config_entry = next(
                item
                for item in task_config["tasks"]
                if (item["from_state"], item["to_state"]) == transition
            )
            expected_start_count = comb(
                len(task_config_entry["shared_init_state_options"]),
                n_agents,
            )
            assert len(task.init_state_dist.states) == expected_start_count
            assert all(
                len(state) == n_agents and len(set(state)) == n_agents
                for state in task.init_state_dist.states
            )
            assert all(
                pd.isna(env.field_map.iloc[y, x]) for x, y in task.goal_positions
            )
            assert all(
                pd.isna(env.field_map.iloc[y, x])
                for state in task.init_state_dist.states
                for x, y in state
            )
            assert task.failure_probability == 0.1
            expected_hazard = {
                3: (4, 4, 7, 11),
                5: (5, 5, 15, 21),
                7: (7, 7, 19, 27),
            }[n_agents]
            assert task.failure_region == expected_hazard

        expected_root_start_support = {
            3: {(x, y) for x in (1, 2) for y in range(5, 8)},
            5: {(x, y) for x in (1, 2) for y in range(10, 15)},
            7: {(x, y) for x in (1, 2) for y in range(12, 19)},
        }[n_agents]
        assert all(
            {tuple(position) for position in task["shared_init_state_options"]}
            == expected_root_start_support
            for task in task_config["tasks"][:2]
        )

        env.reset(options={"navigation_task_transition": [0, 1]})
        assert env._delay_candidate_agents.sum() == n_agents

        for task_config_entry in task_config["tasks"]:
            transition = [
                task_config_entry["from_state"],
                task_config_entry["to_state"],
            ]
            _, reset_info = env.reset(
                seed=1,
                options={
                    "navigation_task_transition": transition,
                    "navigation_init_state_dist": task_config_entry[
                        "near_goal_init_state_dist"
                    ],
                    "near_goal_start": True,
                },
            )
            agent_positions = [tuple(agent.pos) for agent in env.agents]
            assert reset_info["near_goal_start"] == 1
            assert len(agent_positions) == n_agents
            assert len(set(agent_positions)) == n_agents
            assert all(
                min(
                    abs(position[0] - goal[0]) + abs(position[1] - goal[1])
                    for goal in task_config_entry["goal_positions"]
                )
                == 1
                for position in agent_positions
            )
    finally:
        env.close()


def test_near_goal_starts_produce_simultaneous_arrival_samples():
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        goal_type="simultaneous_arrival",
        reward_config={
            "simultaneous_goal_reward_type": "per_step_arrival_group_size",
        },
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
    )
    actions_by_edge = {
        (0, 1): [env.actions.RIGHT] * 3,
        (1, 2): [env.actions.RIGHT] * 3,
        (3, 2): [env.actions.RIGHT] * 3,
        (2, 4): [env.actions.RIGHT] * 3,
    }

    try:
        for task in task_config["tasks"]:
            edge = (task["from_state"], task["to_state"])
            near_goal_dist = task["near_goal_init_state_dist"]
            _, reset_info = env.reset(
                seed=1,
                options={
                    "navigation_task_transition": list(edge),
                    "navigation_init_state_dist": near_goal_dist,
                    "near_goal_start": True,
                },
            )
            assert reset_info["near_goal_start"] == 1

            if edge == (0, 3):
                assert [tuple(agent.pos) for agent in env.agents] == [
                    (6, 7),
                    (6, 8),
                    (6, 9),
                ]
                _, _, terminated, truncated, info = env.step(
                    np.full(3, env.actions.STAY, dtype=int)
                )
                assert not terminated
                assert not truncated
                assert not info["route_hazard_checked"]
                assert not info["route_hazard_triggered"]
                assert not info["navigation_failure"]
                continue

            _, reward, terminated, truncated, info = env.step(
                np.asarray(actions_by_edge[edge], dtype=int)
            )

            assert terminated
            assert not truncated
            assert reward == pytest.approx(1.0)
            assert info["task_completed"]
            assert info["near_goal_task_completed"] == 1
            assert info["episode_delay_steps"] == 0
    finally:
        env.close()


@pytest.mark.parametrize(
    "transition",
    [(0, 1), (0, 3), (1, 2), (3, 2), (2, 4)],
)
def test_route_hazard_renders_red_for_every_task_without_changing_observations(
    transition,
):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=3,
        team_delay_prob=0.4,
    )

    try:
        env.reset(options={"navigation_task_transition": transition})

        grid_before_render = env.grid.encode()
        image = env.render_grid()
        full_image = env.render()
        grid_after_render = env.grid.encode()

        hazard_pixel = image[9 * env.tile_size + 16, 4 * env.tile_size + 16]
        sidebar_width = max(12 * env.tile_size, env.num_agents * 2 * env.tile_size)
        upscale = full_image.shape[1] // (env.width * env.tile_size + sidebar_width)
        full_hazard_pixel = full_image[
            (9 * env.tile_size + 16) * upscale,
            (4 * env.tile_size + 16) * upscale,
        ]
        assert hazard_pixel[0] > hazard_pixel[1] * 2
        assert hazard_pixel[0] > hazard_pixel[2] * 2
        assert full_hazard_pixel[0] > full_hazard_pixel[1] * 2
        assert full_hazard_pixel[0] > full_hazard_pixel[2] * 2
        np.testing.assert_array_equal(grid_before_render, grid_after_render)
    finally:
        env.close()


def test_route_hazard_checked_stays_in_global_state_not_agent_observation(
    monkeypatch,
):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
        chosen_move_prob=1.0,
    )

    class NonFailingRandom:
        def __init__(self, random_generator):
            self.random_generator = random_generator

        def random(self):
            return 0.5

        def __getattr__(self, name):
            return getattr(self.random_generator, name)

    try:
        observations, _ = env.reset(
            options={
                "navigation_task_transition": [0, 3],
                "navigation_init_state_dist": {
                    "states": [[[3, 7], [3, 8], [3, 9]]],
                    "probs": [1.0],
                },
            }
        )
        assert env.observation_space.shape == (3, 13)
        assert observations.shape == env.observation_space.shape
        assert "hazard_checked" not in env._observation_feature_labels(
            observations.shape[1]
        )

        monkeypatch.setattr(
            env, "np_random", NonFailingRandom(env.np_random)
        )
        observations, _, terminated, _, info = env.step(
            np.full(3, int(env.actions.RIGHT), dtype=int)
        )

        assert not terminated
        assert info["route_hazard_checked"]
        assert not info["navigation_failure"]
        assert observations.shape == (3, 13)
        assert env.state[-1] == 1.0
        np.testing.assert_array_equal(observations[:, -1], 0.0)

        rendered_text = []
        monkeypatch.setattr(
            env,
            "_put_scaled_text",
            lambda image, text, *args, **kwargs: rendered_text.append(text),
        )
        env._render_agent_observations_text(
            np.zeros((1, 1, 3), dtype=np.uint8),
            origin=(0, 0),
            width=20 * env.tile_size,
            scale=1,
        )
        assert "hazard_checked" not in rendered_text

        observations, _, _, _, info = env.step(
            np.full(3, int(env.actions.STAY), dtype=int)
        )
        assert not info["route_hazard_triggered"]
        assert env.state[-1] == 1.0
        np.testing.assert_array_equal(observations[:, -1], 0.0)
    finally:
        env.close()


def test_team_navigation_agents_render_without_lbf_labels():
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
    )

    try:
        env.reset(
            options={
                "navigation_task_transition": [0, 3],
                "navigation_init_state_dist": {
                    "states": [[[1, 5], [2, 5], [1, 6]]],
                    "probs": [1.0],
                },
            }
        )
        image = env.render_grid()
        agent = env.agents[0]
        x, y = agent.pos
        tile = image[
            y * env.tile_size + 2 : (y + 1) * env.tile_size - 2,
            x * env.tile_size + 2 : (x + 1) * env.tile_size - 2,
        ]

        assert not agent.show_index_level
        assert not np.any(np.all(tile > 240, axis=2))
    finally:
        env.close()


@pytest.mark.parametrize(
    ("failure_probability", "should_fail"),
    [(0.0, False), (1.0, True)],
)
@pytest.mark.parametrize(
    "transition",
    [(0, 1), (0, 3), (1, 2), (3, 2), (2, 4)],
)
def test_route_failure_triggers_for_each_navigation_task(
    failure_probability, should_fail, transition
):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    selected_task = next(
        task
        for task in task_config["tasks"]
        if (task["from_state"], task["to_state"]) == transition
    )
    selected_task["failure_probability"] = failure_probability
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
        chosen_move_prob=1.0,
    )

    try:
        env.reset(options={
            "navigation_task_transition": transition,
            "navigation_init_state_dist": {
                "states": [[[3, 7], [3, 8], [3, 9]]],
                "probs": [1.0],
            },
        })
        _, _, terminated, truncated, info = env.step(
            np.full(3, int(env.actions.RIGHT), dtype=int)
        )

        assert terminated is should_fail
        assert not truncated
        assert info["route_hazard_triggered"]
        assert info["route_hazard_checked"]
        assert info["navigation_failure"] is should_fail
        assert not info["task_completed"]
        if should_fail:
            assert env.state[-1] == 1.0
        else:
            _, _, terminated, _, info = env.step(
                np.full(3, int(env.actions.STAY), dtype=int)
            )
            assert not terminated
            assert not info["route_hazard_triggered"]

        failure_grid = env.render_grid()
        full_image = env.render()
        border_pixel = failure_grid[
            7 * env.tile_size,
            4 * env.tile_size + env.tile_size // 2,
        ]
        sidebar_width = max(12 * env.tile_size, env.num_agents * 2 * env.tile_size)
        upscale = full_image.shape[1] // (
            env.width * env.tile_size + sidebar_width
        )
        sidebar = full_image[
            :,
            env.width * env.tile_size * upscale :,
        ]
        red_text_pixels = (
            (sidebar[:, :, 0] > 200)
            & (sidebar[:, :, 1] < 100)
            & (sidebar[:, :, 2] < 100)
        )
        assert bool(np.all(border_pixel > 240)) is should_fail
        assert bool(red_text_pixels.any()) is should_fail
    finally:
        env.close()


def test_route_failure_triggers_when_only_one_agent_enters():
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    lower_task = next(
        task
        for task in task_config["tasks"]
        if (task["from_state"], task["to_state"]) == (0, 3)
    )
    lower_task["failure_probability"] = 1.0
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
        chosen_move_prob=1.0,
    )

    try:
        env.reset(
            options={
                "navigation_task_transition": [0, 3],
                "navigation_init_state_dist": {
                    "states": [[[3, 7], [1, 5], [2, 5]]],
                    "probs": [1.0],
                },
            }
        )
        _, _, terminated, _, info = env.step(
            np.full(3, int(env.actions.RIGHT), dtype=int)
        )

        assert sum(
            agent.pos[0] == 4 and 7 <= agent.pos[1] <= 11
            for agent in env.agents
        ) == 1
        assert terminated
        assert info["route_hazard_triggered"]
        assert info["navigation_failure"]
    finally:
        env.close()


@pytest.mark.parametrize(
    "transition",
    [(0, 1), (0, 3), (1, 2), (3, 2), (2, 4)],
)
def test_route_hazard_samples_once_for_simultaneous_team_entry(
    monkeypatch, transition
):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
        chosen_move_prob=1.0,
    )

    class CountingRandom:
        calls = 0

        def random(self):
            self.calls += 1
            return 0.5

    try:
        env.reset(options={
            "navigation_task_transition": transition,
            "navigation_init_state_dist": {
                "states": [[[3, 7], [3, 8], [3, 9]]],
                "probs": [1.0],
            },
        })
        for agent, position in zip(env.agents, [(4, 7), (4, 8), (4, 9)]):
            agent.pos = position

        rng = CountingRandom()
        monkeypatch.setattr(env, "np_random", rng)

        assert env._check_navigation_route_failure() == (True, False)
        assert env._check_navigation_route_failure() == (False, False)
        assert rng.calls == 1
    finally:
        env.close()


def test_route_hazard_latch_survives_task_switch_and_reset_options(monkeypatch):
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    task_config = yaml.safe_load(
        (map_root / "navigation_two_hallway_merge_3_agents.yaml").read_text()
    )
    env = TeamNavigationEnv(
        map_name="2h_merge_project_goal_3_agents",
        width=None,
        height=None,
        n_agents=3,
        hallway=False,
        navigation_tasks=task_config["tasks"],
        n_agents_delay=0,
        chosen_move_prob=1.0,
    )

    class CountingRandom:
        def __init__(self, random_generator):
            self.random_generator = random_generator
            self.calls = 0

        def random(self):
            self.calls += 1
            return 0.5

        def choice(self, *args, **kwargs):
            return self.random_generator.choice(*args, **kwargs)

    try:
        env.reset(options={"navigation_task_transition": [0, 3]})
        rng = CountingRandom(env.np_random)
        with monkeypatch.context() as patch:
            patch.setattr(env, "np_random", rng)
            for agent, position in zip(
                env.agents,
                [(4, 7), (5, 8), (6, 9)],
            ):
                agent.pos = position

            assert env._check_navigation_route_failure() == (True, False)
            env.activate_navigation_task(
                3,
                2,
                init_state_dist={
                    "states": [[[3, 7], [3, 8], [3, 9]]],
                    "probs": [1.0],
                },
            )
            for agent, position in zip(
                env.agents,
                [(4, 7), (5, 8), (6, 9)],
            ):
                agent.pos = position

            assert env._active_navigation_failure_checked
            assert env._check_navigation_route_failure() == (False, False)
            assert rng.calls == 1

        _, info = env.reset(options={"navigation_task_transition": [0, 3]})
        assert not env._active_navigation_failure_checked
        assert info["route_hazard_checked"] is False

        _, info = env.reset(
            options={
                "navigation_task_transition": [0, 3],
                "project_route_hazard_checked": True,
            }
        )
        assert env._active_navigation_failure_checked
        assert info["route_hazard_checked"] is True
    finally:
        env.close()
