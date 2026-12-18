from pathlib import Path

import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv
from gym_multigrid.utils.subtasks import NavigationTaskCatalog


def test_long_hall_map_preserves_task_continuity_and_curriculum_starts():
    map_root = (
        Path(__file__).parents[1]
        / "gym_multigrid"
        / "envs"
        / "maps"
        / "team_navigation"
    )
    with (map_root / "navigation_branching_long_hall.yaml").open() as config_file:
        config = yaml.safe_load(config_file)

    catalog = NavigationTaskCatalog.from_configs(
        config["tasks"],
        num_agents=3,
        width=14,
        height=7,
    )

    expected_distances = {
        (0, 1): 10,
        (0, 2): 11,
        (1, 3): 10,
        (2, 3): 11,
        (3, 4): 10,
    }
    for task_config in config["tasks"]:
        edge = (task_config["from_state"], task_config["to_state"])
        task = catalog.task_for(*edge)
        assert task.init_state_dist is not None
        assert len(task.goal_positions) == 3

        full_start = task.init_state_dist.states[0]
        distances = [
            abs(goal[0] - start[0]) + abs(goal[1] - start[1])
            for start, goal in zip(full_start, task.goal_positions, strict=True)
        ]
        assert distances == [expected_distances[edge]] * 3

        near_start = task_config["near_goal_init_state_dist"]["states"][0]
        near_distances = [
            abs(goal[0] - start[0]) + abs(goal[1] - start[1])
            for start, goal in zip(near_start, task.goal_positions, strict=True)
        ]
        assert near_distances == [1, 1, 1]

    env = TeamNavigationEnv(
        map_name="3ga_1r_long_hall",
        width=None,
        height=None,
        n_agents=3,
        navigation_task_catalog=catalog,
    )
    try:
        obs, _ = env.reset(
            seed=2026,
            options={"navigation_task_transition": [0, 1]},
        )
        assert env.field_map.shape == (7, 14)
        assert tuple(tuple(agent.pos) for agent in env.agents) == (
            (1, 1),
            (1, 3),
            (1, 5),
        )
        assert obs.shape == (3, 5)

        env.reset(
            seed=2026,
            options={
                "navigation_task_transition": [0, 1],
                "navigation_init_state_dist": config["tasks"][0][
                    "near_goal_init_state_dist"
                ],
            },
        )
        assert tuple(tuple(agent.pos) for agent in env.agents) == (
            (10, 1),
            (10, 3),
            (10, 5),
        )
    finally:
        env.close()
