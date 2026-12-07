from pathlib import Path

import pandas as pd
import yaml
from gym_multigrid.envs.team_navigation import TeamNavigationEnv


def test_three_agent_two_hallway_map_merges_at_five_cell_goal_sets():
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
        map_name="3ga_2h_merge_project_goal",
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
        assert upper_start.goal_positions == tuple((7, y) for y in range(1, 6))
        assert lower_start.goal_positions == tuple((7, y) for y in range(7, 12))
        assert (
            upper_merge.goal_positions
            == lower_merge.goal_positions
            == tuple((9, y) for y in range(4, 9))
        )
        assert project_goal.goal_positions == tuple((12, y) for y in range(4, 9))
        assert upper_start.init_state_dist is not None
        assert len(upper_start.init_state_dist.states) == 165
        assert lower_start.init_state_dist is not None
        assert len(lower_start.init_state_dist.states) == 165
        assert upper_merge.init_state_dist is not None
        assert len(upper_merge.init_state_dist.states) == 10
        assert lower_merge.init_state_dist is not None
        assert len(lower_merge.init_state_dist.states) == 10
        assert project_goal.init_state_dist is not None
        assert len(project_goal.init_state_dist.states) == 10
        assert all(
            all(x == 1 for x, _ in state)
            for state in upper_start.init_state_dist.states
        )
        assert all(
            all(x == 1 for x, _ in state)
            for state in lower_start.init_state_dist.states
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

        env.reset(options={"navigation_task_transition": [0, 1]})
        assert env.detector_groups == {}
        assert env._delay_candidate_agents.sum() == 3
    finally:
        env.close()
