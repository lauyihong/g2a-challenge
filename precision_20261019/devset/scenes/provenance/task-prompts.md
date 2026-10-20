<!-- source: https://challenge.tower-benchmark.com/docs/task-prompts/ | fetched 2026-10-15T03:27:24.205Z -->

# Use the instruction supplied with each observation

The language prompt is `observation.instruction`. It comes from the organizer’s selected task release and accompanies every inference request. Pass it to your model’s text input; use `task_variant` to select a task-specific adapter if needed.

```
# Inside your model adapter:
prompt = observation["instruction"]
task_variant = observation["task_variant"]

# The reference server calls your inference function as:
actions = predict(
    observation, prompt=prompt,
    seed=sample_seed(base_seed, sample_index),
)
```

The competition instructions are:

Variants |
Instruction |

Task1-2, Task1-3 |
Use both arms cooperatively to transfer the Jenga tower to the designated target position. |

Task2-2, Task2-3 |
Use both arms cooperatively to transfer the cross-shaped Jenga tower to the designated target position. |

Task3-2, Task3-3 |
Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position. |

Task4-2, Task4-3 |
Push the designated block from the full-layer Jenga tower while preserving the required tower structure. |

Task5-2, Task5-3 |
Use both arms to insert a block into the designated empty slot of the two-block Jenga tower. |

An adapter for a model that accepts a field named `prompt` maps `observation["instruction"]` to that field. The wire field remains `instruction`. Read it on every request so one endpoint can serve multiple tasks. Connection metadata does not set or override the task prompt.

Tasks use their full variant IDs, such as `task2-3_cross_tower_transfer_3`, `task4-2_full_tower_pushdown_2`, and `task5-3_tower_insertion_3`. Exact text and settings come from the selected release.

A robustness-release submission runs ten episodes per task, each with a 210-second simulation limit. Selecting all ten tasks runs 100 episodes at either 10 Hz or 30 Hz. The Task1–3 selection retains 60 episodes at either rate. Read the selected track's `action_dt_s`; qualification and results remain separate for each control rate.

The foundation blocks, table, robot mounts, robot dynamics, camera calibration, and destination anchors stay fixed. Randomization applies to movable blocks and scene lighting. Each task includes the following ten cases, presented in a shuffled order:

Case |
Variation |

Nominal |
Original scene, mass, friction, and lighting |

Lightweight |
Shared movable-block mass multiplier of 0.4–0.7× |

Heavy |
Shared movable-block mass multiplier of 1.4–2.0× |

Uneven weights |
Independent movable-block mass multipliers of 0.4–2.0× |

Slippery |
Movable-block static friction 0.15–0.30; dynamic friction 0.07–0.14 |

High friction |
Movable-block static friction 0.9–1.3; dynamic friction 0.5–0.8 |

Shifted assembly |
Movable assembly XY displacement up to 15 mm per axis; yaw up to 10° |

Irregular layers |
Supported movable-layer XY displacement up to 8 mm per axis; yaw up to 5° |

Lighting |
Intensity 0.25–2.0×; colour temperature 3000–8500 K; light azimuth variation up to 60° |

Combined |
Per-block mass 0.5–1.8×; mixed low/high friction; assembly XY displacement up to 10 mm per axis and yaw up to 8°; lighting intensity 0.4–1.6× |

Mass multipliers refer to each block's original mass. Pose samples are checked against support and collision constraints; starting heights follow the supporting surfaces. Each configuration stays constant throughout its episode. Official settings are frozen for every participant within a release. The scene commitment is included in the downloaded track manifest; official scene seeds are withheld during the competition and released afterward for reproduction.

Task5 pose cases vary the source blocks; destination channel walls, roofs, and insertion goals retain their original positions. Mass and friction cases still cover the movable destination blocks. Task4 preserves the prescribed push order.

Historical nominal releases retain their original five episodes per task and their original scores.
