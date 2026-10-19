<!-- source: https://challenge.tower-benchmark.com/docs/results/ | fetched 2026-10-15T03:27:24.205Z -->

# Results and videos

Open View result on an evaluated submission. The result identifies the model, release version and completed episode count.

Metric |
Definition |

Task Success Rate (TSR) |
Successful episodes / evaluated episodes. All prescribed operations and the stable final arrangement must succeed. |

Grasp Success Rate (GSR) |
Successful G operations / all planned G operations. |

Place Success Rate (PSR) |
Successful P operations / all planned P operations. |

Long-Horizon Progress Rate (LHPR) |
Successful G + P operations / all planned G + P operations. Successes after an earlier failure still count. |

Operation Disturbance Rate (ODR) |
Disturbed non-target block-occurrences / counted steps, where each episode contributes `G + P + 1 − task_success` steps. Lower is better. |

Counts are summed before division, both within each task variant and across the evaluated suite. Planned totals include skipped and unstarted operations. TSR, GSR, PSR and LHPR are shown as percentages; ODR is an unscaled ratio in block-occurrences per counted step and may exceed 1.

A disturbance counts a non-target block whose center moves more than 10 mm during an operation. Each block counts once within that operation and can count again in a later operation. Current targets, fixed foundations and tools are excluded. Disturbances during failed operations remain included. An unavailable measurement is shown as —.

The task-specific scorer supplies episode outcomes and operation counts. An evaluation is finalized after every planned episode has an accepted result. Protocol and infrastructure failures are tracked separately from task outcomes. The result includes each episode's counts, the scoring protocol, release identity and checksum.

New results also record the selected control period (`action_dt_s`) and display its rate. Leaderboard rankings are kept within the same evaluation release; 10 Hz and 30 Hz releases have separate rankings.

## Episode playback

Choose a repeat under Episode, then select Four cameras or an individual camera. The player supports play/pause, seeking and fullscreen. Videos remain accessible to the owning team through its signed-in session.

Static-camera views are displayed upright using recorded camera provenance; wrist views retain their recorded orientation. The browser transforms decoded display frames. The original video files and model-input images retain their original bytes.

The API streams accepted recording parts and supports HTTP byte ranges. Videos already uploaded with an evaluation are available without another simulation run.

## Publication

Submissions on the public challenge are official competition evaluations. Official status identifies the evaluation release; it does not bypass organizer review.

Evaluation and leaderboard publication have separate states. Evaluated means the result exists; awaiting review means an organizer has yet to approve it. Approval queues that exact result checksum for publication. A published row includes its leaderboard link and publication receipt. A new result revision requires a new review.
