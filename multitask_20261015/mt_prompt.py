"""Prompt rule of the multi-task pi0.5 policy, shared by training (train_mt.py) and serving (the later adapter).

User decision 2026-10-15 (in chat): the prompt is identical in training and serving:
    prompt = <instruction> + LAYER_SUFFIX[layers of task_variant]
    LAYER_SUFFIX = ' (two-layer variant)' for variant ids ending in _2, ' (three-layer variant)' for _3.
  * Training: <instruction> = OFFICIAL_INSTRUCTION[family of task_variant] (training_prompt(task_variant)).
  * Serving:  <instruction> = observation["instruction"] verbatim, the suffix from observation["task_variant"]
    (prompt_for(observation["task_variant"], observation["instruction"])); check_instruction() reports whether the
    served text differs from the official text (it never changes the prompt; like prompt_for it raises for a
    task_variant outside OFFICIAL_VARIANTS, see its docstring).
  * The dataset's HDF5 `instruction` attribute is NOT a prompt: it stays recorded in the protocol/audits as the
    dataset instruction only. NEVER read a prompt from comparison_mt/data_protocol_mt.json: its tasks[<task>]['prompt']
    field (name kept by the unchanged prepare_mt.py, the protocol is written once) holds that dataset instruction, not
    the model prompt. Model prompts come only from this module (training_prompt / prompt_for).

OFFICIAL_INSTRUCTION: exact strings of the official docs page task-prompts (fetched 2026-10-15T03:27Z, local copy
official_docs_20261015/text/task-prompts.md), one per task family; Task4/5 are kept for later use.
OFFICIAL_VARIANTS: the ten full variant ids. Confirmed by official material: task2-3_cross_tower_transfer_3,
task4-2_full_tower_pushdown_2, task5-3_tower_insertion_3 (verbatim in the official docs) and task3-2_vertical_stacking_2
(variants[].id of the official Task3-2 track manifest, closed_loop_20261012/task3-2_track_10hz.json, whose instruction
equals OFFICIAL_INSTRUCTION['task3']). ASSUMED, not yet confirmed: task1-2/1-3/2-2/3-3 = the dataset folder names, and
task4-3_full_tower_pushdown_3 / task5-2_tower_insertion_2 from the documented pattern and simulation_asset_metadata
(task4-3 -> full_tower_pushdown_3, task5-2 -> tower_insertion_2). Before the serving adapter is written, check this
table against variants[].id and variants[].instruction of the official Task1-3 track manifest (a mismatch makes
prompt_for raise ValueError on every request of that variant).
Validation is strict: exact, case-sensitive ids of type str, no whitespace trimming, no aliases.
Standard library only (no numpy/openpi), so the serving adapter can import it as is.
"""
import re

OFFICIAL_INSTRUCTION = {
    'task1': 'Use both arms cooperatively to transfer the Jenga tower to the designated target position.',
    'task2': 'Use both arms cooperatively to transfer the cross-shaped Jenga tower to the designated target position.',
    'task3': 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.',
    'task4': 'Push the designated block from the full-layer Jenga tower while preserving the required tower structure.',
    'task5': 'Use both arms to insert a block into the designated empty slot of the two-block Jenga tower.',
}
OFFICIAL_VARIANTS = (
    'task1-2_tower_transfer_2', 'task1-3_tower_transfer_3',
    'task2-2_cross_tower_transfer_2', 'task2-3_cross_tower_transfer_3',
    'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3',
    'task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3',
    'task5-2_tower_insertion_2', 'task5-3_tower_insertion_3',
)
LAYER_SUFFIX = {'2': ' (two-layer variant)', '3': ' (three-layer variant)'}
RULE = ('prompt = instruction + layer suffix chosen by task_variant (" (two-layer variant)" for ids ending in _2, '
        '" (three-layer variant)" for _3); training: instruction = OFFICIAL_INSTRUCTION[family]; serving: '
        'instruction = observation["instruction"] verbatim; dataset HDF5 instruction = record only')
_ID = re.compile(r'(task([1-5])-([23]))_[a-z]+(?:_[a-z]+)*_([23])')


def _parse(task_variant):
    """(family 'taskN', layers '2'|'3') of an official variant id; anything else raises."""
    if not isinstance(task_variant, str):
        raise TypeError(f'task_variant must be str, got {type(task_variant).__name__}')
    if task_variant not in OFFICIAL_VARIANTS:
        raise ValueError(f'unknown task_variant {task_variant!r}; expected one of {OFFICIAL_VARIANTS}')
    m = _ID.fullmatch(task_variant)
    if m is None or m.group(3) != m.group(4):        # the table above is self-consistent (checked at import too)
        raise ValueError(f'malformed official task_variant {task_variant!r}')
    return 'task' + m.group(2), m.group(3)


def family(task_variant):
    """'task1' .. 'task5'."""
    return _parse(task_variant)[0]


def layers(task_variant):
    """'2' or '3'."""
    return _parse(task_variant)[1]


def layer_suffix(task_variant):
    return LAYER_SUFFIX[layers(task_variant)]


def official_instruction(task_variant):
    return OFFICIAL_INSTRUCTION[family(task_variant)]


def prompt_for(task_variant, instruction):
    """The model prompt: `instruction` verbatim (no stripping or rewriting) + the layer suffix of `task_variant`.
    Raises for a variant id outside OFFICIAL_VARIANTS and for an instruction that is not a non-blank str (the
    reference server's own `invalid_instruction` condition)."""
    suffix = layer_suffix(task_variant)
    if not isinstance(instruction, str):
        raise TypeError(f'instruction must be str, got {type(instruction).__name__}')
    if not instruction.strip():
        raise ValueError('invalid_instruction: empty or blank instruction')
    return instruction + suffix


def training_prompt(task_variant):
    """Training prompt: the official instruction of the task family + the layer suffix."""
    return prompt_for(task_variant, official_instruction(task_variant))


def check_instruction(task_variant, instruction):
    """Report whether a served instruction differs from the official text of its family (for the serving adapter's
    log; it never alters the prompt, which is prompt_for(task_variant, instruction) either way).
    Raises exactly like prompt_for for a task_variant outside OFFICIAL_VARIANTS (TypeError for a non-str id, ValueError
    for an unknown str id): call it after prompt_for, or inside the same try. For an official task_variant it never
    raises, whatever `instruction` is (non-str, blank, array-like): it only reports."""
    official = official_instruction(task_variant)
    is_str = isinstance(instruction, str)
    report = {'task_variant': task_variant, 'official': official, 'served': instruction,
              'matches_official': is_str and instruction == official}
    if not report['matches_official']:
        text = instruction if is_str else repr(instruction)
        k = next((i for i, (a, b) in enumerate(zip(text, official)) if a != b), min(len(text), len(official)))
        report.update({
            'first_difference_at': k,
            'served_type': type(instruction).__name__,
            'equal_after_strip': is_str and instruction.strip() == official,
            'equal_ignoring_case_and_whitespace': is_str
            and ' '.join(instruction.split()).casefold() == ' '.join(official.split()).casefold(),
            'official_instruction_of_other_variant': sorted(
                v for v in OFFICIAL_VARIANTS
                if is_str and family(v) != family(task_variant) and instruction == official_instruction(v)),
        })
    return report


def prompt_table():
    """Training prompt of every official variant (for config.json / reports)."""
    return {v: training_prompt(v) for v in OFFICIAL_VARIANTS}


# Import-time self-check of the tables: ten distinct ids, two layer counts per family, ten distinct prompts.
assert len(set(OFFICIAL_VARIANTS)) == 10 and len(OFFICIAL_INSTRUCTION) == 5
assert sorted(map(_parse, OFFICIAL_VARIANTS)) == sorted((f, n) for f in OFFICIAL_INSTRUCTION for n in LAYER_SUFFIX)
assert len(set(prompt_table().values())) == 10
