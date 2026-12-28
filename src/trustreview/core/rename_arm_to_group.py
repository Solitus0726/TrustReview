# Replace "arm" with "group" throughout the document (user request 2026-09-24: arm is jargon and the project team may not understand it).
# Modify only prose documents; experiment logs (append-only), frozen directories, historical stage reports, and JSON/TSV key names must not be touched.
# Usage: D:\Python\python.exe "Full Experiments/code/rename_arm_to_group.py" [--apply]

import io
import os
import re
import sys

FILES = [
    'experiment_plan.md',
    'experiment_plan.md',
    'Full Experiments/results/T7.1-Statistics Summary Table.md',
    'Full Experiments/results/T7.2-Table/Figure Finalization and Metric Definition Review.md',
    'Full Experiments/results/T7.3-Assertion Check and Symbol Revision List.md',
    'Full Experiments/results/T7.4-Archiving and run Summary Table.md',
    'Full Experiments/results/Reproduction Checklist.md',
    'Full Experiments/results/Reviewer Comment Response Coverage Inventory.md',
]

# The generator scripts must be changed too, otherwise regenerating will revert the wording (these three are pure local generators)
GEN_SCRIPTS = [
    "Full Experiments/code/make_t71.py",
    "Full Experiments/code/make_t72.py",
    "Full Experiments/code/make_t74.py",
]

# Longest words first; the few places marked "variant" are because replacing directly with "group" would read as "group's no-image group"
SUBS = [
    ('Edge weight ablation arm', 'Edge weight ablation group'),
    ('structural control arm', 'structural control group'),
    ('Semantic-version arm', 'Semantic-version group'),
    ('Factorized arm shares code', 'Factorized variants share code'),
    ('No graph arm specification', 'No graph variant specification'),
    ('No graph: the three arms share the same', 'No graph: the three groups share the same'),
    ('Group C 9 arms', 'Group C 9 configurations'),          # Nested groups are hard to read, so use "configuration" here
    ('Group D 3 items', 'Group D 3 items'),
    ('| Arm |', '| Group |'),
    ('Arm/column', 'group/column'),
    ('Main case arm', 'Main case group'),
    ('Baseline arm', 'Baseline group'),
    ('Isomorphic arm', 'Isomorphic group'),
    ('NLI arm', 'NLI group'),
    ('F arm', 'Group F'),
    ('arms', 'groups'),
    ('2 arms', '2 groups'),
    ('3 arms', '3 groups'),
    ('8 arms', '8 groups'),
    ('Arm, seed', 'group, seed'),
    ('Main table eight arms', 'Main table eight groups'),
    ('Main table eight arms', 'Main table eight groups'),
    ('Main table arm', 'Main table group'),
    ('control arm', 'control group'),
    ('ablation arm', 'ablation group'),
    ('Edge weight arm', 'Edge weight group'),
    ('No graph arm', 'No graph variant'),
    ('Graph arm', 'With-graph group'),
    ('Main arm', 'Main experimental group'),
    ('Two arms', 'Two groups'),
    ('Each arm', 'Each group'),
    ('Same arm', 'Same group'),
    ('This arm', 'This group'),
    ('Each arm', 'Each group'),
    ('All arms', 'All groups'),
    ('between arms', 'between groups'),
    ('Number of arms', 'number of groups'),
    ('Arm name', 'group name'),
    ('Arm label', 'group label'),
    ('Arm and column', 'group and column'),
    ('filter arm', 'filter group'),
    ('Eight arms', 'Eight groups'),
    ('A1–A7 arms are two sets', 'The A1–A7 numbering is another set'),
    ('rows are arms', 'rows are groups'),
    ('arm of', 'group of'),
    ("Arm's", "group's"),
    ('Arm in', 'group in'),
    ('Arm reports', 'group report'),
    ('Arm comparison', 'group comparison'),
    ('In arm', 'in group'),
]

SUSPECT = re.compile('group group|of[^, .;\\n]{0,4}group|group arm|arm group')


def main():
    apply = "--apply" in sys.argv
    for f in GEN_SCRIPTS + FILES:
        if not os.path.exists(f):
            print('Missing file:', f)
            continue
        t0 = io.open(f, encoding="utf-8").read()
        n_before = t0.count('Arm')
        t = t0
        for a, b in SUBS:
            t = t.replace(a, b)
        left = [m.group() for m in re.finditer('.{0,8}arm.{0,8}', t)]
        sus = [m.group() for m in SUSPECT.finditer(t)]
        print('== %s: original %d occurrences → %d remaining after replacement' % (f, n_before, t.count('Arm')))
        if left:
            print('   residual context:', left[:12])
        if sus:
            print('   !! suspicious repeated characters:', sus[:12])
        if apply and t != t0:
            io.open(f, "w", encoding="utf-8", newline="\n").write(t)
    print("\n%s" % ('Written.' if apply else '(dry-run mode, no file written; only written with --apply)'))


if __name__ == "__main__":
    main()
