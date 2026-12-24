# CER paper (MONET): Long (lead) and Huy

**Full draft to our supervisor: Thursday 7 January 2027.** Journal deadline: 31 March 2027.

- [Work plan](../plan/CER-work-plan.pdf): details for every task below
- [Test design](../plan/CER-test-design.pdf): draft, waiting for Huy's comments, then the supervisor's OK
- [Supervisor's readme](../readme.md) and [review](../review.md)
- [Figure rules](../figure-kit/README.md)

## Set up on your computer

This repository holds the paper, code and plans. Data, saved models and results (about 3.4 GB) are only in the package zip.

```sh
git clone https://github.com/minhlong-2701/CER-MONET_2027--v1.git
cd CER-MONET_2027--v1
unzip -n /path/to/CER-student-project-2026-12-12-001.zip   # -n never overwrites our files
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python handoff.py statistics
```

`handoff.py verify` checks the original files, so run it on a separate clean unzip. It fails here once we edit the paper.

## Progress

Tick a box when the task is done: change `[ ]` to `[x]` in this file.

### Long
- [x] 25 Dec: tell the supervisor about the swap and the dates
- [ ] 25 Dec: test design to Huy (items 1, 2)
- [ ] 26 Dec: fix the design and send it to the supervisor
- [ ] 26 Dec: reproduce the paper's saved numbers
- [ ] 28 Dec: re-test code ready, one small case timed on old data
- [ ] 28 Dec: supervisor's OK received
- [ ] 30 Dec: re-test finished
- [ ] 31 Dec: result tables
- [ ] 4 Jan: main paper rewritten, with Huy's parts (item 10)
- [ ] 6 Jan: fixes done, list for the supervisor ready (item 11)
- [ ] 7 Jan: draft sent to the supervisor

### Huy
- [ ] 26 Dec, noon: comments on the test design
- [ ] 26 Dec: package set up, saved numbers reproduced
- [ ] 27 Dec: one-page note on complete CER and mixture-only
- [ ] 28 Dec: how often each event happens (item 4)
- [ ] 29 Dec: fixed and refitted maps (item 3)
- [ ] 30 Dec: block lengths and new random samples (item 5)
- [ ] 31 Dec: baseline fairness (item 6)
- [ ] 2 Jan: memory and search cost (items 7, 8)
- [ ] 3 Jan: small runnable example (item 9)
- [ ] 4 Jan: supplement and figures
- [ ] 5 Jan: every number checked, list sent to Long
- [ ] 6 Jan: Long's fixes checked, reply table filled
