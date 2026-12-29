# noesis

A toy that writes small programs, gives names to the useful pieces, and sets its own homework.

The name is Greek for understanding, which is a big word for what happens here. Please read this
repository as fun fiction with working code. I wanted to see how far a few old ideas get on a laptop,
without any language model: search for a program, name the part you keep reusing, and use the name in the
next search. The runs are small, nothing here is a benchmark, and none of it should be read as a result
about intelligence.

## The long run

In the main experiment the program is left alone for 100 rounds, called ticks in the code. In each one it
makes up a few loops over lists of numbers, picks from those it cannot solve cheaply, works on them, and
keeps the pieces it found useful. Now and then it takes an exam of 24 tasks that it never sees while
choosing its homework.

![Exam score over 100 rounds](figures/exam.png)

<!-- begin:exam -->
| version | tick 0 | tick 10 | tick 100 | lowest and highest run at tick 100 |
|---|---|---|---|---|
| the basic loop | 6.0 | 10.8 | 10.8 | 7 and 18 |
| never drops a piece | 6.0 | 10.7 | 10.7 | 7 and 17 |
| wider range of goal sizes, picked evenly | 6.0 | 10.1 | 10.2 | 7 and 15 |
| wider range, leaning to solvable sizes | 6.0 | 11.9 | 12.0 | 6 and 22 |
| wider range, leaning to sizes that gave new pieces | 6.0 | 11.4 | 11.6 | 8 and 18 |
| forgets all but its library every 10 ticks | 6.0 | 10.8 | 10.8 | 7 and 18 |
| forgets everything every 10 ticks | 6.0 | 10.8 | 10.7 | 7 and 18 |
<!-- end:exam -->

Mean exam score out of 24, over 12 runs per version. The last column gives the lowest and the highest run.

It learns something in the first ten rounds and then mostly stops. The versions look alike, and
single runs differ by more than the versions do. Forgetting everything except the library made no visible
difference, and neither did forgetting the library too. I have not worked out why it stops.

## Side trips

Each file is a small experiment that runs on its own. The printed output of one run of each is saved in
[`outputs/`](outputs). This is what I saw there, with the usual warning about small runs.

| file | the question | what happened |
|---|---|---|
| `kernel.py` | can it prove p → p from two axioms? | yes, in five lines |
| `phase1.py` | does naming pieces help the search? | it solved all 12 formulas with names and 7 without |
| `folds.py`, `folds2.py` | can it find loops? | yes, small ones, and some need a second variable |
| `task_fold.py`, `task_agent.py` | can it split a task that is too big? | yes, on the tasks I gave it |
| `task_brain.py` | does remembering help? | fewer tasks had to be split |
| `task_tenure.py` | does forgetting help? | same tasks solved with less searching |
| `phase1b.py` | can it pick its own practice? | a little better than random, very noisy |
| `blackboard.py`, `lists.py` | who should act next, by bidding? | no clear gain over taking turns on formulas, a small one on lists |
| `task_agora.py` | the same question on loops | a simple "cheap attempts first" rule did as well as bidding |
| `guided.py` | can earlier solutions guide the search? | better than no guidance, worse than trying short programs first |
| `c2_gnn.py` | can a small neural network pick the pieces? | no better than a random pick |
| `c3_selfmod.py` | can it tune its own goal picking? | no, tuning made it worse, and careful tuning made it less bad |
| `self_tuning_brain.py` | the same for bidding | from a bad start it got back to the level of my hand-set values, in three runs |
| `c5_population.py`, `c5_scaled.py` | do several learners help each other? | sharing beat not sharing, but one learner with the same total effort did slightly better |

The numbers in `kernel.py` change a little from run to run, because Python orders sets differently each time.
The other files print the same numbers every time, apart from timings.

`inc_engine.py` holds the search engine used by the later files, `autonomy.py` is the first short version
of the long run, and `autonomy_long.py` is the long one.

## Running it

Everything except two files needs only Python 3.12:

```bash
python kernel.py
python task_agent.py
python autonomy_long.py analyze   # summary of the saved long run
```

`c2_gnn.py` needs `torch`, and `make_figure.py` needs `pandas` and `matplotlib`. Most files finish within
a minute. `c2_gnn.py`, `task_agora.py`, `c3_selfmod.py`, `autonomy.py`, `self_tuning_brain.py` and
`guided.py` take a few minutes each. The long run is saved in `runs/long100.jsonl`, and
`python make_figure.py` rebuilds the figure and the table from it.

I built this together with an AI assistant (Claude), which wrote much of the code.

Michal Bělohlávek, 2026. MIT licence.
