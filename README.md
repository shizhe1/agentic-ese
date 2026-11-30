# agentic-ese

Companion code for the paper

> Zhe Shi, **Agentic Deep Elastic Strain Engineering of Semiconductor Electronic Properties**,
> arXiv:2611.35316 [cond-mat.mtrl-sci] (2026).
> [arxiv.org/abs/2611.35316](https://arxiv.org/abs/2611.35316)

This work builds on our earlier papers on deep elastic strain engineering:

1. Z. Shi, E. Tsymbalov, M. Dao, S. Suresh, A. Shapeev, J. Li, Deep elastic strain engineering of
   bandgap through machine learning, *Proc. Natl. Acad. Sci. U.S.A.* **116**, 4117–4122 (2019).
   [doi:10.1073/pnas.1818555116](https://doi.org/10.1073/pnas.1818555116)
2. Z. Shi, M. Dao, E. Tsymbalov, A. Shapeev, J. Li, S. Suresh, Metallization of diamond,
   *Proc. Natl. Acad. Sci. U.S.A.* **117**, 24634–24639 (2020).
   [doi:10.1073/pnas.2013565117](https://doi.org/10.1073/pnas.2013565117)
3. E. Tsymbalov, Z. Shi, M. Dao, S. Suresh, J. Li, A. Shapeev, Machine learning for deep elastic
   strain engineering of semiconductor electronic band structure and effective mass,
   *npj Comput. Mater.* **7**, 76 (2021).
   [doi:10.1038/s41524-021-00538-0](https://doi.org/10.1038/s41524-021-00538-0)
4. Z. Shi, E. Tsymbalov, W. Shi, A. Barr, Q. Li, J. Li, et al., Phonon stability boundary and deep
   elastic strain engineering of lattice thermal conductivity, *Proc. Natl. Acad. Sci. U.S.A.*
   **121**, e2313840121 (2024).
   [doi:10.1073/pnas.2313840121](https://doi.org/10.1073/pnas.2313840121)

A language-model "designer" agent turns a one-sentence goal (for example *"make silicon a
direct-gap semiconductor at the lowest elastic strain energy"*) into a constrained inverse problem
and solves it with first-principles active learning on a valley-resolved, symmetry-equivariant
surrogate. An independent "verifier" agent re-checks each candidate with DFT, HSE06 band edges and
elastic stability. This repository holds the toolkit, the tool server the agents call, the agent
harness, a small demo that runs in about a minute without any DFT code, and a point-and-click
[playground](#playground-local-web-app) for trying the surrogate in a browser.

![Designer and verifier agents working through the MCP tool layer](docs/overview.png)

*Workflow overview (Fig. 1 of the paper). The designer agent formalizes the goal and runs the
active-learning campaign. The verifier agent, which did not design the candidate, re-checks it at
full HSE06 and for elastic stability. Both agents act only through the tools of the MCP server in
`eseagent/server.py`.*

It is a lightweight companion, not a full reproduction package: the raw Quantum ESPRESSO outputs
and the DFT cache (about 31 GB) are not included.

## Contents

| Path | What it is |
| --- | --- |
| `eseagent/` | The toolkit: strain conventions, Quantum ESPRESSO driver, per-strain DFT evaluation with valley-resolved band edges, HSE06 correction, phonon and Born stability checks, the surrogate, the constrained optimizer, the Bayesian-optimization baseline, and the MCP tool server (`server.py`). |
| `scripts/run_agent.py` | Harness that launches one isolated designer → verifier agent campaign. |
| `scripts/scripted_arm.py` | The scripted, LLM-free arm: the same tools, budget and verification on a fixed schedule. |
| `scripts/figures/` | Scripts that redraw Figs. 1–6 of the paper from the data in this repository (see its README). |
| `demo/` | `run_demo.py` and an example of its output. |
| `playground/` | A local web app for trying the surrogate (see "Playground" below), with its pre-trained models and training data. |
| `docs/` | The workflow overview (Fig. 1 of the paper) and a screenshot of the playground, both shown in this README. |
| `data/refsets/` | PBE reference sets: Si (319 points), Si small-strain (307) and diamond (316), with valley-resolved band edges and `h`. |
| `data/agent_runs/`, `data/scripted/` | Final answers of the 15 agent runs and 12 scripted runs, plus the full transcripts of the run shown in Fig. 3 (`H2_s3`). |
| `data/learning_curves/`, `data/uniaxial_C.json`, `data/fig5_reference_states.json` | Remaining source data for the figures. |
| `results/results.json` | Summary numbers behind the paper's tables and figures. |
| `preregistration.md` | The pre-registered tasks, pass rules and amendments. |
| `pseudo/` | Norm-conserving ONCVPSP pseudopotentials for Si and C (PseudoDojo). |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The demo needs only `numpy`, `scipy` and `torch`; the figure scripts also need `matplotlib`. Tested with Python 3.12.

## Demo (no DFT code needed)

```bash
python demo/run_demo.py
```

This fits the surrogate on 255 stored PBE points for strained Si, tests it on 64 held-out points,
and then finds the lowest-elastic-energy strain that makes Si direct-gap. It takes about one minute
on a laptop (`--quick` is faster). Example output (also in `demo/expected_output.json`):

```
held-out test: {"n_train": 255, "n_test": 64, "gap_mae_mev": 41.8, "h_mae_mev_a3": 0.064, "cbm_valley_accuracy": 0.984}
lowest-h direct-gap Si (surrogate, not DFT-verified): {"strain_gl": [0.0352, 0.0532, 0.0548, 0.042, -0.0509, -0.0551], "h_pred": 9.21, ...}
```

The ensemble members are trained in parallel threads, so numbers change a little from run to run:
expect a gap error of 41–43 meV and a predicted optimum `h` of roughly 8.7–9.4 meV/Å³ (the
DFT-verified agent states in the paper are at 9.5). The optimum is a surrogate prediction only. In
the paper each candidate is recomputed with DFT and checked by the verifier before it is reported.

## Playground (local web app)

```bash
pip install -r playground/requirements.txt
python playground/app.py        # then open http://127.0.0.1:7860
```

![The playground: strain tensor controls, predicted gap, character and h, a band-edge level diagram of the eight conduction valleys, and the strain tensor map](docs/playground.png)

A small point-and-click interface on top of the pre-trained surrogate. **Forward model:** set the six
strain components with sliders and see the predicted valley energies, band gap and `h` for Si or
diamond. **Inverse design:** choose a target (close the gap, a gap value, a direct gap) and a strain
subspace, and get the lowest-energy strains. It starts in a few seconds and runs no DFT and no
language model. Its results are surrogate predictions, so check them with DFT before relying on them.

Conventions used everywhere: Green-Lagrange strain in Voigt order (e11, e22, e33, e23, e13, e12),
tensor shear, as fractions (0.01 = 1%); `h` is the elastic strain energy density in meV/Å³.

## Running new DFT points and the agents (optional)

- **DFT.** Install Quantum ESPRESSO 7.x (for example `conda install -c conda-forge qe`) so that
  `pw.x` and `ph.x` are on your `PATH`, or set `ESE_QE_BIN` to their folder. Then
  `python -c "from eseagent.dft import compute_point; print(compute_point('Si', [0.01,0,0,0,0,0])['eg_ev'])"`
  computes one point. Results are cached under `runs/cache/`.
- **Scripted arm (no LLM).** `python scripts/scripted_arm.py H2 0` runs one full campaign
  (task `H1`, `H2` or `H3`; then a seed): sampling, DFT, surrogate fitting, optimization, HSE06
  verification and the elastic-stability check. It takes roughly an hour on a laptop and writes
  `runs/scripted/H2_s0/final.json`.
- **Agents.** `scripts/run_agent.py` uses the [Claude Code](https://claude.com/claude-code) CLI
  (`claude` on your `PATH`, or set `CLAUDE_BIN`) and the `mcp` Python package:
  `python scripts/run_agent.py T2 demo1 --model sonnet --budget 150`.
  Each run writes its transcripts and final answer to `runs/agent/<task>_<run>/`.
  A campaign runs many DFT calculations and can take from 20 minutes to a few hours.

Everything computed is written under `runs/` (set `ESE_RUNS_DIR` to put it elsewhere).
`ESE_WORKERS` sets how many DFT calculations run in parallel.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{shi2026agentic,
  title         = {Agentic Deep Elastic Strain Engineering of Semiconductor Electronic Properties},
  author        = {Shi, Zhe},
  journal       = {arXiv preprint arXiv:2611.35316},
  year          = {2026},
  eprint        = {2611.35316},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2611.35316},
  url           = {https://arxiv.org/abs/2611.35316}
}
```

GitHub's "Cite this repository" button reads the same reference from `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The pseudopotentials in `pseudo/` come from
[PseudoDojo](http://www.pseudo-dojo.org) and keep their original license.
