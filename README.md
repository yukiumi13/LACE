# LACE: Lattice Attention for Cross-thread Exploration

[Paper (OpenReview)](https://openreview.net/pdf?id=yffPM7CCRK)

LACE runs several reasoning threads on the same problem in parallel and lets each thread
attend to the others at every token position through a lightweight *lattice* attention layer.

| | |
|---|---|
| `lace/model/` | lattice attention for Qwen3 and Llama |
| `lace/train/` | lattice midtraining, SFT, Lattice GRPO, agent environments |
| `lace/eval/` | math and agent evaluation |
| `configs/experiment/` | example configs ([Hydra](https://hydra.cc)) |

## Install

```bash
pip install -e ".[agent,judge]" deepspeed==0.19.2
scripts/setup_dartmath_venv.sh   # DART-Math grader
# sglang backend (math GRPO rollouts and math eval); sglang 0.5.9 pins transformers 4.x, keep 5.3.0
uv pip install sglang==0.5.9 sgl-kernel==0.3.21 flashinfer-python==0.6.3 flashinfer-cubin==0.6.3 --override <(echo transformers==5.3.0)
```

Tested with Python 3.12, CUDA 12.8, torch 2.9, transformers 5.3.0, trl 1.9.0. The agent tasks also need a
Java runtime and `export PYTHONPATH=$PWD/third_party/tale_suite:$PYTHONPATH`.

## Train

Math, from Llama-3.1-8B-Instruct: lattice midtraining, SFT, then Lattice GRPO.

```bash
accelerate launch --num_processes 8 train_sft.py  +experiment=train/math/lace_llama8b_cpt
accelerate launch --num_processes 8 train_sft.py  +experiment=train/math/lace_llama8b_sft  ++model.model_path=<cpt checkpoint>
accelerate launch --num_processes 8 train_grpo.py +experiment=train/math/lace_llama8b_grpo ++model.model_path=<sft checkpoint>
```

`--num_processes` is the number of GPUs. On a single GPU use `torchrun --nproc_per_node 1` in place of
`accelerate launch`, because DeepSpeed needs the distributed environment that torchrun sets.

Agents, from Qwen3-1.7B (`textworld_lace`, `webshop_lace`, `hotpotqa_lace`):

```bash
accelerate launch --num_processes 8 train_grpo.py +experiment=train/agent/webshop_lace
```

WebShop and HotPotQA data are built locally, see [`dataset_scripts/README.md`](dataset_scripts/README.md).
The other datasets load from the Hub: [`LACE2/LACE-Llama-3.1-8B-Math`](https://huggingface.co/datasets/LACE2/LACE-Llama-3.1-8B-Math),
[`LACE2/LACE-TextWorldCook`](https://huggingface.co/datasets/LACE2/LACE-TextWorldCook),
[`LACE2/LACE-Math-Eval`](https://huggingface.co/datasets/LACE2/LACE-Math-Eval).
[`LACE2/LACE-Qwen3-Math`](https://huggingface.co/datasets/LACE2/LACE-Qwen3-Math) has the SFT and RL data of the
Qwen3-1.7B and Qwen3-4B-Instruct-2507 math runs.

## Evaluate

```bash
python evaluate.py +experiment=eval/math/lace_llama8b ++evaluation.config.model_path=<checkpoint>
python evaluate.py +experiment=eval/math/lace_llama8b dataset/math_eval@dataset=minerva ++evaluation.config.model_path=<checkpoint>
python evaluate.py +experiment=eval/agent/webshop ++evaluation.config.model_path=<checkpoint>
python eval_agent.py +experiment=eval/agent/textworld ++evaluation.config.model_path=<checkpoint>
```

Math benchmarks: `math_level5` (MATH-Hard, default), `olympiadbench`, `minerva`, `aime24`, `aime25`.
LiveBench adds `eval=livebench dataset/math_eval@dataset=livebench`, and its answers are graded by
an LLM judge: `python -m lace.eval.judge <run_dir>`. Each run writes `results.json` with best@k
(the answer of the thread that claims `[[best]]` first), mean@k, pass@k and vote@k.

## Citation

```bibtex
@article{li2026lace,
  title   = {LACE: Lattice Attention for Cross-thread Exploration},
  author  = {Li, Yang and Zhang, Zirui and Liu, Yang and Mao, Chengzhi},
  journal = {arXiv preprint arXiv:2604.15529},
  year    = {2026}
}
```

## License

Code: Apache-2.0 (see `LICENSE` and `NOTICE`). Datasets: CC-BY-NC-SA 4.0; the underlying
problems keep their original licenses.
