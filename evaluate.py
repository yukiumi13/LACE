import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import json
from tqdm import tqdm
import os
from accelerate import Accelerator, InitProcessGroupKwargs
from datetime import timedelta
from torch.utils.data import DataLoader
import html

from lace.model import *

from lace.utils.configs.loader import register_omegaconf_resolvers
register_omegaconf_resolvers()

from lace.eval import prepare_eval_pipeline
from lace.data import prepare_dataset
from lace.utils.logger import init_log
from lace.utils.data_collators import nested_conversations_collate_fn

logger = init_log(__name__)

@hydra.main(config_path="configs", config_name="main")
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    output_dir = cfg.env.output_dir
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=3))
    accelerator = Accelerator(kwargs_handlers=[timeout_kwargs])

    if cfg.env.wandb_project and accelerator.is_main_process:
        wandb.init(
            project=cfg.env.wandb_project,
            name=cfg.env.tag,
            config=OmegaConf.to_container(cfg, resolve=True),
            dir=output_dir,
        )
        logger.info(f"WandB initialized. Run ID: {wandb.run.id}")

    logger.info("==================================================")
    logger.info(f"Starting evaluation for pipeline: {cfg.evaluation.pipeline_type}")
    logger.info(f"Model: {cfg.evaluation.config.model_path}")
    logger.info(f"Dataset: {cfg.dataset.dataset_type}, Split: {cfg.dataset.split}")
    logger.info("==================================================")

    pipeline = prepare_eval_pipeline(cfg.evaluation, accelerator)

    dataset_params = cfg.dataset.params if hasattr(cfg.dataset, 'params') else {}
    eval_dataset = prepare_dataset(
        dataset_type=cfg.dataset.dataset_type,
        split=cfg.dataset.split,
        **dataset_params
    )
    logger.info(f"Dataset loaded with {len(eval_dataset)} samples.")

    logger.info("Standardizing column names if specified in config...")
    for config_key, standard_col in zip(("question_column", "answer_column"), ("question", "ground_truth")):
        original_col = cfg.dataset.get(config_key)
        if original_col and original_col != standard_col:
            if original_col not in eval_dataset.column_names:
                raise ValueError(f"Column '{original_col}' from config key '{config_key}' not found.")
            logger.info(f"Mapping '{original_col}' to '{standard_col}'")
            eval_dataset = eval_dataset.remove_columns(
                [standard_col] if standard_col in eval_dataset.column_names else []
            ).rename_column(original_col, standard_col)
    logger.info("Column standardization complete.")

    data_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=False,
        collate_fn=nested_conversations_collate_fn
    )

    data_loader = accelerator.prepare(data_loader)


    all_gathered_results = []

    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(data_loader, desc="Evaluating Batches", disable=not accelerator.is_main_process)

    for step, batch in enumerate(progress_bar):
        local_batch_results = pipeline.evaluate_batch(batch)

        gathered_batch_results = accelerator.gather_for_metrics(local_batch_results)


        if accelerator.is_main_process:
            all_gathered_results.extend(gathered_batch_results)

            batch_scores = [res.get('score', 0.0) for res in gathered_batch_results]

            current_batch_size = len(batch_scores)
            batch_correct = sum(batch_scores)

            total_correct += batch_correct
            total_samples += current_batch_size

            batch_acc = batch_correct / current_batch_size if current_batch_size > 0 else 0.0
            running_acc = total_correct / total_samples if total_samples > 0 else 0.0

            progress_bar.set_postfix({
                "Batch Acc": f"{batch_acc:.2%}",
                "Run Acc": f"{running_acc:.2%}"
            })

            if cfg.env.wandb_project:
                wandb.log({
                    "batch_accuracy": batch_acc,
                    "running_accuracy": running_acc,
                    "processed_samples": total_samples,
                })
                wandb.log({"sample_generation": wandb.Html("<br/><hr/><br/>".join([html.escape(c) for c in gathered_batch_results[0]["completions"]]))})


    if accelerator.is_main_process:
        if len(all_gathered_results) > len(eval_dataset):
            logger.info(f"Truncating results from {len(all_gathered_results)} to {len(eval_dataset)} samples.")
            final_results = all_gathered_results[:len(eval_dataset)]
        else:
            final_results = all_gathered_results

        if cfg.env.get("output_dir"):
            output_file = os.path.join(output_dir, "results.json")
            os.makedirs(output_dir, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(final_results, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved {len(final_results)} results to {output_file}")

        all_scores = [res.get('score', 0.0) for res in final_results]
        final_accuracy = sum(all_scores) / len(all_scores) if all_scores else 0
        logger.info(f"🎉 Final Accuracy over {len(final_results)} samples: {final_accuracy:.2%}")

        if cfg.env.wandb_project:
            logger.info("Generating WandB Table...")
            results_table = None
            if final_results:
                base_columns = ["question", "ground_truth"]
                dynamic_columns = list(final_results[0].keys())
                final_columns = base_columns + [col for col in dynamic_columns if col not in base_columns]

                results_table = wandb.Table(columns=final_columns)

                for res_dict in final_results:
                    row_data = []
                    for col in final_columns:
                        val = res_dict.get(col, "N/A")

                        if isinstance(val, list):
                            val = "\n---\n".join([str(v) for v in val])

                        row_data.append(val)

                    results_table.add_data(*row_data)

                wandb.log({"final_results": results_table})

            wandb.summary["final_accuracy"] = final_accuracy
            wandb.finish()
            logger.info("WandB run finished.")

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
