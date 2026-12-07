from collections.abc import Sized

import torch
from torch.utils.data import Sampler


class ChunkedParallelRepeatSampler(Sampler):
    def __init__(
        self,
        data_source: Sized,
        num_generations_per_group: int,
        num_threads_per_group: int,
        num_groups_per_batch: int = 1,
        replica_pad_count: int = 1,
        shuffle: bool = False,
        seed: int | None = None,
    ):
        self.data_source = data_source
        self.num_generations_per_group = num_generations_per_group
        self.num_threads_per_group = num_threads_per_group
        self.num_groups_per_batch = num_groups_per_batch
        self.num_prompts_to_fetch = num_groups_per_batch * num_threads_per_group
        self.replica_pad_count = replica_pad_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed
        if shuffle:
            self.generator = torch.Generator()
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            T = self.num_threads_per_group
            num_groups_total = self.num_samples // T
            group_order = torch.randperm(num_groups_total, generator=self.generator).tolist()
            indexes = [g * T + t for g in group_order for t in range(T)]
        else:
            indexes = list(range(self.num_samples))
        prompt_indices_chunks = [indexes[i : i + self.num_prompts_to_fetch] for i in range(0, len(indexes), self.num_prompts_to_fetch)]

        prompt_indices_chunks = [chunk for chunk in prompt_indices_chunks if len(chunk) == self.num_prompts_to_fetch]

        for prompt_indices_chunk in prompt_indices_chunks:
            parallel_group_indices = [prompt_indices_chunk[i : i + self.num_threads_per_group] for i in range(0, len(prompt_indices_chunk), self.num_threads_per_group)]

            for _ in range(self.replica_pad_count):
                for parallel_group in parallel_group_indices:
                    for _ in range(self.num_generations_per_group):
                        for index in parallel_group:
                            yield index

    def __len__(self) -> int:
        num_full_chunks = self.num_samples // self.num_prompts_to_fetch
        return num_full_chunks * self.replica_pad_count * self.num_prompts_to_fetch * self.num_generations_per_group
