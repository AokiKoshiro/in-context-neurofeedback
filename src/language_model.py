import re
from os import environ
from subprocess import check_output

import torch
from transformers import AutoConfig


def normalize_cuda_visible_devices():
    if "CUDA_VISIBLE_DEVICES" in environ and environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"):
        rows = (
            check_output(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                text=True,
            )
            .strip()
            .splitlines()
        )
        uuid_to_index = {}
        for row in rows:
            index, uuid = [part.strip() for part in row.split(",", 1)]
            uuid_to_index[uuid] = index
        environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            uuid_to_index[device] for device in environ["CUDA_VISIBLE_DEVICES"].split(",")
        )


class LanguageModel:
    def __init__(self, config: dict):
        normalize_cuda_visible_devices()

        from vllm import LLM, SamplingParams

        self.model_name = config["name"]
        self.config = AutoConfig.from_pretrained(self.model_name)
        layers = config["layers"] if "layers" in config else [config["layer"]]
        if layers == "all":
            layers = list(range(self.config.num_hidden_layers))
        self.layers = sorted(layers)
        self.SamplingParams = SamplingParams

        print(f"Loading model: {self.model_name}")
        self.llm = LLM(
            model=self.model_name,
            tensor_parallel_size=config["tensor_parallel_size"],
            gpu_memory_utilization=config["gpu_memory_utilization"],
            max_model_len=config["max_model_len"],
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.tokenizer.use_default_system_prompt = False
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def out_to_act(self, output) -> dict[int, torch.Tensor]:
        residual_stream = output.activations["residual_stream"]
        prompt_len = len(output.prompt_token_ids)
        generated = residual_stream[:, prompt_len:, :]
        assert generated.shape[1] > 0
        activation = generated.mean(dim=1).detach().cpu()
        return {layer: activation[i] for i, layer in enumerate(self.layers)}

    def generate(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int,
        with_activations: bool = False,
        use_tqdm: bool = True,
    ) -> tuple[list[str], list[dict[int, torch.Tensor]]] | list[str]:
        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            for messages in messages_list
        ]
        sampling_args = {"temperature": 0.0, "max_tokens": max_new_tokens}
        if with_activations:
            sampling_args["extra_args"] = {"output_residual_stream": self.layers}
        sampling = self.SamplingParams(**sampling_args)
        outputs = self.llm.generate(prompts, sampling, use_tqdm=use_tqdm)
        texts = [output.outputs[0].text.strip() for output in outputs]
        if with_activations:
            return texts, [self.out_to_act(output) for output in outputs]
        return texts

    def labels(
        self,
        messages_list: list[list[dict[str, str]]],
        label_prompt_template: str,
        label_names: dict[str, str],
        max_new_tokens: int = 30,
        use_tqdm: bool = True,
    ) -> list[tuple[int, str]]:
        label_messages = [messages + [{"role": "user", "content": label_prompt_template}] for messages in messages_list]
        raw_label_texts = [text.lower() for text in self.generate(label_messages, max_new_tokens, use_tqdm=use_tqdm)]
        results = []

        for raw_label_text in raw_label_texts:
            label_0 = re.search(rf"\b{re.escape(label_names['label_0'].lower())}\b", raw_label_text)
            label_1 = re.search(rf"\b{re.escape(label_names['label_1'].lower())}\b", raw_label_text)

            label = -1
            if label_0 and not label_1:
                label = 0
            if label_1 and not label_0:
                label = 1
            results.append((label, raw_label_text))

        return results
