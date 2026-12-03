# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace

import numpy as np
import torch
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.config.model import ModelConfig
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState


class _EmbeddingModel(torch.nn.Module):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.bfloat16)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * 2


class _RecordingEmbeddingModel(_EmbeddingModel):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.embedded_input_ids = input_ids
        return input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 2)


@dataclass
class _StageRequest:
    host: torch.Tensor


class _PromptStage:
    def __init__(self, host: torch.Tensor) -> None:
        self.request = _StageRequest(host)
        self.consumed = 0

    def take_req(self, req_id: str) -> _StageRequest:
        return self.request

    def recv_rows(self, req_id: str) -> int:
        return 1

    def consumed_rows(self, req_id: str) -> int:
        return self.consumed

    def segment_for(self, req_id: str, n_rows: int) -> tuple[int, int, int]:
        return 0, n_rows * 2, 0

    def consume(self, req_id: str, n_rows: int) -> None:
        self.consumed += n_rows

    def rewind_consumed(self, req_id: str, to_rows: int) -> bool:
        self.consumed = to_rows
        return True

    def skip_consumed(self, req_id: str, to_rows: int) -> bool:
        self.consumed = to_rows
        return True


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


def _model_config(tmp_path) -> ModelConfig:
    hf_config = _Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.model_type = "qwen3"
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16)


def test_lwd_state_owns_fixed_buffers_and_captures_logits(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    assert state.prompt_embeds_state is None
    dummy_ptr = state.dummy_inputs_embeds(1).data_ptr()
    assert dummy_ptr == state.remote_inputs_embeds.data_ptr()

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))
    assert logits.tolist() == [2.0, 4.0]
    assert state.take_lwd_sample_logits() is logits

    state.clear_lwd_sample_logits()
    assert state.take_lwd_sample_logits() is None


def test_lwd_state_prepares_dummy_embeds_without_local_mm_inputs(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))
    assert not state.supports_mm_inputs
    assert state.prompt_embeds_state is None

    model_inputs = state.prepare_dummy_inputs(num_reqs=1, num_tokens=3)

    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds.shape == (3, 2)
    assert inputs_embeds.data_ptr() == state.remote_inputs_embeds.data_ptr()


def _input_batch(
    input_ids: list[int], computed: int, prefill_len: int, has_prefill: bool
) -> InputBatch:
    num_tokens = len(input_ids)
    buffers = InputBuffers(1, num_tokens, torch.device("cpu"))
    batch = InputBatch.make_dummy(1, num_tokens, buffers)
    batch.input_ids.copy_(torch.tensor(input_ids, dtype=torch.int32))
    return replace(
        batch,
        req_ids=["r"],
        num_computed_tokens_np=np.array([computed], dtype=np.int32),
        prefill_len_np=np.array([prefill_len], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array(
            [min(computed, prefill_len)], dtype=np.int32
        ),
        is_prefilling_np=np.array([has_prefill]),
        has_prefill=has_prefill,
        decode_graph_eligible=not has_prefill,
    )


def _request_state() -> RequestState:
    return RequestState(
        max_num_reqs=1,
        max_model_len=16,
        max_num_batched_tokens=16,
        num_speculative_steps=0,
        vocab_size=8,
        device=torch.device("cpu"),
    )


def test_pure_decode_reuses_token_ids_and_fixed_embed_buffer(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    model = _RecordingEmbeddingModel()
    state = LwdCloudModelState(config, model, None, torch.device("cpu"))
    batch = _input_batch([3, 4], computed=4, prefill_len=4, has_prefill=False)
    state.next_prompt_embeds[0].fill_(1)
    remote_ptr = state.remote_inputs_embeds.data_ptr()

    output = state.prepare_inputs_embeds({}, batch, _request_state())

    assert model.embedded_input_ids.data_ptr() == batch.input_ids.data_ptr()
    assert output.data_ptr() == remote_ptr
    assert output.tolist() == [[3.0, 3.0], [4.0, 4.0]]
    assert state.next_prompt_embeds[0].tolist() == [0.0, 0.0]


def test_prefill_still_masks_ids_and_injects_remote_embeds(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    model = _RecordingEmbeddingModel()
    state = LwdCloudModelState(config, model, None, torch.device("cpu"))
    stage = _PromptStage(torch.tensor([9, 10], dtype=torch.bfloat16))
    state.bind_lwd_prompt_stage(stage)
    batch = _input_batch([5], computed=0, prefill_len=1, has_prefill=True)
    remote_ptr = state.remote_inputs_embeds.data_ptr()

    output = state.prepare_inputs_embeds({}, batch, _request_state())

    assert model.embedded_input_ids.tolist() == [0]
    assert model.embedded_input_ids.data_ptr() != batch.input_ids.data_ptr()
    assert output.data_ptr() == remote_ptr
    assert output.tolist() == [[9.0, 10.0]]
    assert stage.consumed == 1


def test_default_state_delegates_sample_logits_to_model(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = DefaultModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))

    assert logits.tolist() == [2.0, 4.0]
