# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.distributed.parallel_state import get_tp_group
from vllm.lwd_logger import lwd_logger
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import parse_edge_id
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lwd.cloud_input import LwdCloudBatchView
from vllm.v1.worker.gpu.lwd.down_payload import (
    LwdDownBatch,
    LwdDownPayload,
    LwdDownPayloadBuilder,
)
from vllm.v1.worker.gpu.lwd.model_state import (
    LwdCloudModelState,
    LwdCloudModelStateMixin,
)
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator
from vllm.v1.worker.gpu.lwd.penalties import LwdCloudPenaltiesState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def _validate_lwd_v2_config(vllm_config: VllmConfig) -> None:
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None:
        if (
            speculative_config.method not in ("mtp", "dspark")
            or speculative_config.use_step3p5_mtp()
            or speculative_config.use_multi_module_mtp()
        ):
            raise ValueError("[LWD] MRV2 currently supports standard MTP and DSpark")
        if (
            speculative_config.use_dspark()
            and speculative_config.enable_adaptive_verification
        ):
            raise ValueError("[LWD] MRV2 DSpark adaptive verification is deferred")
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_batch_sharded_sampling:
        raise ValueError("[LWD] MRV2 does not support batch-sharded sampling")
    if parallel_config.prefill_context_parallel_size != 1:
        raise ValueError("[LWD] MRV2 PCP support is deferred")
    if parallel_config.decode_context_parallel_size != 1:
        raise ValueError("[LWD] MRV2 DCP support is deferred")
    if parallel_config.enable_dbo:
        raise ValueError("[LWD] MRV2 DBO is not supported")


class LwdCloudModelRunnerMixin(GPUModelRunner):
    model_state: LwdCloudModelStateMixin
    runner_kind = "v2"

    def init_lwd_cloud_runner(self, worker: Any) -> None:
        _validate_lwd_v2_config(self.vllm_config)
        self.worker = worker
        self._lwd_pending_down_payload: list[LwdDownPayload] | None = None
        self._lwd_request_connections: dict[str, LwdConnectionId] = {}
        self._lwd_down_builder = LwdDownPayloadBuilder(self.device)

    def create_speculator(self) -> Any:
        assert self.speculative_config is not None
        if self.speculative_config.method == "mtp":
            return LwdCloudMTPSpeculator(self.vllm_config, self.device)
        return super().create_speculator()

    def lwd_model_state_overrides(self) -> dict[type[ModelState], type[ModelState]]:
        return {DefaultModelState: LwdCloudModelState}

    def create_model_state(self) -> ModelState:
        native_cls = self.resolve_model_state_cls(self.model)
        model_state_cls = self.lwd_model_state_overrides().get(native_cls, native_cls)
        return init_model_state(
            self.vllm_config,
            self.model,
            self.encoder_cache,
            self.device,
            model_state_cls=model_state_cls,
        )

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        super().load_model(*args, **kwargs)
        if not isinstance(self.model_state, LwdCloudModelStateMixin):
            raise TypeError(
                "[LWD] MRV2 requires the LWD model state, got "
                f"{type(self.model_state).__name__}"
            )
        prompt_stage = getattr(self.worker, "_lwd_stager", None)
        self.model_state.bind_lwd_prompt_stage(
            prompt_stage,
            self._lwd_request_connection,
            getattr(self.worker, "_lwd_up_src_ranks", None),
            get_tp_group().rank,
        )
        self._install_lwd_penalties()
        self._install_lwd_model_wrapper()

    def _install_lwd_penalties(self) -> None:
        if self.sampler is None:
            return
        previous = self.sampler.penalties_state
        penalties = LwdCloudPenaltiesState(self.vllm_config, previous.req_states)
        self.sampler.penalties_state = penalties
        self.sampler.logits_processors = [
            penalties if processor is previous else processor
            for processor in self.sampler.logits_processors
        ]

    def _install_lwd_model_wrapper(self) -> None:
        return

    def _lwd_request_connection(self, req_id: str) -> LwdConnectionId:
        stamped = getattr(self, "_lwd_request_connections", {}).get(req_id)
        if stamped is not None:
            return stamped
        worker = getattr(self, "worker", None)
        connections = getattr(worker, "_lwd_connections", ())
        if not connections:
            return LwdConnectionId(0, 0, 0)
        edge_id, _ = parse_edge_id(req_id)
        candidates = [
            connection for connection in connections if connection.edge_id == edge_id
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"[LWD] req={req_id} has no unique local connection for edge {edge_id}"
            )
        return candidates[0]

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # #region debug-point A:lwd-update-reqs
        _debug_t0 = time.monotonic()
        # #endregion
        super().update_requests(scheduler_output)
        # #region debug-point A:lwd-update-reqs
        _debug_t_super = time.monotonic()
        # #endregion
        req_ids = [req.req_id for req in scheduler_output.scheduled_new_reqs]
        req_ids.extend(scheduler_output.scheduled_cached_reqs.req_ids)
        for req_id in req_ids:
            self._lwd_request_connections[req_id] = self._lwd_request_connection(req_id)
        # #region debug-point A:lwd-update-reqs
        _debug_t_conn = time.monotonic()
        # #endregion
        if self.worker is None:
            return
        cached_reqs = scheduler_output.scheduled_cached_reqs
        needs_align = any(
            computed
            < self.req_states.prefill_len.np[self.req_states.req_id_to_index[req_id]]
            for req_id, computed in zip(
                cached_reqs.req_ids, cached_reqs.num_computed_tokens
            )
        )
        view: LwdCloudBatchView | None = None
        if needs_align:
            view = LwdCloudBatchView(
                req_ids=list(cached_reqs.req_ids),
                idx_mapping_np=np.array(
                    [
                        self.req_states.req_id_to_index[req_id]
                        for req_id in cached_reqs.req_ids
                    ],
                    dtype=np.intp,
                ),
                num_scheduled_tokens=np.array(
                    [
                        scheduler_output.num_scheduled_tokens[req_id]
                        for req_id in cached_reqs.req_ids
                    ],
                    dtype=np.int32,
                ),
                num_computed_tokens_np=np.array(
                    cached_reqs.num_computed_tokens,
                    dtype=np.int32,
                ),
                prefill_len_np=np.array(
                    [
                        self.req_states.prefill_len.np[
                            self.req_states.req_id_to_index[req_id]
                        ]
                        for req_id in cached_reqs.req_ids
                    ],
                    dtype=np.int32,
                ),
                query_start_loc_np=np.array([], dtype=np.int32),
            )
        # #region debug-point A:lwd-update-reqs
        _debug_t_view = time.monotonic()
        # #endregion
        if view is not None:
            self.model_state.lwd_input_assembler.align_consumed(view)
        # #region debug-point A:lwd-update-reqs
        _debug_t_align = time.monotonic()
        lwd_logger.info(
            "[Lwd][perf][DEBUG] lwd-update-reqs ts=%.3f seqno=%d reqs=%d "
            "new=%d cached=%d super=%.2f conn=%.2f view=%.2f align=%.2f "
            "total=%.2fms session=ucx-itl-degradation run=pre-fix h=A "
            "loc=lwd-update-reqs",
            _debug_t_align,
            getattr(self, "_debug_v2_seqno", -1),
            len(req_ids),
            len(scheduler_output.scheduled_new_reqs),
            len(scheduler_output.scheduled_cached_reqs.req_ids),
            (_debug_t_super - _debug_t0) * 1000,
            (_debug_t_conn - _debug_t_super) * 1000,
            (_debug_t_view - _debug_t_conn) * 1000,
            (_debug_t_align - _debug_t_view) * 1000,
            (_debug_t_align - _debug_t0) * 1000,
        )
        # #endregion

    def _lwd_collect_down_payloads(
        self,
        batch: LwdDownBatch,
        input_batch: InputBatch,
    ) -> list[LwdDownPayload]:
        req_ids = list(input_batch.req_ids)
        request_connections = {
            req_id: self._lwd_request_connection(req_id) for req_id in req_ids
        }
        payloads = []
        for connection in sorted(set(request_connections.values())):
            connection_rows = batch.valid_rows & np.asarray(
                [request_connections[req_id] == connection for req_id in req_ids],
                dtype=np.bool_,
            )
            payload = self._lwd_down_builder.build(
                batch._replace(valid_rows=connection_rows, connection=connection)
            )
            if payload is not None:
                payloads.append(payload)
        return payloads

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        wire_endpoint = get_tp_group().rank_in_group == 0
        if not wire_endpoint:
            return super().sample(hidden_states, input_batch, grammar_output)
        # #region debug-point A:lwd-sample-split
        # setup = gather sampled rows; native = super().sample; pack = rank
        # encode (full-vocab) + DOWN payload build inside _collect.
        _debug_t0 = time.monotonic()
        # #endregion
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        valid_rows = input_batch.idx_mapping_np >= 0
        num_draft = input_batch.num_draft_tokens_per_req
        if num_draft is not None:
            num_draft = num_draft.copy()
        self.model_state.clear_lwd_sample_logits()
        # #region debug-point A:lwd-sample-split
        _debug_t1 = time.monotonic()
        # #endregion
        sampler_output, num_sampled, num_rejected = super().sample(
            hidden_states, input_batch, grammar_output
        )
        # #region debug-point A:lwd-sample-split
        _debug_t2 = time.monotonic()
        # #endregion
        logits = self.model_state.take_lwd_sample_logits()
        self._lwd_pending_down_payload = None
        if logits is not None:
            if logits.shape[0] != sample_hidden_states.shape[0]:
                raise RuntimeError("[LWD] captured logits do not match sampled rows")
            self._lwd_pending_down_payload = self._lwd_collect_down_payloads(
                LwdDownBatch(
                    sample_hidden_states=sample_hidden_states,
                    logits=logits,
                    sampled_token_ids=sampler_output.sampled_token_ids,
                    req_ids=list(input_batch.req_ids),
                    valid_rows=valid_rows,
                    num_draft_tokens_per_req=num_draft,
                    num_sampled_tokens=num_sampled,
                ),
                input_batch,
            )
        # #region debug-point A:lwd-sample-split
        _debug_t3 = time.monotonic()
        lwd_logger.info(
            "[Lwd][perf][DEBUG] lwd-sample-split ts=%.3f seqno=%d rows=%d "
            "valid=%d setup=%.2f native=%.2f pack=%.2f total=%.2fms "
            "session=ucx-itl-degradation run=pre-fix h=A loc=lwd-sample-split",
            _debug_t3,
            getattr(self, "_debug_v2_seqno", -1),
            sample_hidden_states.shape[0],
            int(np.count_nonzero(valid_rows)),
            (_debug_t1 - _debug_t0) * 1000,
            (_debug_t2 - _debug_t1) * 1000,
            (_debug_t3 - _debug_t2) * 1000,
            (_debug_t3 - _debug_t0) * 1000,
        )
        # #endregion
        return sampler_output, num_sampled, num_rejected

    def take_lwd_pending_down_payload(self) -> list[LwdDownPayload] | None:
        payload = self._lwd_pending_down_payload
        self._lwd_pending_down_payload = None
        return payload

    def lwd_release_finished(self, finished_req_ids: list[str]) -> None:
        for req_id in finished_req_ids:
            self._lwd_request_connections.pop(req_id, None)
            req_index = self.req_states.req_id_to_index.get(req_id)
            if req_index is not None:
                self.model_state.next_prompt_embeds[req_index].zero_()


class LwdCloudModelRunnerV2(LwdCloudModelRunnerMixin, GPUModelRunner):
    def __init__(
        self, vllm_config: Any, device: torch.device, worker: Any = None
    ) -> None:
        super().__init__(vllm_config, device)
        self.init_lwd_cloud_runner(worker)
