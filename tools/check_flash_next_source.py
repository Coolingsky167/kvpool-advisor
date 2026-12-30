"""独立核对 Flash-Next 的 PP1 公共键与 PP2 的 PLE 查键条件。

从指定提交读取选定的 Python 函数，传入模型目录构造的规格和张量视图。
NumPy 只用于此离线核对。记录申请、逐层拷贝描述符和发布参数，不发起设备 I/O。
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from itertools import chain
import logging
from math import prod
from pathlib import Path
import re
import subprocess
import sys
from types import MethodType, SimpleNamespace as NS
from typing import cast
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.catalog import get_profile
from kvpool_advisor.catalog_layout import infer_qsa_block
from kvpool_advisor.planner import plan

CORE = "e87f2af7a56295e0ada7df45ca9ef681f033bc83"
ASCEND = "5e44f8872cc5ea4eac8793e7fad73b32e8585a3a"
PROJECTED_ASCEND = "78db716d82685b769855578827f7f2d1debf2088"
STORE = "distributed/kv_transfer/kv_pool/ascend_store/"
BLOCK = 1792
CHUNK = 4
SLOTS = CHUNK + 1  # 另留 0 号空页
MODEL = "qwen3.8-flash-next"


@lru_cache(None)
def source(repo, revision, path):
    # 固定 git 对象，避免执行工作区改动，也不需要切换分支。
    content = subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo),
                                       "cat-file", "blob", f"{revision}:{path}"])
    return ast.parse(content, filename=path)


def load_functions(env, repo, revision, path, names):
    tree = source(repo, revision, path)
    for target in names.split():
        scope, _, name = target.rpartition(".")
        parent = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == scope) if scope else tree
        matches = [n for n in ast.walk(parent) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
        if len(matches) != 1:
            raise ValueError(f"{path} 找到 {len(matches)} 个 {target}")
        node = matches[0]
        # 只抽取函数体，方法由下面的测试夹具显式绑定。
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        exec(compile(ast.Module([node], type_ignores=[]), path, "exec"), env)


@dataclass(frozen=True)
class MambaSpec:
    shapes: tuple
    dtypes: tuple
    block_size: int
    tp_replicated: bool = False
    mamba_cache_mode: str = "align"
    num_speculative_blocks: int = 0
    page_size_padded: int | None = None
    block_stride_alignment: int | None = None
    mamba_type: str = "gdn"


class FullAttentionSpec(NS):
    pass


class MLAAttentionSpec(FullAttentionSpec):
    pass


class CircularBufferSpec(NS):
    pass


class UniformTypeKVCacheSpecs(NS):
    @classmethod
    def from_specs(cls, specs):
        return cls(kv_cache_specs=specs)


@dataclass
class KVCacheGroupSpec:
    layer_names: list
    kv_cache_spec: object
    is_eagle_group: bool = False


class TensorView:
    """只提供注册代码读取的形状、步长和元素宽度，无张量内容。"""
    def __init__(self, blocks, shape, width):
        self.shape = (blocks * SLOTS, *shape)
        self.width = width

    def __getitem__(self, key):
        return NS(numel=lambda: prod(self.shape[1:]))

    def stride(self, i=None):
        steps = tuple(prod(self.shape[j + 1:]) for j in range(len(self.shape)))
        return steps if i is None else steps[i]

    def element_size(self):
        return self.width

    def numel(self):
        return prod(self.shape)

    def data_ptr(self):
        return id(self)


def upstream(core, ascend):
    import numpy as np

    env = dict(globals(), logger=logging.getLogger("source-check"), np=np,
               KVCacheStoreLayerSendingThread=type("Sender", (NS,), {}),
               KVCacheGroup=type("KVCacheGroup", (), {}),
               MambaManager=NS(layer_config=lambda spec, **params: NS(spec=spec, **params)),
               get_kv_cache_checkpoint_alignment=lambda cfg: BLOCK,
               get_mamba_num_speculative_blocks=lambda cfg: 0,
               get_kv_cache_compression_ratio=lambda s: s.tokens_per_state,
               is_conv_state_dim_first=lambda: False, divide=lambda a, b: a // b,
               cdiv=lambda a, b: (a + b - 1) // b, GBSA_PAGE_SIZE=128,
               FullAttentionManager=NS(layer_config=lambda spec: spec), SparseCacheRole=NS(INDEXER="indexer"),
               LAYERWISE_READ_LEASE_TTL_MS=1, MEMCACHE_SSD_HIT_GVA=2**64-1, NULL_BLOCK_ID=0,
               block_hash_to_str=str)
    env["kvi"] = NS(KVCacheGroup=env["KVCacheGroup"])
    load_functions(env, core, CORE, "vllm/model_executor/layers/mamba/abstract.py",
                   "MambaBase.get_kv_cache_config")
    env["mamba_layer_config"] = env.pop("get_kv_cache_config")
    for path, names in [
        ("config/model.py", "get_num_kv_heads"),
        ("v1/kv_cache_interface.py", "get_reusable_prefix_length"),
        ("v1/core/kv_cache_planning.py", "_project_kv_cache_groups_to_worker"),
        ("v1/core/kv_cache_coordinator.py", "replay_boundaries"),
        ("v1/core/single_type_kv_cache_manager.py",
         "CircularBufferManager.prefix_cacheable MambaManager.reachable_block_mask"),
        ("models/qwen4_exp/common/qsa_indexer.py", "QSACompressedKeyCache.get_kv_cache_config"),
        ("models/qwen4_exp/amd/ple_layer.py",
         "Qwen4ExpPLELayer.get_state_shape Qwen4ExpPLELayer.is_kv_cache_tp_replicated"),
        ("model_executor/layers/mamba/mamba_utils.py",
         "_orient_conv_shape short_conv_state_shape gated_delta_net_state_shape"),
        ("models/qwen4_exp/amd/model.py", "get_ple_mamba_state_shape_from_config "
         "get_gdn_mamba_state_shape_from_config Qwen4ExpForCausalLM.get_mamba_specs_from_config"),
    ]:
        load_functions(env, core, CORE, "vllm/" + path, names)
    for path, names in [
        ("core/kv_cache_compat.py", "get_group_layout get_group_layer_layouts"),
        ("core/kv_cache_interface.py", "is_prefix_cacheable"),
        ("models/qwen4_exp/c8_formats.py", "QSAIndexerFormat"),
        ("models/qwen4_exp/qsa.py", "AscendQSAIndexer.configure_cache_format"),
        ("models/qwen4_exp/cache_config.py", "_owner_sort_key _prepare_qsa_composite_groups "
         "_merge_qsa_composite_groups _merge_mamba_state_groups"),
        (STORE+"cache_config.py", "TPMismatchInfo _as_positive_int infer_tp_mismatch_info "
         "infer_group_block_sizes get_sharded_mamba_group_ids is_kv_save_role infer_cacheable_group_ids "
         "get_group_block_size"),
        (STORE+"coordinator.py", "AscendStoreCoordinator.store_mask"),
        (STORE+"kv_transfer.py", "KeyHeadMode key_head_or_tp_rank"),
        (STORE+"pool_keys.py", "get_block_hashes"),
        (STORE+"backend/layerwise_keys.py", "LayerwiseKeyBuilder"),
        (STORE+"backend/memcache_backend.py", "make_full_key MemcacheBackend.bind_layerwise_keys"),
        (STORE+"pool_scheduler.py", "_infer_mamba_groups"),
        (STORE+"pool_worker.py", "_init_key_head_config _group_key_head_mode _infer_group_uses_align_state "
         "_infer_cache_group_metadata _get_cache_block_metadata _get_cache_transfer_segments "
         "_get_combined_cache_transfer_segments _global_group_alloc_size _get_host_num_blocks"),
        (STORE+"layerwise/metadata.py", "get_partial_block_index masked_block_runs LayerBatchReqMeta LayerBlockRange "
         "SharedBlockData LayerTransferTask"),
        (STORE+"layerwise/kv_transfer.py", "LayerBatchBuilder KVCacheStoreLayerSendingThread.build_shared_data "
         "KVCacheStoreLayerSendingThread._copy_gva_layers"),
        (STORE+"layerwise/planes/gva.py", "_select_block_indices _alloc_gvas_for_save_for_request"),
        (STORE+"layerwise/pool_worker.py", "_is_layerwise_save_leader _is_layerwise_save_owner "
         "_layerwise_save_mask _layerwise_save_full_end _pool_keys_missing _probe_pool_missing_keys "
         "_get_continuation_window_pages _compute_reachable_store_masks _build_shared_save_data "
         "_masked_block_runs_cached _process_save_for_layer_batch"),
        (STORE+"layerwise/pool_scheduler.py", "_make_layerwise_hit_check_keys _query_layerwise_block_hits"),
    ]:
        load_functions(env, ascend, ASCEND, "vllm_ascend/" + path, names)
    calc = NS(_orient_conv_shape=env["_orient_conv_shape"])
    bind(calc, env, "short_conv_state_shape gated_delta_net_state_shape")
    env["MambaStateShapeCalculator"] = calc
    return NS(**env)


def bind(obj, env, names):
    for name in names.split():
        setattr(obj, name, MethodType(env[name], obj))


def check_auto_block(u, core, ascend):
    """离线执行上游混合页对齐、状态规格、QSA 槽宽与 dtype 分支。"""
    from contextlib import nullcontext

    profile = get_profile(MODEL)
    f = NS(**profile.record["fields"])
    dtype_widths = {"bfloat16": 2, "float32": 4}
    env = dict(vars(u), get_dtype_size=int, STR_DTYPE_TO_TORCH_DTYPE=dtype_widths,
               get_kv_cache_torch_dtype=lambda dtype, default: default,
               get_current_vllm_config_or_none=lambda: None,
               QSAMXSpec=type("MX", (), {}), QSAInt8C8Spec=type("C8", (), {}), INT8_C8_SCALE_BYTES=32)
    interface = "vllm/v1/kv_cache_interface.py"
    load_functions(env, core, CORE, interface, "MambaSpec.state_content_size_bytes MambaSpec.page_size_bytes")

    class State(MambaSpec):
        state_content_size_bytes = property(env["state_content_size_bytes"])
        page_size_bytes = property(env["page_size_bytes"])

    env["MambaSpec"] = State
    load_functions(env, core, CORE, interface, "AttentionSpec.num_heads AttentionSpec.state_content_size_bytes "
                   "AttentionSpec.unpadded_page_size_bytes AttentionSpec.page_size_bytes")

    @dataclass(frozen=True)
    class Attention:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: int
        kv_quant_mode: object
        num_head_slots: int | None = None
        state_content_bytes: int | None = None
        page_size_padded = None
        head_size_v = property(lambda self: self.head_size)
        num_states = property(lambda self: self.block_size)
        num_heads = property(env["num_heads"])
        state_content_size_bytes = property(env["state_content_size_bytes"])
        unpadded_page_size_bytes = property(env["unpadded_page_size_bytes"])
        page_size_bytes = property(env["page_size_bytes"])

    load_functions(env, core, CORE, "vllm/model_executor/layers/mamba/mamba_utils.py",
                   "MambaStateDtypeCalculator._mamba_state_dtype MambaStateDtypeCalculator.gated_delta_net_state_dtype")
    calc = env["MambaStateDtypeCalculator"] = NS()
    bind(calc, env, "_mamba_state_dtype gated_delta_net_state_dtype")
    load_functions(env, core, CORE, "vllm/models/qwen4_exp/amd/model.py",
                   "Qwen4ExpForCausalLM.get_gdn_mamba_state_dtype_from_config "
                   "Qwen4ExpForCausalLM.get_mamba_specs_from_config")
    model = NS(get_ple_mamba_state_dtype_from_config=lambda _: (2,))
    bind(model, env, "get_ple_mamba_state_shape_from_config get_gdn_mamba_state_shape_from_config "
         "get_gdn_mamba_state_dtype_from_config get_mamba_specs_from_config")
    # 通过 super() 的上游模型替身运行 Ascend 对 PLE 独立页的过滤。
    env["super"] = lambda: model
    load_functions(env, ascend, ASCEND, "vllm_ascend/models/qwen4_exp/model.py",
                   "AscendQwen4ExpForCausalLM.get_mamba_specs_from_config")
    ascend_model = NS()
    bind(ascend_model, env, "get_mamba_specs_from_config")
    load_functions(env, ascend, ASCEND, "vllm_ascend/models/qwen4_exp/qsa.py",
                   "AscendQSABackend.customize_spec AscendQSABackend.get_supported_kernel_block_sizes")
    backend = NS(get_supported_kernel_block_sizes=env["get_supported_kernel_block_sizes"])
    bind(backend, env, "customize_spec")
    load_functions(env, core, CORE, "vllm/platforms/interface.py", "Platform._align_hybrid_block_size")
    platform = NS(_find_non_ssm_backends=lambda _: [backend])
    modules = {
        "vllm.config.vllm": NS(set_current_vllm_config=nullcontext),
        "vllm.model_executor.layers.mamba.abstract": NS(get_mamba_prefill_checkpoint_alignment=lambda _: None),
        "vllm.model_executor.models": NS(ModelRegistry=NS(resolve_model_cls=lambda *a, **kw: (ascend_model, None))),
        "vllm.utils.math_utils": NS(cdiv=u.cdiv),
        "vllm.utils.torch_utils": NS(STR_DTYPE_TO_TORCH_DTYPE=dtype_widths),
        "vllm.v1.attention.backend": NS(MultipleOf=type("MultipleOf", (), {})),
        "vllm.v1.kv_cache_interface": NS(AttentionSpec=Attention, MambaSpec=State, MLAAttentionSpec=None,
                                        get_kv_quant_mode=lambda _: None),
    }
    with patch.dict(sys.modules, modules):
        for dtype, precision in (("bfloat16", "bf16_fp16"), ("float32", "fp32")):
            for tp in (1, 2, 4):
                # 仅普通 BF16 KV、无草稿、无额外检查点对齐限制。
                cache = NS(cache_dtype="auto", mamba_cache_dtype="auto", mamba_ssm_cache_dtype=dtype,
                           block_size=min(backend.get_supported_kernel_block_sizes()), use_replayssm=False,
                           mamba_page_size_padded=None, enable_prefix_caching=True)
                config = NS(dtype=2, hf_text_config=f, use_mla=False, architecture=MODEL,
                            get_head_size=lambda: f.head_dim, model_arch_config=NS(total_num_kv_heads=f.num_key_value_heads))
                bind(config, env, "get_num_kv_heads")
                cfg = NS(cache_config=cache, model_config=config, speculative_config=None,
                         parallel_config=NS(tensor_parallel_size=tp))
                state, = ascend_model.get_mamba_specs_from_config(cfg)
                env["_align_hybrid_block_size"](platform, cfg, backend)
                expected = infer_qsa_block(profile, dict(kv="bf16_fp16", recurrent=precision), tp)
                assert cache.block_size == cache.mamba_block_size == expected
                print(f"{dtype} TP{tp} GDN {state.page_size_bytes:,} B，自动对齐到 {cache.block_size} token")


def make_groups(u, cfg, f):
    # 非 MTP、无 ReplaySSM。dtype 以元素字节数代替设备类型。
    model = NS(get_gdn_mamba_state_dtype_from_config=lambda _: (2, 4),
               get_ple_mamba_state_dtype_from_config=lambda _: (2,))
    bind(model, vars(u), "get_ple_mamba_state_shape_from_config get_gdn_mamba_state_shape_from_config")
    gdn, ple = (replace(s, block_size=BLOCK) for s in u.get_mamba_specs_from_config(model, cfg))
    # Ascend 的页面对齐入口会过滤 PLE。实际注册由层本身的 MambaBase 产生。
    layer = NS(hc_hidden_size=f.hidden_size * f.hc_count, num_spec_tokens=0, mamba_type="short_conv",
               conv_state_len=(f.ple_conv_kernel_size - 1) * f.ngram_size,
               get_state_dtype=lambda: (2,), use_flashinfer_replayssm=False)
    bind(layer, vars(u), "get_state_shape")
    layer.is_kv_cache_tp_replicated = u.is_kv_cache_tp_replicated(layer)
    registered = u.mamba_layer_config(layer, cfg)
    assert registered.enable_prefix_caching and registered.spec.shapes == ple.shapes
    ple = registered.spec
    compressed = NS(cache_config=cfg.cache_config, head_size=f.indexer_head_dim,
                    dtype=2, compress_ratio=f.indexer_compress_ratio)
    u.configure_cache_format(NS(compressed_key_cache=compressed), u.QSAIndexerFormat.BF16)
    index = u.get_kv_cache_config(compressed, cfg)
    assert index.num_kv_heads == 1 and ple.tp_replicated and not gdn.tp_replicated
    heads = u.get_num_kv_heads(cfg.model_config, cfg.parallel_config)
    specs, tensors = {}, {}
    for layer in range(f.num_hidden_layers):
        name = f"model.layers.{layer}."
        if (layer + 1) % f.full_attention_interval == 0:
            name += "self_attn."
            specs[name+"attn"] = FullAttentionSpec(block_size=BLOCK)
            specs[name+"indexer.compressed_key_cache"] = index
            specs[name+"indexer.raw_key_cache"] = CircularBufferSpec(
                block_size=index.tokens_per_state, prefix_cacheable=u.prefix_cacheable(None, None))
            # 1 个外池块对应 14 个 128-token kernel page。压缩索引每 4 token 一行。
            pages = BLOCK // 128
            tensors[name+"attn"] = [TensorView(pages, (128, heads, f.head_dim), 2) for _ in range(2)]
            tensors[name+"indexer.compressed_key_cache"] = [
                TensorView(pages, (128 // index.tokens_per_state, index.num_kv_heads, index.head_size), index.dtype)]
        else:
            specs[name+"gdn"] = gdn
        if layer in f.ple_layer_ids:
            specs[f"model.layers.{layer}.ple"] = ple
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            tensors[name] = [TensorView(1, shape, width) for shape, width in zip(spec.shapes, spec.dtypes, strict=True)]
    # 以单层规格代替默认分组入口，其后使用上游真实的合组、交错分层逻辑。
    groups = [KVCacheGroupSpec([k], v) for k, v in specs.items()]
    owners = u._prepare_qsa_composite_groups(specs)
    groups = u._merge_qsa_composite_groups(groups, specs, *owners)
    groups = u._merge_mamba_state_groups(groups, len(owners[0]))
    # 按组内层名识别角色，不依赖默认分组顺序或写死上游 group_id。
    roles = {}
    for i, group in enumerate(groups):
        name = group.layer_names[0]
        if name in owners[2]:
            continue
        roles[i] = "full" if name in owners[0] else "ple" if name.endswith(".ple") else "gdn"
    assert u.infer_cacheable_group_ids(groups) == list(roles)
    return groups, roles, tensors


def check_masks(u, w, roles, req):
    """用 vLLM 的稀疏状态规则和 AscendStore 对齐补点，单独检查第 65 块。"""
    states = {i for i, role in roles.items() if role != "full"}

    def reachable(end, interval, prompt):
        n = end // BLOCK
        mask = u.reachable_block_mask(None, 0, n, BLOCK, BLOCK, None, retention_interval=interval,
                                      reachable_boundaries=u.replay_boundaries(prompt, 0))
        return [(0, []) if i not in roles else (n, mask if i in states else None)
                for i in range(w.num_kv_cache_groups)]

    coordinator = NS(retention_interval=0, enable_partial_hash_hits=False, mamba_group_ids=states,
                     _cached_reachable_masks=reachable)
    bind(coordinator, vars(u), "store_mask")
    w.token_database = w.cache_coordinator = coordinator
    w.cache_transfer_granularity = BLOCK
    tail = coordinator.store_mask(65 * BLOCK, 117964)
    for i in states:
        assert tail[i] == [False] * 64 + [True]
    masks = u._compute_reachable_store_masks(w, req)
    for i, role in roles.items():
        assert list(masks[i]) == ([True] * CHUNK if role == "full" else [False] * (CHUNK - 1) + [True])
    req.transfer.store_masks = masks


def copy_and_publish(u, w, req, groups, roles, bases, records, published, *,
                     stage_start=0, stage_layers=None, placeholders=frozenset()):
    """在后端边界截获区间，检查写入地址无空洞、无重叠，且成功发布一次。"""
    spans = {}

    def copy(gvas, addresses, sizes, direction):
        assert direction == 0 and len(gvas) == len(addresses) == len(sizes)
        for gva, addr, size in zip(gvas.tolist(), addresses.tolist(), sizes.tolist(), strict=True):
            assert addr > 0 and size > 0
            key = bases[gva // 2**30]
            spans.setdefault(key, []).append((gva % 2**30, size))
        return 0

    def finish(names, status):
        # 空阶段键只能随其他真实拷贝的完成事件提交，自身不能有 PLE 数据段。
        assert set(names) == set(req.transfer.save_keys) == set(spans) | placeholders
        assert set(spans).isdisjoint(placeholders)
        assert set(names).isdisjoint(published) and len(names) == len(set(names))
        assert status == [0] * len(names)
        for k in spans:
            cursor = 0
            for offset, size in sorted(spans[k]):
                assert offset == cursor
                cursor += size
            assert cursor == records[k]
        published.update(names)
        return status

    w.num_layers = stage_layers or w.total_layers
    w.layer_save_tasks = [[] for _ in range(w.num_layers)]
    w._masked_runs_cache = {}
    builders = {}
    for i in roles:
        layers = sorted({u._owner_sort_key(name)[0] for name in groups[i].layer_names})
        if not layers:
            continue
        builders[i] = u.LayerBatchBuilder(w, sum(w.group_block_len[i]), len(layers), i)
        for local, layer in enumerate(layers):
            u._process_save_for_layer_batch(w, [req], layer - stage_start, i, local)
    # 同一物理层可以同时包含 GDN 和 PLE，两组必须各自产生任务。
    assert Counter(task.group_id for task in w.layer_save_tasks[2]) == Counter(
        i for i in roles if any(u._owner_sort_key(n)[0] == 2 + stage_start for n in groups[i].layer_names))
    sender = w.kv_send_thread = u.KVCacheStoreLayerSendingThread(
        group_builders=builders, save_disabled=NS(is_set=lambda: False), write_results={},
        sync_save_events=[NS(synchronize=lambda: None)] * w.num_layers,
        m_store=NS(batch_write_finish=finish), _batch_copy=copy)
    bind(sender, vars(u), "build_shared_data")
    u._build_shared_save_data(w)
    for tasks in w.layer_save_tasks:
        if tasks:
            assert u._copy_gva_layers(sender, tasks)
    assert set(spans) | placeholders == set(req.transfer.save_keys) and not sender.write_results


def check_pp2_ple_lookup(u, w, cfg, cache, roles, block_hash):
    """对照调度器与无 PLE 阶段的键候选。空组是否发布占位键需实机核对。"""
    group, = (i for i, role in roles.items() if role == "ple")
    parallel = NS(**{**vars(cfg.parallel_config), "pipeline_parallel_size": 2})
    config = NS(**{**vars(cfg), "parallel_config": parallel})
    projected = NS(kv_cache_groups=cache.kv_cache_groups, pp_group_owner_stages={group: (0,)})
    keys = u.bind_layerwise_keys(None, vllm_config=config, kv_cache_config=projected, model_name="m",
                                 use_hybrid=True, grouped_block_size=w.grouped_block_size)
    scheduler = NS(**{**vars(w), "layerwise_keys": keys})
    required = u._make_layerwise_hit_check_keys(scheduler, group, block_hash)
    per_stage = [{keys.make_full_key(group, block_hash, rank, stage) for rank in range(w.tp_size)}
                 for stage in (0, 1)]
    assert len(required) == 2 * w.tp_size and set(required) == per_stage[0] | per_stage[1]
    visible = set(per_stage[0])
    scheduler.store_scheduler = NS(exists=lambda names: [int(name in visible) for name in names])
    assert u._query_layerwise_block_hits(scheduler, [required]) == [False]
    visible.update(per_stage[1])
    assert u._query_layerwise_block_hits(scheduler, [required]) == [True]

    @dataclass
    class NativeGroup(u.KVCacheGroup):
        # 仅模拟 PLE 的上游原生组，其余组的写入已在 PP1 路径独立核对。
        kv_cache_specs: dict
        distinct_specs: tuple
        unprojected_specs: tuple = ()
        block_size: int = BLOCK
        dcp_sharded: bool = False
        prefix_cacheable: bool = True

        @property
        def layer_names(self):
            return list(self.kv_cache_specs)

    layouts = u.get_group_layer_layouts(cache.kv_cache_groups[group])
    assert len(layouts) == 1 and u._owner_sort_key(next(iter(layouts)))[0] == 2
    native = NativeGroup(layouts, tuple(layouts.values()))
    empty, = u._project_kv_cache_groups_to_worker([native], {})
    assert not empty.layer_names and empty.unprojected_specs == native.distinct_specs
    # 空组继承全局 manager 的可缓存属性，本卡层列表为空。按原路径重新选举写入者。
    worker = NS(kv_cache_config=NS(kv_cache_groups=[empty]), use_block_key_layerwise=False, kv_role="kv_producer",
                save_decode_cache=False, use_kvpp=False, pcp_size=1, dcp_size=1, put_step=w.put_step,
                group_block_len={0: []}, page_size_bytes=object())
    worker.sharded_mamba_group_ids = u.get_sharded_mamba_group_ids(worker.kv_cache_config)
    worker.group_uses_align_state = u._infer_group_uses_align_state(worker)
    assert u.infer_cacheable_group_ids([empty]) == [0] and worker.group_uses_align_state == [False]
    assert u._global_group_alloc_size(worker, 0) is worker.page_size_bytes
    bind(worker, vars(u), "_is_layerwise_save_leader")
    candidates = set()
    for rank in range(w.tp_size):
        worker.tp_rank = rank
        if u._is_layerwise_save_owner(worker, 0):
            head = u.key_head_or_tp_rank(u._group_key_head_mode(worker, 0), rank, 0, w.tp_size, 1, w.put_step)
            candidates.add(keys.make_full_key(group, block_hash, head, 1))
    assert candidates <= per_stage[1] and len(candidates) == min(2, w.tp_size)
    visible.intersection_update(per_stage[0] | candidates)
    assert u._query_layerwise_block_hits(scheduler, [required]) == [w.tp_size <= 2]
    print(f"旧版 {ASCEND[:8]} TP{w.tp_size} PP2 条件推演，查询 {len(required)} 键，"
          f"持层阶段 {w.tp_size} 键，空阶段 {len(candidates)} 个候选。仅检查选举，不代表运行时发布结果。")


def projected_methods(u, core, ascend):
    """只替换本次核对的上游函数。管理参数用轻量类型构造，不加载 NPU 环境。"""
    env = dict(vars(u), MambaManager=NS(Params=type("Params", (NS,), {})),
               vllm_version_is=lambda version: False)
    load_functions(env, core, CORE, "vllm/v1/core/kv_cache_utils.py", "is_mamba_prefix_caching_group")
    for path, names in [
        ("pool_worker.py", "_infer_group_uses_align_state _group_key_head_mode "
         "_global_group_alloc_size _infer_cache_group_metadata"),
        ("pool_scheduler.py", "_infer_mamba_groups"),
        ("cache_config.py", "get_sharded_mamba_group_ids infer_cacheable_group_ids"),
        ("layerwise/pool_worker.py", "_is_layerwise_save_owner _is_layerwise_save_leader _build_shared_save_data "
         "_process_save_for_layer_batch"),
        ("layerwise/planes/gva.py", "_alloc_gvas_for_save_for_request"),
        ("layerwise/kv_transfer.py", "KVCacheStoreLayerSendingThread._copy_gva_layers"),
        ("layerwise/pool_scheduler.py", "_make_layerwise_hit_check_keys _query_layerwise_block_hits"),
    ]:
        load_functions(env, ascend, PROJECTED_ASCEND, "vllm_ascend/" + STORE + path, names)
    return NS(**env)


def check_projected_pp2(u, w, cfg, groups, roles, req, records, bases, published, item):
    """用两段真实层名、全局组管理属性和有效页，验证申请→拷贝→提交→查键。"""
    item["deployment"]["pp"] = 2
    manifest = plan(item)["layout"]["parallel"]
    lookup = manifest["pp_lookup"]
    ple, = (i for i, role in roles.items() if role == "ple")
    cfg.parallel_config.pipeline_parallel_size = 2
    keys = u.bind_layerwise_keys(None, vllm_config=cfg, kv_cache_config=w.kv_cache_config, model_name="m",
                                 use_hybrid=True, grouped_block_size=w.grouped_block_size)
    w.layerwise_keys = keys
    records.clear()
    published.clear()
    bases.clear()
    bind(w, vars(u), "_global_group_alloc_size _is_layerwise_save_leader _is_layerwise_save_owner _group_key_head_mode")
    for stage in manifest["stages"]:
        start, end = stage["start"], stage["end"]
        w.pp_rank = stage["pp_rank"]
        w._global_to_local_layer = {i: i - start for i in range(start, end)}
        local = []
        for i, group in enumerate(groups):
            specs = {name: spec for name, spec in u.get_group_layer_layouts(group).items()
                     if start <= u._owner_sort_key(name)[0] < end}
            params = (u.MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=0)
                      if roles.get(i) in ("gdn", "ple") else None)
            local.append(NS(layer_names=list(specs), kv_cache_specs=specs, prefix_cacheable=i in roles,
                            manager_config=NS(params=params)))
        w.kv_cache_config = NS(kv_cache_groups=local)
        with patch.dict(sys.modules, {"vllm.v1.core.single_type_kv_cache_manager": u}):
            w.group_uses_align_state = u._infer_group_uses_align_state(w)
        w.cacheable_group_ids = u.infer_cacheable_group_ids(local)
        w.sharded_mamba_group_ids = u.get_sharded_mamba_group_ids(w.kv_cache_config)
        w.num_mamba_speculative_blocks_by_group = u._infer_mamba_groups(w)
        assert w.group_uses_align_state[ple] and ple not in w.sharded_mamba_group_ids
        for i in roles:
            u._infer_cache_group_metadata(w, i, local[i].layer_names)
        # 固定首个注册对象为本卡单层 K/V，页长由张量视图计算，不把工具估值传给上游。
        name = next(n for g in local for n in g.layer_names if n.endswith(".attn"))
        w.page_size_bytes = sum(w._get_cache_block_metadata(t, num_blocks=SLOTS)[0] for t in w.kv_caches[name])
        assert w.page_size_bytes == lookup["placeholder_key_bytes"]
        for rank in range(w.tp_size):
            w.tp_rank = rank
            w.metadata = [NS(head_or_tp_rank=u.key_head_or_tp_rank(w._group_key_head_mode(i), rank, 0,
                                                                   w.tp_size, 1, w.put_step)) for i in range(len(groups))]
            assert u._alloc_gvas_for_save_for_request(NS(_worker=w), [req], {}, set()) is not False
            key = keys.make_full_key(ple, req.block_hashes[-1], rank, w.pp_rank)
            placeholder = not local[ple].layer_names
            assert key in req.transfer.save_keys
            assert records[key] == (w.page_size_bytes if placeholder else 184320)
            copy_and_publish(u, w, req, local, roles, bases, records, published, stage_start=start,
                             stage_layers=end-start, placeholders={key} if placeholder else set())
    required = u._make_layerwise_hit_check_keys(w, ple, req.block_hashes[-1])
    assert len(set(required)) == lookup["required_keys"] and set(records) == published
    assert u._query_layerwise_block_hits(w, [required]) == [True]
    for key in required:
        published.remove(key)
        assert u._query_layerwise_block_hits(w, [required]) == [False]
        published.add(key)
    print(f"{PROJECTED_ASCEND[:8]} TP{w.tp_size} PP2  离线提交 {len(required)} 个 PLE 相关键，"
          f"含 {lookup['placeholder_keys']} 个占位键，单键 {w.page_size_bytes:,} B。逐个移除均判未命中。")


def check(u, tp, projected=None):
    profile = get_profile(MODEL)
    f = NS(**profile.record["fields"])
    cfg = NS(model_config=NS(hf_text_config=f, use_mla=False,
                             get_total_num_kv_heads=lambda: f.num_key_value_heads,
                             model_arch_config=NS(total_num_kv_heads=f.num_key_value_heads)),
             speculative_config=None, cache_config=NS(block_size=BLOCK, use_replayssm=False,
                 mamba_block_size=BLOCK, mamba_page_size_padded=None, enable_prefix_caching=True),
             parallel_config=NS(tensor_parallel_size=tp, pipeline_parallel_size=1))
    groups, roles, tensors = make_groups(u, cfg, f)
    cache = NS(kv_cache_groups=groups)
    sizes = u.infer_group_block_sizes(BLOCK, groups)
    keys = u.bind_layerwise_keys(None, vllm_config=cfg, kv_cache_config=cache, model_name="m",
                                 use_hybrid=True, grouped_block_size=sizes)
    records, writers, bases, published = {}, {}, {}, set()

    def allocate(names, lengths, ttl, sessions):
        assert len(names) == len(lengths) == len(sessions) and set(names).isdisjoint(records)
        records.update(zip(names, lengths, strict=True))
        writers.update(dict.fromkeys(names, w.tp_rank))
        # 每键给出不同的虚拟基址，便于由逐层偏移反查所属键。没有申请实际内存。
        ids = range(len(bases) + 1, len(bases) + 1 + len(names))
        bases.update(zip(ids, names, strict=True))
        return [i * 2**30 for i in ids]

    w = NS(tp_size=tp, pp_rank=0, pcp_size=1, dcp_size=1, pcp_rank=0, dcp_rank=0,
           layerwise_keys=keys, kv_cache_config=cache, kv_role="kv_producer", save_decode_cache=False,
           use_hybrid=True, use_mla=False, use_kvpp=False, use_block_key_layerwise=False, _extra_config={},
           use_layerwise=True, use_layerwise_transfer=True, can_put=True, layerwise_offload=False,
           sharded_mamba_group_ids=u.get_sharded_mamba_group_ids(cache), num_kv_cache_groups=len(groups),
           cacheable_group_ids=u.infer_cacheable_group_ids(groups), hash_block_size=BLOCK, grouped_block_size=sizes,
           total_layers=f.num_hidden_layers, kv_caches=tensors, _global_to_local_layer={},
           _extract_physical_layer_index=lambda name: u._owner_sort_key(name)[0],
           _transfer_layout=None, num_blocks=SLOTS, _as_cache_tuple=tuple, group_num_layers={},
           group_kv_caches_base_addr={}, group_block_len={}, group_block_stride={},
           group_layer_cache_entry_offsets={}, group_cache_entry_segments={},
           dspark_prefix_keys=None, use_scheduler_lookup=True,
           m_store=NS(batch_alloc=allocate, batch_is_exist=lambda ks: [int(k in published) for k in ks]))
    bind(w, vars(u), "_get_continuation_window_pages _get_host_num_blocks _get_cache_block_metadata "
         "_get_cache_transfer_segments _get_combined_cache_transfer_segments "
         "_global_group_alloc_size _is_layerwise_save_leader _is_layerwise_save_owner _layerwise_save_full_end "
         "_layerwise_save_mask _pool_keys_missing _probe_pool_missing_keys _group_key_head_mode "
         "_masked_block_runs_cached")
    w.group_uses_align_state = u._infer_group_uses_align_state(w)
    w.num_mamba_speculative_blocks_by_group = u._infer_mamba_groups(w)
    for i in roles:
        u._infer_cache_group_metadata(w, i, groups[i].layer_names)
    hashes = [f"ab{i:02x}" for i in range(CHUNK)]
    xfer = NS(load_keys=[])
    req = NS(req_id="test", can_save=True, block_hashes=hashes, get_block_ids_array=lambda i: list(range(1, SLOTS)),
             target_token_len=BLOCK*CHUNK, save_start_token=0, save_end_token=BLOCK*CHUNK, load_spec=None,
             transfer=xfer, affinity_session_id=1, is_last_chunk=False, num_prompt_tokens=117964, partial_block_index=None,
             get_transfer_arrays=lambda i, save: (xfer.block_ids_by_group_np[i], xfer.block_gvas_by_group_np[i]))
    check_masks(u, w, roles, req)
    # 首轮从空池申请，第二轮复用已发布的键，不能再次申请。
    for repeat in range(2):
        for rank in range(tp):
            w.tp_rank = rank
            u._init_key_head_config(w, cfg.model_config)
            w.metadata = [NS(head_or_tp_rank=u.key_head_or_tp_rank(w._group_key_head_mode(i), rank, 0,
                                                                   tp, 1, w.put_step)) for i in range(len(groups))]
            if u._alloc_gvas_for_save_for_request(NS(_worker=w), [req], {}, set()) is False:
                raise AssertionError("GVA 申请失败")
            if repeat:
                assert req.transfer.save_keys == []
            else:
                copy_and_publish(u, w, req, groups, roles, bases, records, published)

    item = profile.scenario()
    item["catalog"].update(kv="bf16_fp16", index="bf16_fp16", recurrent="fp32")
    item["deployment"].update(tp=tp, pp=1, block_alignment=BLOCK)
    layout = plan(item)["layout"]
    expected = {g["kind"]: g for g in layout["parallel"]["groups"]}
    queried, counts = set(), Counter()
    w.store_scheduler = NS(exists=w.m_store.batch_is_exist)
    for i, role in roles.items():
        kind = role
        if role == "gdn":
            ids = sorted(u._owner_sort_key(n)[0] for n in groups[i].layer_names)
            kind, = [k for k, layers in layout["state_layer_ids"].items() if ids == layers and k.startswith("gdn")]
        shard = expected.pop(kind)
        piece, = shard["pieces"]
        group_keys = u._make_layerwise_hit_check_keys(w, i, hashes[-1])
        assert len(group_keys) == shard["key_count"]
        assert [writers[k] for k in group_keys] == list(range(0, tp, piece["tp_stride"]))
        assert all(records[k] == piece["key_bytes"] for k in group_keys)
        assert u._query_layerwise_block_hits(w, [group_keys]) == [True]
        # 每个物理分片都是必要条件，不能只检查 leader。
        for key in group_keys:
            published.remove(key)
            assert u._query_layerwise_block_hits(w, [group_keys]) == [False]
            published.add(key)
        for block_hash in hashes[:-1]:
            earlier = u._make_layerwise_hit_check_keys(w, i, block_hash)
            assert u._query_layerwise_block_hits(w, [earlier]) == [role == "full"]
            if role == "full":
                assert all(records[k] == piece["key_bytes"] for k in earlier)
                queried.update(earlier)
        if role == "full":
            index_bytes = sum(records[k] for k in group_keys) - layout["block_kv_bytes"]
            assert index_bytes == shard["index_payload_bytes"] == min(tp, 2) * 1_376_256
        counts[role] += len(group_keys)
        queried.update(group_keys)
    assert not expected and queried == set(records) == published
    print(f"TP{tp} PP1  末块 {dict(counts)}  每块压缩索引 {index_bytes:,} B  "
          f"4 块含 1 次状态共 {len(published)} 个键，拷贝 {sum(records.values()):,} B")
    check_pp2_ple_lookup(u, w, cfg, cache, roles, hashes[-1])
    if projected is not None:
        check_projected_pp2(projected, w, cfg, groups, roles, req, records, bases, published, item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm", type=Path, required=True)
    parser.add_argument("--ascend", type=Path, required=True)
    parser.add_argument("--check-pp2", action="store_true", help="额外核对 78db716d 下的 PP2 管理配置与占位键提交")
    parser.add_argument("--check-auto-block", action="store_true", help="核对普通 BF16 KV 的混合页自动块长")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("源码核对需要启用 assert，请勿使用 -O")
    methods = upstream(args.vllm, args.ascend)
    if args.check_auto_block:
        check_auto_block(methods, args.vllm, args.ascend)
    projected = projected_methods(methods, args.vllm, args.ascend) if args.check_pp2 else None
    for degree in (1, 2, 4):
        check(methods, degree, projected)
