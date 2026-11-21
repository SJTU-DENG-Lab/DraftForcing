# SPDX-License-Identifier: Apache-2.0
"""Keep MiniMax-H3's fp32 boundary modules computing in fp32 under FSDP.

The released checkpoint is 99.948% bf16 (33.106 B) and 0.052% fp32 (17.2 M).
The fp32 part is not scattered: it is six modules at the edges of the network --
the two patch projections, the two time-embedder linears, and the two output
heads -- and the model casts the ACTIVATION to match at each of them
(``_embed`` -> fp32 rows, ``time_embedder`` -> fp32 sinusoid, ``final_layer``
-> ``h.to(fp32)``). Weight and activation are fp32 together there and bf16
together everywhere else, which is why the released model needs no autocast.

FSDP breaks that pairing from one side only. ``MixedPrecisionPolicy`` is
constructed once in common/model/placement.py and handed to every
``fully_shard`` call, so ``param_dtype: bfloat16`` all-gathers those six
modules' weights as bf16 while the model keeps casting their inputs to fp32 --
and ``_Linear.forward`` is a bare ``F.linear``, which raises rather than
promoting. Going the other way (``param_dtype: null`` with fp32 masters) fails
symmetrically in the 50-block trunk.

This plugin shards those six modules FIRST, each with its own fp32 policy.
``_get_managed_modules`` stops its DFS at any submodule that already carries an
FSDP state, so the wrap units and the root that placement shards afterwards
never reclaim them, and each unit keeps the policy it was created with. The
result is what the config alone cannot express: fp32 master weights everywhere
(``weight_dtype: float32``), compute dtype following the source annotation.

Config::

    placement:
      weight_dtype: float32
      plugins:
        - module: projects.minimax_h3.modeling.fp32_placement
          class_name: MiniMaxH3FP32ModulePlacement
      fsdp:
        wrap_modules: [CausalMiniMaxH3DiTBlock]
        param_dtype: bfloat16      # everything this plugin did not claim
        reduce_dtype: float32
        cpu_offload: true

The plugin takes no config of its own: the module set comes from the model and
every FSDP setting is read back from ``placement.fsdp`` so the two cannot drift.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

from common.distributed import ops
from common.logging import get_logger
from common.model.placement import PlacementPlugin, _get_hsdp_mesh
from projects.minimax_h3.modeling.transformer.model import MINIMAX_H3_FP32_PARAM_NAMES

logger = get_logger()


def fp32_module_path(param_name: str, declared: str) -> str | None:
    """Module to pre-shard for one declared fp32 parameter.

    The checkpoint name is ``video_patch_proj.weight``. peft then stores that
    tensor at ``video_patch_proj.base_layer.weight`` and puts ``lora_A`` /
    ``lora_B`` next to ``base_layer``. Sharding ``base_layer`` would leave those
    fp32 LoRA tensors in the root group, mixed with the bf16 trunk.
    """
    module_name, leaf = declared.rsplit(".", 1)
    for suffix in (declared, f"{module_name}.base_layer.{leaf}"):
        if param_name == suffix:
            prefix = ""
        elif param_name.endswith("." + suffix):
            prefix = param_name[: -(len(suffix) + 1)]
        else:
            continue
        return module_name if not prefix else f"{prefix}.{module_name}"
    return None


def align_parameter_dtypes(model: torch.nn.Module, owners: set[str]) -> None:
    """Give each future FSDP group one dtype.

    The streaming LoRA file is fp32. Those tensors sit in the same block as the
    bf16 trunk, and FSDP2 rejects that mix. Boundary modules stay fp32, including
    their LoRA; every other floating parameter is stored as bf16.
    """
    promoted = 0
    demoted: list[str] = []
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        inside = any(name == path or name.startswith(path + ".") for path in owners)
        if inside:
            if param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
                promoted += 1
            continue
        if param.dtype != torch.bfloat16:
            demoted.append(f"{name}:{param.dtype}")
            param.data = param.data.to(dtype=torch.bfloat16)
    logger.info(
        "aligned FSDP dtypes: %d boundary params -> fp32, %d trunk params -> bf16%s",
        promoted,
        len(demoted),
        "" if not demoted else f" (first: {demoted[:4]})",
    )


class MiniMaxH3FP32ModulePlacement(PlacementPlugin):
    """Pre-shard the fp32 boundary modules so their compute stays fp32."""

    def before_placement(self, state: dict[str, Any]) -> dict[str, Any]:
        model = state["model"]
        fsdp = state["config"].get("placement", {}).get("fsdp", None)
        assert fsdp is not None, (
            "MiniMaxH3FP32ModulePlacement only means anything under placement.fsdp; "
            "without it nothing all-gathers and no dtype is overridden"
        )

        # Derived from the model's own fp32 declaration rather than listed here
        # (a second list would be free to drift), and resolved against the LIVE
        # model rather than assumed: those names are relative to the DiT, while
        # the configured class is a wrapper that holds it as `.dit`. Matching on
        # the parameter's suffix keeps this correct under any wrapper depth --
        # taking the names as absolute is what made the first run die with
        # "MiniMaxH3CausalX0DiT has no attribute audio_patch_proj".
        owners: dict[str, set[str]] = {}
        for name, _ in model.named_parameters():
            for declared in MINIMAX_H3_FP32_PARAM_NAMES:
                path = fp32_module_path(name, declared)
                if path is not None:
                    owners.setdefault(path, set()).add(declared)
        found = {d for declared in owners.values() for d in declared}
        assert found == set(MINIMAX_H3_FP32_PARAM_NAMES), (
            "fp32 parameters the model declares but this model does not expose: "
            f"{sorted(set(MINIMAX_H3_FP32_PARAM_NAMES) - found)}"
        )
        align_parameter_dtypes(model, set(owners))
        paths = sorted(owners)

        # Mirror placement.py's mesh decision exactly. _get_hsdp_mesh is private
        # but importing it is the point: it caches by shape, and its own comment
        # requires every rank to build the same groups in the same order, so a
        # second mesh built here would not be the mesh the rest of the model uses.
        world_size = ops.get_world_size()
        shard_size = fsdp.get("shard_size") or min(ops.get_local_world_size(), world_size)
        kwargs: dict[str, Any] = {
            "mp_policy": MixedPrecisionPolicy(
                # The whole reason this plugin exists.
                param_dtype=torch.float32,
                reduce_dtype=getattr(torch, fsdp.get("reduce_dtype", "float32")),
                # Hardcoded, and NOT read from placement.fsdp: that knob is a
                # judgement about the bf16 trunk, where casting inputs DOWN
                # would collapse timesteps and rotary positions onto each other.
                # Here the cast would go UP and lose nothing -- which is exactly
                # why it must stay off. These six modules are handed fp32 rows
                # by the model on purpose; if that ever stops being true, the
                # mismatch should raise out of F.linear rather than be silently
                # upcast into an fp32 GEMM carrying bf16 precision. Passing it
                # explicitly is also required: torch's dataclass default is True.
                cast_forward_inputs=False,
            ),
            "reshard_after_forward": True,
        }
        if bool(fsdp.get("independent_replica", False)):
            from common.model.placement import get_independent_replica_mesh
            assert shard_size == 1, "independent target replicas require shard_size=1"
            kwargs["mesh"] = get_independent_replica_mesh()
        elif shard_size < world_size:
            kwargs["mesh"] = _get_hsdp_mesh((world_size // shard_size, shard_size))
        # Follows the main config rather than staying resident. 17.2 M params is
        # ~69 MB and would be cheap to keep on GPU, but a model whose parameters
        # straddle two devices makes the optimizer step and clip_grad_norm_'s
        # partial-norm reduction mixed-device for no real saving.
        if bool(fsdp.get("cpu_offload", False)):
            kwargs["offload_policy"] = CPUOffloadPolicy()

        for path in paths:
            module = model.get_submodule(path)
            # The policy above is a claim about every parameter in the module.
            # If the model ever adds a bf16 one here, the claim silently becomes
            # an upcast instead of a match.
            wrong = [
                f"{path}.{n}={p.dtype}"
                for n, p in module.named_parameters()
                if p.is_floating_point() and p.dtype != torch.float32
            ]
            assert not wrong, f"expected an all-fp32 module, got {wrong}"
            fully_shard(module, **kwargs)
        logger.info("pre-sharded %d fp32 boundary modules", len(paths))

        return state

    def after_placement(self, state: dict[str, Any]) -> dict[str, Any]:
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.tensor import DTensor

        model = state["model"]
        names = {id(param): name for name, param in model.named_parameters()}
        seen: set[int] = set()
        mixed: list[str] = []
        for module_name, module in model.named_modules():
            if not isinstance(module, FSDPModule):
                continue
            # FSDP2 moved from _composable.fsdp (2.5) to fsdp._fully_shard.
            # Let the wrapped module resolve its state in the installed version
            # instead of importing a version-specific internal package path.
            fsdp_state = module._get_fsdp_state()
            group = None if fsdp_state is None else getattr(fsdp_state, "_fsdp_param_group", None)
            if group is None or id(fsdp_state) in seen:
                continue
            seen.add(id(fsdp_state))
            buckets: dict[str, list[str]] = {}
            for fsdp_param in group.fsdp_params:
                param = fsdp_param.sharded_param
                local = param.to_local() if isinstance(param, DTensor) else param
                buckets.setdefault(str(local.dtype), []).append(names.get(id(param), "?"))
            if len(buckets) > 1:
                sample = {dtype: values[:4] for dtype, values in buckets.items()}
                mixed.append(f"{module_name or '<root>'}: {sample}")
        assert not mixed, "FSDP groups still mix dtypes after alignment: " + " | ".join(mixed[:3])
        return state


__all__ = ["MiniMaxH3FP32ModulePlacement"]
