"""The group quantization config"""

from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from tvm import DataType, DataTypeCode, IRModule, relax, te, tirx, topi
from tvm.relax.frontend import nn
from tvm.runtime import Tensor
from tvm.runtime import tensor as as_tensor

from mlc_llm.loader import QuantizeMapping
from mlc_llm.nn import MixtralExperts
from mlc_llm.support import logging

from .utils import (
    apply_sharding,
    compile_quantize_func,
    convert_uint_to_float,
    is_final_fc,
    is_moe_gate,
    pack_weight,
)

logger = logging.getLogger(__name__)

DEFAULT_SEGMENTED_EMBEDDING_MAX_BUFFER_BYTES = 128 * 1024 * 1024


@dataclass
class SegmentedEmbeddingRange:
    """A single row-major segment of a logical embedding table."""

    index: int
    row_start: int
    row_end: int

    @property
    def row_count(self) -> int:
        return self.row_end - self.row_start


@dataclass
class SegmentedGroupQuantizeEmbeddingSpec:
    """Compile-time metadata describing how a quantized embedding can be segmented."""

    target_max_buffer_bytes: int
    bytes_per_row_weight: int
    bytes_per_row_scale: int
    bytes_per_row_total: int
    max_rows_per_segment: int
    num_segments: int
    segments: List[SegmentedEmbeddingRange]

    @staticmethod
    def from_group_quantize_embedding(
        num: int,
        dim: int,
        config: "GroupQuantize",
        target_max_buffer_bytes: int = DEFAULT_SEGMENTED_EMBEDDING_MAX_BUFFER_BYTES,
    ) -> "SegmentedGroupQuantizeEmbeddingSpec":
        """Build a segmented embedding plan directly from quantized embedding dimensions."""
        num_group = (dim + config.group_size - 1) // config.group_size
        bytes_per_storage = DataType(config.storage_dtype).bits // 8
        bytes_per_scale = DataType(config.model_dtype).bits // 8
        bytes_per_row_weight = config.num_storage_per_group * num_group * bytes_per_storage
        bytes_per_row_scale = num_group * bytes_per_scale
        bytes_per_row_total = bytes_per_row_weight + bytes_per_row_scale
        max_rows_per_segment = max(1, target_max_buffer_bytes // bytes_per_row_total)
        segments: List[SegmentedEmbeddingRange] = []
        row_start = 0
        index = 0
        while row_start < num:
            row_end = min(num, row_start + max_rows_per_segment)
            segments.append(
                SegmentedEmbeddingRange(
                    index=index,
                    row_start=row_start,
                    row_end=row_end,
                )
            )
            row_start = row_end
            index += 1
        return SegmentedGroupQuantizeEmbeddingSpec(
            target_max_buffer_bytes=target_max_buffer_bytes,
            bytes_per_row_weight=bytes_per_row_weight,
            bytes_per_row_scale=bytes_per_row_scale,
            bytes_per_row_total=bytes_per_row_total,
            max_rows_per_segment=max_rows_per_segment,
            num_segments=len(segments),
            segments=segments,
        )

    @staticmethod
    def from_metadata(metadata: Dict[str, Any]) -> "SegmentedGroupQuantizeEmbeddingSpec":
        """Create a spec from package metadata emitted by custom packaging."""
        raw_segments = metadata.get("segments", [])
        segments = [
            SegmentedEmbeddingRange(
                index=int(segment["index"]),
                row_start=int(segment["row_start"]),
                row_end=int(segment["row_end"]),
            )
            for segment in raw_segments
        ]
        return SegmentedGroupQuantizeEmbeddingSpec(
            target_max_buffer_bytes=int(metadata["target_max_buffer_bytes"]),
            bytes_per_row_weight=int(metadata["bytes_per_row_weight"]),
            bytes_per_row_scale=int(metadata["bytes_per_row_scale"]),
            bytes_per_row_total=int(metadata["bytes_per_row_total"]),
            max_rows_per_segment=int(metadata["max_rows_per_segment"]),
            num_segments=int(metadata["num_segments"]),
            segments=segments,
        )

    def to_metadata(self) -> Dict[str, Any]:
        """Serialize the spec to JSON-friendly metadata."""
        return {
            "target_max_buffer_bytes": self.target_max_buffer_bytes,
            "bytes_per_row_weight": self.bytes_per_row_weight,
            "bytes_per_row_scale": self.bytes_per_row_scale,
            "bytes_per_row_total": self.bytes_per_row_total,
            "max_rows_per_segment": self.max_rows_per_segment,
            "num_segments": self.num_segments,
            "segments": [
                {
                    "index": segment.index,
                    "row_start": segment.row_start,
                    "row_end": segment.row_end,
                    "row_count": segment.row_count,
                }
                for segment in self.segments
            ],
        }


class SegmentedGroupQuantizeEmbeddingShard(nn.Module):
    """One physical `(q_weight, q_scale)` shard of a segmented embedding table."""

    def __init__(
        self,
        row_count: int,
        num_group: tirx.PrimExpr,
        config: "GroupQuantize",
    ):
        self.q_weight = nn.Parameter(
            (
                row_count,
                config.num_storage_per_group * num_group,
            ),
            config.storage_dtype,
        )
        self.q_scale = nn.Parameter(
            (
                row_count,
                num_group,
            ),
            config.model_dtype,
        )


@dataclass
class GroupQuantize:  # pylint: disable=too-many-instance-attributes
    """Configuration for group quantization"""

    name: str
    kind: str
    group_size: int
    quantize_dtype: Literal["int3", "int4", "int8"]
    storage_dtype: Literal["uint32"]
    model_dtype: Literal["float16", "float32", "bfloat16"]
    linear_weight_layout: Literal["KN", "NK"]
    quantize_embedding: bool = True
    quantize_final_fc: bool = True

    num_elem_per_storage: int = 0
    num_storage_per_group: int = 0
    max_int_value: int = 0
    tensor_parallel_shards: int = 0
    symbol_values: Optional[Dict[str, int]] = None

    def __post_init__(self):
        assert self.kind == "group-quant"
        quantize_dtype = DataType(self.quantize_dtype)
        storage_dtype = DataType(self.storage_dtype)
        model_dtype = DataType(self.model_dtype)
        assert quantize_dtype.type_code == DataTypeCode.INT
        assert storage_dtype.type_code == DataTypeCode.UINT
        assert model_dtype.type_code in (DataTypeCode.FLOAT, DataTypeCode.BFLOAT)
        if storage_dtype.bits < quantize_dtype.bits:
            raise ValueError("Storage unit should be greater or equal to quantized element")

        self.num_elem_per_storage = storage_dtype.bits // quantize_dtype.bits
        if self.group_size % self.num_elem_per_storage != 0:
            raise ValueError("Group size should be divisible by numbers of elements per storage")
        self.num_storage_per_group = self.group_size // self.num_elem_per_storage
        self.max_int_value = (2 ** (quantize_dtype.bits - 1)) - 1
        self.linear_quant_axis = 0 if self.linear_weight_layout == "KN" else 1
        self._quantize_func_cache = {}

    def quantize_model(
        self,
        model: nn.Module,
        quant_map: QuantizeMapping,
        name_prefix: str,
    ) -> nn.Module:
        """
        Quantize model with group quantization

        Parameters
        ----------
        model : nn.Module
            The non-quantized nn.Module.

        quant_map : QuantizeMapping
            The quantize mapping with name mapping and func mapping.

        name_prefix : str
            The name prefix for visited weight.

        Returns
        -------
        ret : nn.Module
            The quantized nn.Module.
        """

        class _Mutator(nn.Mutator):
            def __init__(self, config: GroupQuantize, quant_map: QuantizeMapping) -> None:
                super().__init__()
                self.config = config
                self.quant_map = quant_map

            def visit_module(self, name: str, node: nn.Module) -> Any:
                """
                The visiting method for group quantization of nn.Module nodes.

                Parameters
                ----------
                name : str
                    The name of the current node.

                node : nn.Module
                    The current node of nn.Module to mutate.

                Returns
                ------
                ret_node: Any
                    The new node to replace current node.
                """
                if getattr(node, "no_quantization", False):
                    return node

                if (
                    isinstance(node, nn.Linear)
                    and (not is_final_fc(name) or self.config.quantize_final_fc)
                    and not is_moe_gate(name, node)
                ):
                    weight_name = f"{name}.weight"
                    self.quant_map.param_map[weight_name] = [
                        f"{name}.q_weight",
                        f"{name}.q_scale",
                    ]
                    self.quant_map.map_func[weight_name] = partial(
                        self.config.quantize_weight,
                        output_transpose=self.config.linear_weight_layout == "KN",
                    )
                    return GroupQuantizeLinear.from_linear(node, self.config)
                if isinstance(node, nn.Embedding) and self.config.quantize_embedding:
                    weight_name = f"{name}.weight"
                    quantized_embedding = GroupQuantizeEmbedding.from_embedding(node, self.config)
                    if isinstance(quantized_embedding, SegmentedGroupQuantizeEmbedding):
                        q_names = []
                        for index in range(len(quantized_embedding.shards)):
                            q_names.extend(
                                [
                                    f"{name}.shards.{index}.q_weight",
                                    f"{name}.shards.{index}.q_scale",
                                ]
                            )
                        self.quant_map.param_map[weight_name] = q_names
                        self.quant_map.map_func[weight_name] = partial(
                            self.config.quantize_weight_with_segments,
                            spec=quantized_embedding.spec,
                        )
                    else:
                        self.quant_map.param_map[weight_name] = [
                            f"{name}.q_weight",
                            f"{name}.q_scale",
                        ]
                        self.quant_map.map_func[weight_name] = self.config.quantize_weight
                    return quantized_embedding
                if isinstance(node, MixtralExperts):
                    weight_name = f"{name}.weight"
                    self.quant_map.param_map[weight_name] = [
                        f"{name}.q_weight",
                        f"{name}.q_scale",
                    ]
                    self.quant_map.map_func[weight_name] = self.config.quantize_weight
                    return GroupQuantizeMixtralExperts.from_mixtral_experts(node, self.config)
                return self.visit(name, node)

        model.to(dtype=self.model_dtype)
        mutator = _Mutator(self, quant_map)
        model = mutator.visit(name_prefix, model)
        return model

    def _resolve_static_int(self, value: Any) -> Optional[int]:
        if isinstance(value, int):
            return value
        symbol_name = None
        if isinstance(value, str):
            symbol_name = value
        elif isinstance(value, tirx.Var):
            symbol_name = value.name
        if symbol_name is None or self.symbol_values is None:
            return None
        resolved = self.symbol_values.get(symbol_name)
        return int(resolved) if isinstance(resolved, int) else None

    def quantize_weight_with_segments(
        self,
        weight: Tensor,
        spec: SegmentedGroupQuantizeEmbeddingSpec,
    ) -> List[Tensor]:
        q_weight, q_scale = self.quantize_weight(weight)
        q_weight_np = q_weight.numpy()
        q_scale_np = q_scale.numpy()
        outputs: List[Tensor] = []
        for segment in spec.segments:
            outputs.append(
                as_tensor(q_weight_np[segment.row_start : segment.row_end], device=weight.device)
            )
            outputs.append(
                as_tensor(q_scale_np[segment.row_start : segment.row_end], device=weight.device)
            )
        return outputs

    def _dequantize(
        self,
        weight: te.Tensor,
        scale: te.Tensor,
        axis: int,
        out_shape: Optional[List[tirx.PrimExpr]] = None,
    ):
        tir_max_int = tirx.const(self.max_int_value, self.model_dtype)
        float_weight = convert_uint_to_float(
            weight,
            DataType(self.quantize_dtype).bits,
            self.num_elem_per_storage,
            self.storage_dtype,
            self.model_dtype,
            axis=axis,
            out_shape=out_shape,
        )
        if out_shape is None:
            out_shape = weight.shape
            out_shape[axis] *= self.num_elem_per_storage
        axis = axis if axis >= 0 else len(out_shape) + axis
        return te.compute(
            shape=out_shape,
            fcompute=lambda *idx: tirx.multiply(
                tirx.subtract(
                    float_weight(*idx),
                    tir_max_int,
                ),
                scale(*idx[:axis], idx[axis] // self.group_size, *idx[axis + 1 :]),
            ),
            name="dequantize",
        )

    def quantize_weight(
        self, weight: Tensor, axis: int = -1, output_transpose: bool = False
    ) -> List[Tensor]:
        """
        Quantize weight with group quantization

        Parameters
        ----------
        weight : Tensor
            The original weight.

        axis : int
            The group axis.

        output_transpose : bool
            Whether to transpose the output quantized weight. Only 2D weight is supported.

        Returns
        ------
        ret: List[Tensor]
            The list of group quantized weights.
        """
        device = weight.device
        device_type = device._DEVICE_TYPE_TO_NAME[  # pylint: disable=protected-access
            device.dlpack_device_type()
        ]
        axis = axis if axis >= 0 else len(weight.shape) + axis

        def _create_quantize_func() -> IRModule:
            bb = relax.BlockBuilder()  # pylint: disable=invalid-name
            weight_var = relax.Var("weight", relax.TensorStructInfo(weight.shape, weight.dtype))
            with bb.function(name="main", params=[weight_var]):
                with bb.dataflow():
                    lv = bb.emit_te(self._quantize, weight_var, axis, output_transpose)
                    gv = bb.emit_output(lv)  # pylint: disable=invalid-name
                bb.emit_func_output(gv)
            return bb.finalize()

        key = (
            f"({weight.shape}, {weight.dtype}, {device_type}, "
            f"axis={axis}, output_transpose={output_transpose})"
        )
        quantize_func = self._quantize_func_cache.get(key, None)
        if quantize_func is None:
            logger.info("Compiling quantize function for key: %s", key)
            quantize_func = compile_quantize_func(_create_quantize_func(), device=device)
            self._quantize_func_cache[key] = quantize_func
        return quantize_func(weight)

    def _quantize(  # pylint: disable=too-many-locals
        self,
        weight: te.Tensor,
        axis: int = -1,
        output_transpose: bool = False,
    ) -> Tuple[te.Tensor, te.Tensor]:
        """Group quantization for weight tensor, defined in tensor expression."""
        max_int = tirx.const(self.max_int_value, self.model_dtype)
        shape = weight.shape  # pylint: disable=invalid-name
        axis = axis if axis >= 0 else len(shape) + axis
        k = shape[axis]
        # compute scale per group
        r = te.reduce_axis((0, self.group_size), name="r")  # pylint: disable=invalid-name
        num_group = tirx.ceildiv(k, self.group_size)
        scale_shape = (*shape[:axis], num_group, *shape[axis + 1 :])
        max_abs = te.compute(
            shape=scale_shape,
            fcompute=lambda *idx: te.max(
                tirx.if_then_else(
                    idx[axis] * self.group_size + r < k,
                    te.abs(
                        weight(
                            *idx[:axis],
                            idx[axis] * self.group_size + r,
                            *idx[axis + 1 :],
                        )
                    ),
                    te.min_value(self.model_dtype),
                ),
                axis=r,
            ),
            name="max_abs_value",
        )
        scale = te.compute(
            scale_shape,
            lambda *idx: max_abs(*idx).astype(self.model_dtype) / max_int,
            name="scale",
        )
        # compute scaled weight
        scaled_weight = te.compute(
            shape=weight.shape,
            fcompute=lambda *idx: tirx.min(
                tirx.max(
                    tirx.round(
                        weight(*idx)
                        / scale(*idx[:axis], idx[axis] // self.group_size, *idx[axis + 1 :])
                        + max_int
                    ),
                    tirx.const(0, self.model_dtype),
                ),
                max_int * 2,
            ).astype(self.storage_dtype),
        )
        # compute quantized weight per storage
        num_storage = self.num_storage_per_group * num_group
        quantized_weight_shape = (*shape[:axis], num_storage, *shape[axis + 1 :])
        quantized_weight = pack_weight(
            scaled_weight,
            axis=axis,
            num_elem_per_storage=self.num_elem_per_storage,
            weight_dtype=self.quantize_dtype,
            storage_dtype=self.storage_dtype,
            out_shape=quantized_weight_shape,
        )
        if output_transpose:
            if len(quantized_weight.shape) != 2 or len(scale.shape) != 2:
                raise ValueError(
                    "Does not support transpose output quantized weight with ndim != 2"
                )
            quantized_weight = topi.transpose(quantized_weight)
            scale = topi.transpose(scale)
        return quantized_weight, scale


class GroupQuantizeLinear(nn.Module):  # pylint: disable=too-many-instance-attributes
    """An nn.Linear module with group quantization"""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        in_features: int,
        out_features: Union[int, tirx.Var],
        config: GroupQuantize,
        bias: bool = True,
        out_dtype: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = out_dtype
        self.config = config
        num_group = tirx.ceildiv(in_features, config.group_size)
        num_shards = config.tensor_parallel_shards
        if num_shards > 1 and (in_features * num_shards // config.group_size) % num_shards != 0:
            raise ValueError(
                f"The linear dimension {in_features * num_shards} has "
                f"{in_features * num_shards // config.group_size} groups under group size "
                f"{config.group_size}. The groups cannot be evenly distributed on "
                f"{num_shards} GPUs.\n"
                "Possible solutions: reduce number of GPUs, or use quantization with smaller "
                "group size."
            )
        if config.linear_weight_layout == "KN":
            self.q_weight = nn.Parameter(
                (config.num_storage_per_group * num_group, out_features),
                config.storage_dtype,
            )
            self.q_scale = nn.Parameter((num_group, out_features), config.model_dtype)
        else:
            self.q_weight = nn.Parameter(
                (out_features, config.num_storage_per_group * num_group),
                config.storage_dtype,
            )
            self.q_scale = nn.Parameter((out_features, num_group), config.model_dtype)
        if bias:
            self.bias = nn.Parameter(
                (out_features,), config.model_dtype if out_dtype is None else out_dtype
            )
        else:
            self.bias = None

    @staticmethod
    def from_linear(src: nn.Linear, config: GroupQuantize) -> "GroupQuantizeLinear":
        """
        Converts a non-quantized nn.Linear to a group quantized GroupQuantizeLinear

        Parameters
        ----------
        src : nn.Linear
            The non-quantized nn.Linear.

        config : GroupQuantize
            The group quantization config.

        Returns
        -------
        ret : GroupQuantizeLinear
            The group quantized GroupQuantizeLinear layer.
        """
        # For dynamic shape, src.out_features is `"name"`; src.weight.shape[0] is `tirx.Var("name")`
        out_features, in_features = src.weight.shape
        quantized_linear = GroupQuantizeLinear(
            in_features=in_features,
            out_features=out_features,
            config=config,
            bias=getattr(src, "bias", None) is not None,
            out_dtype=src.out_dtype,
        )
        if quantized_linear.bias is not None:
            quantized_linear.bias.attrs = src.bias.attrs
        if "shard_strategy" in src.weight.attrs:
            shard = src.weight.attrs["shard_strategy"]
            apply_sharding(shard, f"{shard.name}_q_weight", quantized_linear.q_weight)
            apply_sharding(shard, f"{shard.name}_q_scale", quantized_linear.q_scale)
        return quantized_linear

    def forward(self, x: nn.Tensor) -> nn.Tensor:  # pylint: disable=invalid-name
        """
        Forward method for group quantized linear layer.

        Parameters
        ----------
        x : nn.Tensor
            The input tensor.

        Returns
        -------
        ret : nn.Tensor
            The output tensor for the group quantized linear layer.
        """
        w = nn.op.tensor_expr_op(  # pylint: disable=invalid-name
            lambda weight, scale: self.config._dequantize(  # pylint: disable=protected-access
                weight,
                scale,
                axis=self.config.linear_quant_axis,
                out_shape=(
                    [
                        (
                            tirx.IntImm("int64", self.out_features)
                            if isinstance(self.out_features, int)
                            else weight.shape[0]
                        ),  # Reuse same tirx.Var for symbolic shape (after Exporter)
                        tirx.IntImm("int64", self.in_features),
                    ]
                    if self.config.linear_weight_layout == "NK"
                    else [
                        tirx.IntImm("int64", self.in_features),
                        (
                            tirx.IntImm("int64", self.out_features)
                            if isinstance(self.out_features, int)
                            else weight.shape[1]
                        ),  # Reuse same tirx.Var for symbolic shape (after Exporter)
                    ]
                ),
            ),
            name_hint="dequantize",
            args=[self.q_weight, self.q_scale],
        )
        if self.config.linear_weight_layout == "NK":
            w = nn.op.permute_dims(w)  # pylint: disable=invalid-name
        x = nn.op.matmul(x, w, out_dtype=self.out_dtype)
        if self.bias is not None:
            x = x + self.bias
        return x

    def to(self, dtype: Optional[str] = None) -> None:
        """
        Override to() such that we do not convert bias if there is an out_dtype.
        Otherwise, we might run into dtype mismatch when computing x + self.bias.
        """
        self.q_weight.to(dtype=dtype)
        self.q_scale.to(dtype=dtype)
        if self.bias is not None and self.out_dtype is None:
            self.bias.to(dtype=dtype)
        if dtype is not None and isinstance(getattr(self, "dtype", None), str):
            self.dtype = dtype  # pylint: disable=attribute-defined-outside-init


class GroupQuantizeEmbedding(nn.Module):
    """An nn.Embedding module with group quantization"""

    def __init__(self, num: Union[int, tirx.Var], dim: int, config: GroupQuantize):
        self.num = num
        self.dim = dim
        self.config = config
        num_group = tirx.ceildiv(dim, config.group_size)
        self.q_weight = nn.Parameter(
            (num, config.num_storage_per_group * num_group), config.storage_dtype
        )
        self.q_scale = nn.Parameter((num, num_group), config.model_dtype)

    @staticmethod
    def from_embedding(embedding: nn.Embedding, config: GroupQuantize) -> "GroupQuantizeEmbedding":
        """
        Converts a non-quantized nn.Embedding to a group quantized GroupQuantizeEmbedding

        Parameters
        ----------
        linear : nn.Embedding
            The non-quantized nn.Embedding.

        config : GroupQuantize
            The group quantization config.

        Returns
        -------
        ret : GroupQuantizeEmbedding
            The group quantized GroupQuantizeEmbedding layer.
        """
        num, dim = embedding.weight.shape
        quantized_embedding = GroupQuantizeEmbedding(num, dim, config)
        segmented_embedding_candidate = embedding.weight.attrs.get(
            "segmented_embedding_candidate", None
        )
        if segmented_embedding_candidate is not None:
            quantized_embedding.q_weight.attrs["segmented_embedding_candidate"] = {
                **segmented_embedding_candidate,
                "tensor_role": "q_weight",
                "scale_param": "q_scale",
            }
            quantized_embedding.q_scale.attrs["segmented_embedding_candidate"] = {
                **segmented_embedding_candidate,
                "tensor_role": "q_scale",
                "weight_param": "q_weight",
            }
            resolved_num = config._resolve_static_int(num)  # pylint: disable=protected-access
            resolved_dim = config._resolve_static_int(dim)  # pylint: disable=protected-access
            if resolved_num is not None and resolved_dim is not None:
                spec = SegmentedGroupQuantizeEmbeddingSpec.from_group_quantize_embedding(
                    num=resolved_num,
                    dim=resolved_dim,
                    config=config,
                )
                if spec.num_segments > 1:
                    return SegmentedGroupQuantizeEmbedding.from_group_quantize_embedding(
                        quantized_embedding,
                        spec,
                    )
        return quantized_embedding

    def forward(self, x: nn.Tensor):  # pylint: disable=invalid-name
        """
        Forward method for group quantized embedding layer.

        Parameters
        ----------
        x : nn.Tensor
            The input tensor.

        Returns
        -------
        ret : nn.Tensor
            The output tensor for the embedding layer.
        """
        w = nn.op.tensor_expr_op(  # pylint: disable=invalid-name
            lambda weight, scale: self.config._dequantize(  # pylint: disable=protected-access
                weight,
                scale,
                axis=-1,
                out_shape=[
                    (
                        tirx.IntImm("int64", self.num)
                        if isinstance(self.num, int)
                        else weight.shape[0]
                    ),  # Reuse same tirx.Var for symbolic shape (after Exporter)
                    tirx.IntImm("int64", self.dim),
                ],
            ),
            name_hint="dequantize",
            args=[self.q_weight, self.q_scale],
        )
        if x.ndim == 1:
            return nn.op.take(w, x, axis=0)
        return nn.op.reshape(
            nn.op.take(w, nn.op.reshape(x, shape=[-1]), axis=0),
            shape=[*x.shape, self.dim],
        )

    def lm_head_forward(self, x: nn.Tensor):
        """The lm_head forwarding, which dequantizes the weight
        and multiplies it with the input tensor.

        Parameters
        ----------
        x : nn.Tensor
            The input tensor.

        Returns
        -------
        ret : nn.Tensor
            The output tensor for the lm_head layer.
        """
        w = nn.op.tensor_expr_op(  # pylint: disable=invalid-name
            lambda weight, scale: self.config._dequantize(  # pylint: disable=protected-access
                weight,
                scale,
                axis=-1,
                out_shape=[
                    (
                        tirx.IntImm("int64", self.num)
                        if isinstance(self.num, int)
                        else weight.shape[0]
                    ),
                    tirx.IntImm("int64", self.dim),
                ],
            ),
            name_hint="dequantize",
            args=[self.q_weight, self.q_scale],
        )
        w = nn.op.permute_dims(w)
        return nn.op.matmul(x, w, out_dtype="float32")


class SegmentedGroupQuantizeEmbedding(nn.Module):
    """A segmented variant of GroupQuantizeEmbedding.

    The embedding lookup path is implemented as a row-partitioned gather:
    every segment gathers all requested token rows locally, dequantizes those
    rows, masks out tokens that do not belong to the segment, and contributes
    its partial result to the final sum. This keeps each physical
    `(q_weight, q_scale)` pair within the device storage-buffer limit while
    preserving the logical embedding-table interface.
    """

    def __init__(
        self,
        num: Union[int, tirx.Var],
        dim: int,
        config: GroupQuantize,
        spec: SegmentedGroupQuantizeEmbeddingSpec,
    ):
        self.num = num
        self.dim = dim
        self.config = config
        self.spec = spec
        num_group = tirx.ceildiv(dim, config.group_size)
        self.shards = nn.ModuleList(
            [
                SegmentedGroupQuantizeEmbeddingShard(
                    row_count=segment.row_count,
                    num_group=num_group,
                    config=config,
                )
                for segment in spec.segments
            ]
        )

    @staticmethod
    def _validate_spec(
        num: Union[int, tirx.Var],
        spec: SegmentedGroupQuantizeEmbeddingSpec,
    ) -> None:
        if spec.num_segments != len(spec.segments):
            raise ValueError(
                f"Segment count mismatch: spec.num_segments={spec.num_segments}, "
                f"len(spec.segments)={len(spec.segments)}"
            )
        if not spec.segments:
            raise ValueError("SegmentedGroupQuantizeEmbedding requires at least one segment.")
        if spec.segments[0].row_start != 0:
            raise ValueError("The first embedding segment must start at row 0.")
        if isinstance(num, int) and spec.segments[-1].row_end != num:
            raise ValueError(
                f"The final embedding segment must end at row {num}, "
                f"but ends at {spec.segments[-1].row_end}."
            )
        for prev, cur in zip(spec.segments, spec.segments[1:]):
            if prev.row_end != cur.row_start:
                raise ValueError(
                    "Embedding segments must form a contiguous row partition. "
                    f"Got gap/overlap between {prev} and {cur}."
                )

    @staticmethod
    def from_group_quantize_embedding(
        src: GroupQuantizeEmbedding,
        spec: SegmentedGroupQuantizeEmbeddingSpec,
    ) -> "SegmentedGroupQuantizeEmbedding":
        """Construct a segmented embedding module from a regular quantized embedding.

        This preserves the segmented parameter structure and annotates every
        physical shard so packaging and runtime code can reason about the
        row-partitioned layout.
        """

        SegmentedGroupQuantizeEmbedding._validate_spec(src.num, spec)
        segmented_embedding = SegmentedGroupQuantizeEmbedding(
            num=src.num,
            dim=src.dim,
            config=src.config,
            spec=spec,
        )
        metadata = {
            "type": "segmented_group_quantized_embedding",
            "spec": spec.to_metadata(),
        }
        for index, shard in enumerate(segmented_embedding.shards):
            shard.q_weight.attrs["segmented_embedding_shard"] = {
                **metadata,
                "tensor_role": "q_weight",
                "segment_index": index,
                "scale_param": f"shards.{index}.q_scale",
            }
            shard.q_scale.attrs["segmented_embedding_shard"] = {
                **metadata,
                "tensor_role": "q_scale",
                "segment_index": index,
                "weight_param": f"shards.{index}.q_weight",
            }
        return segmented_embedding

    def segment_row_ranges(self) -> Sequence[Tuple[int, int]]:
        """Return the `(row_start, row_end)` ranges for each segment."""
        return [(segment.row_start, segment.row_end) for segment in self.spec.segments]

    @staticmethod
    def _fusion_barrier(x: nn.Tensor, name: str) -> nn.Tensor:
        """Materialize an intermediate tensor so FuseOps does not merge all segments."""
        return nn.Tensor(_expr=relax.BlockBuilder.current().emit_output(x._expr, name))

    def _tree_sum_segment_outputs(self, segment_outputs: List[nn.Tensor]) -> nn.Tensor:
        """Sum segment outputs in small fused groups to keep WebGPU binding counts low."""
        level = 0
        current = segment_outputs
        while len(current) > 1:
            next_level: List[nn.Tensor] = []
            for index in range(0, len(current), 2):
                if index + 1 == len(current):
                    next_level.append(current[index])
                    continue
                partial = nn.op.add(
                    current[index],
                    current[index + 1],
                    name=f"segment_sum_level_{level}_{index // 2}",
                )
                next_level.append(
                    self._fusion_barrier(
                        partial,
                        name=f"segment_sum_level_{level}_{index // 2}_barrier",
                    )
                )
            current = next_level
            level += 1
        return current[0]

    def forward(self, x: nn.Tensor):  # pylint: disable=invalid-name
        flat_x = x if x.ndim == 1 else nn.op.reshape(x, shape=[-1])  # pylint: disable=invalid-name
        flat_x_i32 = nn.op.astype(flat_x, "int32")
        segment_outputs: List[nn.Tensor] = []
        for segment, shard in zip(self.spec.segments, self.shards):
            lower_bound = nn.op.full(
                flat_x.shape,
                segment.row_start,
                dtype="int32",
                name=f"segment_{segment.index}_lower_bound",
            )
            upper_bound = nn.op.full(
                flat_x.shape,
                segment.row_end,
                dtype="int32",
                name=f"segment_{segment.index}_upper_bound",
            )
            in_lower_bound = nn.op.greater_equal(
                flat_x_i32,
                lower_bound,
                name=f"segment_{segment.index}_in_lower_bound",
            )
            in_upper_bound = nn.op.less(
                flat_x_i32,
                upper_bound,
                name=f"segment_{segment.index}_in_upper_bound",
            )
            false_mask = nn.op.full(
                flat_x.shape,
                0,
                dtype="bool",
                name=f"segment_{segment.index}_false_mask",
            )
            in_range = nn.op.where(
                in_lower_bound,
                in_upper_bound,
                false_mask,
                name=f"segment_{segment.index}_in_range",
            )
            local_ids_subtract = nn.op.subtract(
                flat_x_i32,
                lower_bound,
                name=f"segment_{segment.index}_local_ids_subtract",
            )
            zero_ids = nn.op.zeros(flat_x.shape, dtype="int32")
            local_ids_non_negative = nn.op.where(
                nn.op.greater_equal(
                    local_ids_subtract,
                    zero_ids,
                    name=f"segment_{segment.index}_local_ids_non_negative_mask",
                ),
                local_ids_subtract,
                zero_ids,
                name=f"segment_{segment.index}_local_ids_non_negative",
            )
            max_local_id = nn.op.full(
                flat_x.shape,
                segment.row_count - 1,
                dtype="int32",
                name=f"segment_{segment.index}_max_local_id",
            )
            local_row_count = nn.op.full(
                flat_x.shape,
                segment.row_count,
                dtype="int32",
                name=f"segment_{segment.index}_local_row_count",
            )
            local_ids = nn.op.where(
                nn.op.less(
                    local_ids_non_negative,
                    local_row_count,
                    name=f"segment_{segment.index}_local_ids_upper_mask",
                ),
                local_ids_non_negative,
                max_local_id,
                name=f"segment_{segment.index}_local_ids",
            )
            taken_q_weight = nn.op.take(
                shard.q_weight,
                local_ids,
                axis=0,
                name=f"segment_{segment.index}_take_q_weight",
            )
            taken_q_scale = nn.op.take(
                shard.q_scale,
                local_ids,
                axis=0,
                name=f"segment_{segment.index}_take_q_scale",
            )
            taken_dequantized = nn.op.tensor_expr_op(
                lambda weight, scale: self.config._dequantize(  # pylint: disable=protected-access
                    weight,
                    scale,
                    axis=-1,
                    out_shape=[
                        weight.shape[0],
                        tirx.IntImm("int64", self.dim),
                    ],
                ),
                name_hint=f"segment_{segment.index}_dequantize",
                args=[taken_q_weight, taken_q_scale],
            )
            segment_mask = nn.op.astype(
                in_range,
                self.config.model_dtype,
                name=f"segment_{segment.index}_segment_mask",
            )
            segment_mask = nn.op.unsqueeze(
                segment_mask,
                dim=-1,
                name=f"segment_{segment.index}_segment_mask_unsqueeze",
            )
            masked_output = nn.op.multiply(
                taken_dequantized,
                segment_mask,
                name=f"segment_{segment.index}_masked_output",
            )
            segment_outputs.append(
                self._fusion_barrier(
                    masked_output,
                    name=f"segment_{segment.index}_masked_output_barrier",
                )
            )

        combined = self._tree_sum_segment_outputs(segment_outputs)

        if x.ndim == 1:
            return self._fusion_barrier(combined, name="segmented_embedding_output_barrier")
        reshaped = nn.op.reshape(combined, shape=[*x.shape, self.dim])
        return self._fusion_barrier(reshaped, name="segmented_embedding_output_barrier")

    def lm_head_forward(self, x: nn.Tensor):
        segment_logits: List[nn.Tensor] = []
        for segment, shard in zip(self.spec.segments, self.shards):
            shard_weight = nn.op.tensor_expr_op(
                lambda weight, scale: self.config._dequantize(  # pylint: disable=protected-access
                    weight,
                    scale,
                    axis=-1,
                    out_shape=[
                        tirx.IntImm("int64", segment.row_count),
                        tirx.IntImm("int64", self.dim),
                    ],
                ),
                name_hint=f"segment_{segment.index}_lm_head_dequantize",
                args=[shard.q_weight, shard.q_scale],
            )
            shard_weight = nn.op.permute_dims(shard_weight)
            segment_logits.append(nn.op.matmul(x, shard_weight, out_dtype="float32"))
        if len(segment_logits) == 1:
            return segment_logits[0]
        return nn.op.concat(segment_logits, dim=-1)


class GroupQuantizeMixtralExperts(nn.Module):  # pylint: disable=too-many-instance-attributes
    """An MixtralExperts module with group quantization"""

    def __init__(
        self,
        num_local_experts,
        in_features,
        out_features,
        config: GroupQuantize,
    ):  # pylint: disable=too-many-arguments
        self.num_local_experts = num_local_experts
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        num_group = tirx.ceildiv(in_features, config.group_size)
        self.q_weight = nn.Parameter(
            (num_local_experts, out_features, config.num_storage_per_group * num_group),
            config.storage_dtype,
        )
        self.q_scale = nn.Parameter(
            (num_local_experts, out_features, num_group), config.model_dtype
        )
        self.quantize_dtype = config.quantize_dtype
        self.group_size = config.group_size
        self.dtype = config.model_dtype
        if config.linear_weight_layout == "KN":
            raise NotImplementedError("GroupQuantizeMixtralExperts does not support KN layout now.")

    @staticmethod
    def from_mixtral_experts(
        src: "MixtralExperts", config: GroupQuantize
    ) -> "GroupQuantizeMixtralExperts":
        """
        Converts a non-quantized MixtralExperts to a group quantized GroupQuantizeMixtralExperts

        Parameters
        ----------
        src : MixtralExperts
            The non-quantized MixtralExperts

        config : GroupQuantize
            The group quantization config.

        Returns
        -------
        ret : GroupQuantizeMixtralExperts
            The group quantized GroupQuantizeMixtralExperts layer.
        """
        quantized_mistral_experts = GroupQuantizeMixtralExperts(
            num_local_experts=src.num_local_experts,
            in_features=src.in_features,
            out_features=src.out_features,
            config=config,
        )
        if "shard_strategy" in src.weight.attrs:
            shard = src.weight.attrs["shard_strategy"]
            apply_sharding(shard, f"{shard.name}_q_weight", quantized_mistral_experts.q_weight)
            apply_sharding(shard, f"{shard.name}_q_scale", quantized_mistral_experts.q_scale)
        return quantized_mistral_experts

    def forward(self, x: nn.Tensor, indptr: nn.Tensor) -> nn.Tensor:  # pylint: disable=invalid-name
        """Forward method for group quantized mistral experts.

        Parameters
        ----------
        x : nn.Tensor
            The input tensor.

        indptr: nn.Tensor
            The indptr tensor

        single_batch_decode: bool
            Whether to use single-batch decode

        Returns
        -------
        ret : nn.Tensor
            The output tensor for the group quantized mistral experts layer.
        """
        from mlc_llm.op import moe_matmul  # pylint: disable=import-outside-toplevel

        assert x.ndim == 2
        if indptr.ndim == 2:  # single-batch
            assert indptr.shape[0] == 1
            return moe_matmul.dequantize_gemv(
                x,
                self.q_weight,
                self.q_scale,
                indptr,
                quantize_dtype=self.quantize_dtype,
                group_size=self.group_size,
            )
        assert indptr.ndim == 1
        return moe_matmul.dequantize_group_gemm(
            x,
            self.q_weight,
            self.q_scale,
            indptr,
            quantize_dtype=self.quantize_dtype,
            indptr_dtype=indptr.dtype,
            group_size=self.group_size,
        )
