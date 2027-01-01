"""Plain-language quickstart, SDK primer, and one-shot context wire contracts for AI agents."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import Field, StrictBool, StrictFloat, StrictInt, field_validator

from tensorus import __version__
from tensorus.models import AgentAction, DType, Model, Name, Operation, Role, TensorSpec

PRIMER_FORMAT: Literal["tensorus-agent-sdk-primer-v1"] = "tensorus-agent-sdk-primer-v1"
CONTEXT_PACK_FORMAT: Literal["tensorus-agent-context-pack-v1"] = "tensorus-agent-context-pack-v1"
MAX_SDK_PRIMER_BYTES: Literal[12288] = 12288
MAX_AGENT_CONTEXT_PACK_BYTES: Literal[65536] = 65536


class OperationFamilyGuide(Model):
    family: Annotated[str, Field(strict=True, min_length=1, max_length=64)]
    summary: Annotated[str, Field(strict=True, min_length=1, max_length=300)]
    operations: list[Annotated[str, Field(strict=True, min_length=1, max_length=80)]] = Field(
        min_length=1, max_length=67
    )


class SdkRecipeSnippet(Model):
    name: Annotated[str, Field(strict=True, min_length=1, max_length=64)]
    goal: Annotated[str, Field(strict=True, min_length=1, max_length=240)]
    code: Annotated[str, Field(strict=True, min_length=1, max_length=2000)]


class PrimerSafetyBoundaries(Model):
    arbitrary_server_code_execution: Literal[False] = False
    agent_can_self_approve_plans: Literal[False] = False
    writes_overwrite_existing_versions: Literal[False] = False
    raw_arrays_sent_to_external_models: Literal[False] = False

    @field_validator(
        "arbitrary_server_code_execution",
        "agent_can_self_approve_plans",
        "writes_overwrite_existing_versions",
        "raw_arrays_sent_to_external_models",
        mode="before",
    )
    @classmethod
    def exact_bools(cls, value: object) -> object:
        if type(value) is not bool:
            raise ValueError("Safety boundary flags must be booleans")
        return value


class AgentSdkPrimer(Model):
    format: Literal["tensorus-agent-sdk-primer-v1"] = PRIMER_FORMAT
    sdk_version: Annotated[str, Field(strict=True, min_length=1, max_length=32)]
    what_is_tensorus: Annotated[str, Field(strict=True, min_length=1, max_length=600)]
    core_concepts: dict[str, Annotated[str, Field(strict=True, min_length=1, max_length=450)]]
    recommended_steps: list[Annotated[str, Field(strict=True, min_length=1, max_length=300)]] = (
        Field(min_length=3, max_length=8)
    )
    operation_families: list[OperationFamilyGuide] = Field(min_length=1, max_length=16)
    python_recipes: list[SdkRecipeSnippet] = Field(min_length=1, max_length=8)
    prefer_client_sdk_when: Annotated[str, Field(strict=True, min_length=1, max_length=400)]
    safety_boundaries: PrimerSafetyBoundaries
    all_67_operations_indexed: StrictBool = True


class AgentCallerSummary(Model):
    tenant_id: UUID
    key_id: UUID
    role: Role
    is_scoped_agent_grant: StrictBool
    grant_name: Annotated[str, Field(strict=True, min_length=1, max_length=128)] | None = None
    grant_expires_at: StrictInt | StrictFloat | None = None
    mcp_mutations_permitted: StrictBool
    authority_note: Annotated[str, Field(strict=True, min_length=1, max_length=300)]


class AgentCellSummary(Model):
    cell_id: Annotated[str, Field(strict=True, min_length=1, max_length=128)]
    read_only_cell: StrictBool
    writes_authorized_here: StrictBool


class AgentBudgetsSummary(Model):
    proposal: dict[str, Any]
    execution: dict[str, Any]
    ingest: dict[str, Any]
    upload_staging: dict[str, Any] | None = None


class ActiveWriteContractSummary(Model):
    generation: Annotated[StrictInt, Field(ge=1)]
    revision: Annotated[StrictInt, Field(ge=1)]
    definition_hash: Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]


class AgentDatasetContext(Model):
    id: UUID
    name: Name
    title: Annotated[str, Field(strict=True, min_length=0, max_length=256)]
    description: Annotated[str, Field(strict=True, min_length=0, max_length=512)]
    allowed_actions: list[AgentAction] = Field(min_length=1, max_length=4)
    tensor_spec: TensorSpec
    active_write_contract: ActiveWriteContractSummary | None = None


class TensorAxisSummary(Model):
    label: Annotated[str, Field(strict=True, min_length=1, max_length=128)]
    length: Annotated[StrictInt, Field(ge=0)]
    unit: Annotated[str, Field(strict=True, min_length=1, max_length=128)] | None = None
    has_coordinates: StrictBool


class AgentTensorDescriptor(Model):
    version_id: UUID
    dataset: Name
    name: Name
    version: Annotated[StrictInt, Field(ge=1)]
    dtype: DType
    shape: list[Annotated[StrictInt, Field(ge=0)]] = Field(max_length=16)
    value_unit: Annotated[str, Field(strict=True, min_length=1, max_length=128)] | None = None
    axes: list[TensorAxisSummary] = Field(default_factory=list, max_length=16)
    validity_binding_count: Annotated[StrictInt, Field(ge=0)]


class AgentNextStepGuide(Model):
    dry_run_route: Literal["POST /v1/plans/explain"] = "POST /v1/plans/explain"
    propose_route: Literal["POST /v1/plans"] = "POST /v1/plans"
    primer_route: Literal["GET /v1/agent/sdk-primer"] = "GET /v1/agent/sdk-primer"
    approval_note: Annotated[str, Field(strict=True, min_length=1, max_length=300)]


class AgentContextBoundaries(Model):
    raw_tensor_values_included: Literal[False] = False
    value_statistics_included: Literal[False] = False
    plan_approval_exposed: Literal[False] = False
    point_in_time_atomic_across_subsystems: Literal[False] = False
    caller_rechecked_after_assembly: Literal[True] = True

    @field_validator(
        "raw_tensor_values_included",
        "value_statistics_included",
        "plan_approval_exposed",
        "point_in_time_atomic_across_subsystems",
        "caller_rechecked_after_assembly",
        mode="before",
    )
    @classmethod
    def exact_flags(cls, value: object) -> object:
        if type(value) is not bool:
            raise ValueError("Context boundary flags must be booleans")
        return value


class AgentContextPack(Model):
    format: Literal["tensorus-agent-context-pack-v1"] = CONTEXT_PACK_FORMAT
    summary: Annotated[str, Field(strict=True, min_length=1, max_length=400)]
    caller: AgentCallerSummary
    cell: AgentCellSummary
    budgets: AgentBudgetsSummary | None = None
    total_accessible_datasets: Annotated[StrictInt, Field(ge=0)]
    datasets_truncated: StrictBool
    datasets: list[AgentDatasetContext] = Field(max_length=25)
    total_matching_head_tensors: Annotated[StrictInt, Field(ge=0)]
    tensors_truncated: StrictBool
    head_tensors: list[AgentTensorDescriptor] = Field(max_length=50)
    next_steps: AgentNextStepGuide
    boundaries: AgentContextBoundaries


_OPERATION_FAMILIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "inspection",
        "Compute structural shape, dtype, finite-value, and range summaries without changing data.",
        ("profile",),
    ),
    (
        "normalization_and_leak_free_scaling",
        "Normalize or standardize arrays, or fit scaler parameters once on training data and "
        "apply them by exact ID so validation or live data never leaks into training.",
        (
            "normalize",
            "standardize",
            "masked_normalize_with_placeholders",
            "masked_standardize_with_placeholders",
            "fit_selected_preprocessing",
            "apply_fitted_preprocessing",
        ),
    ),
    (
        "elementwise_and_masked_math",
        "Add, subtract, multiply, or divide arrays while optionally preserving missing-value "
        "masks and writing explicit placeholder numbers at invalid positions.",
        (
            "add",
            "masked_add_with_placeholders",
            "subtract",
            "masked_subtract_with_placeholders",
            "multiply",
            "masked_multiply_with_placeholders",
            "divide",
            "masked_divide_with_placeholders",
            "masked_scalar_arithmetic_with_placeholders",
        ),
    ),
    (
        "linear_algebra_and_layout",
        "Multiply 2D or batched matrices and reorder or reshape dimensions deterministically.",
        ("matmul", "batched_matmul", "transpose", "reshape"),
    ),
    (
        "slicing_and_coordinate_alignment",
        "Extract windows, align two arrays onto shared axis coordinates, and combine boolean "
        "validity masks.",
        (
            "slice",
            "chunked_slice",
            "select_indices",
            "reindex_coordinates",
            "reindex_validity",
            "coordinate_coverage",
            "logical_and",
        ),
    ),
    (
        "dtype_and_physical_unit_conversion",
        "Cast numeric types safely and convert physical value or axis units (such as K to degC).",
        (
            "cast",
            "masked_cast_with_placeholders",
            "convert_value_unit",
            "masked_convert_value_unit",
            "convert_axis_unit",
            "convert_temperature_unit",
            "masked_convert_temperature_unit",
        ),
    ),
    (
        "reductions_and_chunked_streaming",
        "Aggregate sums, means, variances, standard deviations, extrema, and non-zero counts "
        "in memory or in bounded streaming chunks for large arrays.",
        (
            "chunked_count_nonzero",
            "chunked_masked_count_nonzero",
            "chunked_count_nonzero_by_axis",
            "chunked_masked_count_nonzero_by_axis",
            "chunked_masked_count_nonzero_with_placeholders",
            "chunked_sum_by_axis",
            "chunked_masked_sum_with_placeholders",
            "chunked_mean_by_axis",
            "chunked_masked_mean_with_placeholders",
            "chunked_variance_by_axis",
            "chunked_std_by_axis",
            "chunked_masked_variance_with_placeholders",
            "chunked_masked_std_with_placeholders",
            "chunked_min_by_axis",
            "chunked_max_by_axis",
            "chunked_masked_min_with_placeholders",
            "chunked_masked_max_with_placeholders",
            "chunked_reduce_validity_any",
            "sum",
            "mean",
            "masked_sum",
            "masked_mean",
            "masked_sum_with_placeholders",
            "masked_mean_with_placeholders",
            "masked_min_with_placeholders",
            "masked_variance_with_placeholders",
            "masked_std_with_placeholders",
            "masked_max_with_placeholders",
            "reduce_validity_any",
            "variance",
            "std",
            "min",
            "max",
        ),
    ),
)


def build_sdk_primer() -> dict[str, Any]:
    """Return a plain-language, bounded primer describing Tensorus concepts and SDK usage."""
    expected_ops = {op.value for op in Operation}
    listed_ops = [op for _, _, ops in _OPERATION_FAMILIES for op in ops]
    if len(listed_ops) != len(set(listed_ops)) or set(listed_ops) != expected_ops:
        raise RuntimeError("SDK primer operation families are out of sync with Operation enum")

    primer = AgentSdkPrimer(
        sdk_version=__version__,
        what_is_tensorus=(
            "Tensorus is the Agentic Tensor Database and Data Lakehouse: it stores "
            "multi-dimensional arrays (tensors) as immutable, checksummed versions with labeled "
            "axes, physical units, and missing-value masks, while letting AI agents propose "
            "verified compute plans that humans approve before execution."
        ),
        core_concepts={
            "immutable_tensor_versions": (
                "Every write creates a new numbered tensor version with a SHA-256 checksum; "
                "existing data is never overwritten in place."
            ),
            "axes_and_units": (
                "Dimensions carry human-readable names (such as time, station, band), strictly "
                "increasing coordinates, and explicit units (such as K, degC, h, or '1' for "
                "dimensionless axes) so incompatible arrays are caught before compute runs."
            ),
            "missing_value_masks": (
                "Boolean validity masks keep real measured zeros (0.0) separate from missing or "
                "faulty sensor readings; both data and mask versions declare matching axis units "
                "and coordinates so alignment stays exact."
            ),
            "leak_free_preprocessing": (
                "Scaler statistics are fitted once on training tensors and applied by exact ID so "
                "test or live data never leaks into training parameters."
            ),
            "write_rules": (
                "Datasets can enforce an active write contract so every new version matches "
                "expected shapes, dtypes, and semantic metadata."
            ),
            "propose_approve_execute": (
                "Agents dry-run a typed PlanDefinition with client.explain(plan) and submit it "
                "with client.propose(plan); a human or separate authorized reviewer approves the "
                "exact plan_hash before a bounded worker executes it."
            ),
        },
        recommended_steps=[
            "1. Call client.agent_context_pack(dataset=...) to see allowed actions, remaining "
            "budgets, write rules, and latest tensor version IDs, shapes, and axes in one read.",
            "2. Build a typed PlanDefinition and call client.explain(plan) to verify output "
            "shapes, dtypes, and compute cost before creating any proposal.",
            "3. Submit with client.propose(plan, idempotency_key=...) using a scoped agent "
            "grant that permits 'propose' on the output dataset.",
            "4. Share the returned plan ID and plan_hash with a workspace reviewer for approval, "
            "then poll client.plan(plan_id) and client.receipt(plan_id).",
        ],
        operation_families=[
            OperationFamilyGuide(family=fam, summary=summary, operations=list(ops))
            for fam, summary, ops in _OPERATION_FAMILIES
        ],
        python_recipes=[
            SdkRecipeSnippet(
                name="inspect_explain_and_propose",
                goal="Inspect a dataset in one call, dry-run a mean reduction, and propose it.",
                code=(
                    "from tensorus.models import Operation, PlanDefinition, Step\n\n"
                    "ctx = client.agent_context_pack(dataset='sensors')\n"
                    "head_id = ctx['head_tensors'][0]['version_id']\n"
                    "plan = PlanDefinition(\n"
                    "    dataset='sensors',\n"
                    "    title='Average across axis 0',\n"
                    "    steps=[\n"
                    "        Step(\n"
                    "            id='avg',\n"
                    "            operation=Operation.mean,\n"
                    "            inputs=[head_id],\n"
                    "            parameters={'axis': 0},\n"
                    "            output='sensor_mean',\n"
                    "        )\n"
                    "    ],\n"
                    ")\n"
                    "preview = client.explain(plan)\n"
                    "proposed = client.propose(plan, idempotency_key='avg-step-001')"
                ),
            ),
            SdkRecipeSnippet(
                name="xarray_labeled_roundtrip",
                goal="Ingest and restore a labeled Xarray DataArray with axes and units intact.",
                code=(
                    "from tensorus.xarray import from_dataarray, to_dataarray\n"
                    "# Write a labeled DataArray and read it back without losing coords or units:\n"
                    "ver = from_dataarray(client, 'climate', 'sst', da, expected_version=0)\n"
                    "restored = to_dataarray(client, ver['id'])"
                ),
            ),
        ],
        prefer_client_sdk_when=(
            "When running inside a coding agent with local Python access (such as Claude Code, "
            "Codex, or Antigravity), prefer importing `tensorus.Client` in your local sandbox to "
            "validate plans programmatically instead of chaining dozens of individual tool calls."
        ),
        safety_boundaries=PrimerSafetyBoundaries(),
    )
    return primer.model_dump(mode="json")
