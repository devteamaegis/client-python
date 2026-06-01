from typing import Any, TypeVar, cast

from pydantic import BaseModel
from mistralai.client.models import ResponseFormatTypedDict
from ._pydantic_helper import rec_strict_json_schema

CustomPydanticModel = TypeVar("CustomPydanticModel", bound=BaseModel)


def response_format_from_pydantic_model(
    model: type[CustomPydanticModel],
) -> ResponseFormatTypedDict:
    """Generate a strict JSON schema response format from a pydantic model.

    Returns a TypedDict compatible with both the main SDK's and Azure SDK's
    ResponseFormat / ResponseFormatTypedDict.
    """
    model_schema = rec_strict_json_schema(model.model_json_schema())
    return cast(
        ResponseFormatTypedDict,
        {
            "type": "json_schema",
            "json_schema": {
                "name": model.__name__,
                "schema": model_schema,
                "strict": True,
            },
        },
    )


def pydantic_model_from_json(
    json_data: Any,
    pydantic_model: type[CustomPydanticModel],
) -> CustomPydanticModel:
    """Parse a JSON object into a pydantic model.

    Raises TypeError if json_data is not a dict, since model_validate requires
    a mapping when validating a Pydantic model (JSON arrays and scalars are
    not valid inputs and would otherwise raise a cryptic ValidationError).
    """
    if not isinstance(json_data, dict):
        raise TypeError(
            f"Expected a JSON object (dict) to validate against {pydantic_model.__name__}, "
            f"got {type(json_data).__name__}: {json_data!r}"
        )
    return pydantic_model.model_validate(json_data)