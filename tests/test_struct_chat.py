import pytest
from pydantic import BaseModel
from mistralai.extra.utils.response_format import pydantic_model_from_json


class Item(BaseModel):
    name: str


def test_pydantic_model_from_json_raises_on_non_dict() -> None:
    """pydantic_model_from_json must raise TypeError (not ValidationError) when
    json_data is not a dict — e.g. a JSON array decoded from the model response."""
    with pytest.raises(TypeError, match="Expected a JSON object"):
        pydantic_model_from_json([1, 2, 3], Item)


def test_pydantic_model_from_json_raises_on_scalar() -> None:
    with pytest.raises(TypeError, match="Expected a JSON object"):
        pydantic_model_from_json("hello", Item)


def test_pydantic_model_from_json_valid_dict() -> None:
    result = pydantic_model_from_json({"name": "widget"}, Item)
    assert result.name == "widget"