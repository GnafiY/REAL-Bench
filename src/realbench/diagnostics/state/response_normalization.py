"""Normalize unambiguous fixed-choice scalar strings in parsed LLM outputs."""

import json


def _resolve(schema, root):
    seen = set()
    while isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return schema
        seen.add(ref)
        current = root
        try:
            for part in ref[2:].split("/"):
                current = current[part.replace("~1", "/").replace("~0", "~")]
        except (KeyError, TypeError):
            return schema
        if current is schema:
            return schema
        schema = current
    return schema


def _alternatives(schema):
    for key in ("anyOf", "oneOf"):
        yield from schema.get(key, ())


def _fixed_non_string_values(schema, root):
    schema = _resolve(schema, root)
    if not isinstance(schema, dict):
        return []
    values = []
    if "const" in schema:
        value = schema["const"]
        if not isinstance(value, str):
            values.append(value)
    elif "enum" in schema:
        values.extend(value for value in schema["enum"] if not isinstance(value, str))
    elif schema.get("type") == "null":
        values.append(None)
    elif schema.get("type") == "boolean":
        values.extend((False, True))
    for branch in _alternatives(schema):
        values.extend(_fixed_non_string_values(branch, root))
    return values


def _accepts_string(schema, value, root):
    schema = _resolve(schema, root)
    if not isinstance(schema, dict):
        return True
    if "const" in schema:
        return isinstance(schema["const"], str) and schema["const"] == value
    if "enum" in schema:
        return any(
            isinstance(choice, str) and choice == value for choice in schema["enum"]
        )
    if any(_accepts_string(branch, value, root) for branch in _alternatives(schema)):
        return True
    kind = schema.get("type")
    if isinstance(kind, list):
        return "string" in kind
    if kind == "string":
        return True
    if kind is None and not any(
        key in schema for key in ("properties", "items", "allOf", "anyOf", "oneOf")
    ):
        # An unconstrained schema (for example `Any`) accepts ordinary strings.
        return True
    return False


def _token_for(value):
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    return None


def _object_schemas(schema, root):
    schema = _resolve(schema, root)
    if not isinstance(schema, dict):
        return []
    if "properties" in schema or schema.get("type") == "object":
        return [schema]
    return [
        candidate
        for branch in _alternatives(schema)
        for candidate in _object_schemas(branch, root)
    ]


def _array_schemas(schema, root):
    schema = _resolve(schema, root)
    if not isinstance(schema, dict):
        return []
    if "items" in schema or schema.get("type") == "array":
        return [schema]
    return [
        candidate
        for branch in _alternatives(schema)
        for candidate in _array_schemas(branch, root)
    ]


def _normalize(value, schema, root):
    if isinstance(value, str):
        if _accepts_string(schema, value, root):
            return value
        for candidate in _fixed_non_string_values(schema, root):
            if _token_for(candidate) == value:
                return candidate
        return value

    if isinstance(value, dict):
        object_schemas = _object_schemas(schema, root)
        if len(object_schemas) != 1:
            # Do not guess which member of an object union the model meant.
            return value
        normalized = dict(value)
        object_schema = object_schemas[0]
        properties = object_schema.get("properties", {})
        additional = object_schema.get("additionalProperties")
        for key, child in normalized.items():
            child_schema = properties.get(key, additional)
            if isinstance(child_schema, dict):
                normalized[key] = _normalize(child, child_schema, root)
        return normalized

    if isinstance(value, list):
        array_schemas = _array_schemas(schema, root)
        if len(array_schemas) != 1:
            return value
        item_schema = array_schemas[0].get("items")
        if not isinstance(item_schema, dict):
            return value
        return [_normalize(child, item_schema, root) for child in value]

    return value


def normalize_fixed_choice_strings(value, response_type):
    """Normalize only unambiguous JSON-token strings allowed by a model schema.

    Call this only on a parsed response from an LLM. Free-form strings stay
    untouched, as do strings that are themselves valid choices for the field.
    """
    schema = response_type.model_json_schema()
    return _normalize(value, schema, schema)
