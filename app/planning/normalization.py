from app.planning.task_schema import NormalizedTask
from app.utils.dates import parse_iso_date
from app.utils.money import normalize_amount


def _refine_entity(value):
    if isinstance(value, dict):
        refined: dict = {}
        for key, item in value.items():
            if isinstance(item, str) and ("date" in key.lower() or "dato" in key.lower()):
                refined[key] = parse_iso_date(item)
                continue

            if isinstance(item, (str, int, float)) and (
                "amount" in key.lower() or "belÃ¸p" in key.lower() or "sum" in key.lower()
            ):
                refined[key] = normalize_amount(item)
                continue

            refined[key] = _refine_entity(item)
        return refined

    if isinstance(value, list):
        return [_refine_entity(item) for item in value]

    return value


def refine_task(task: NormalizedTask) -> NormalizedTask:
    """
    Applies any final code-level normalizations that the parser might have missed.
    """
    task.entities = _refine_entity(getattr(task, "entities", {}))
    return task
