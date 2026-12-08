"""Ground-truth logging helpers shared by the gate and the planners' recorders."""


def slugify_label(label):
    """A filename-safe token for a target category ("table | desk" -> "table")."""
    primary = str(label).split("|")[0].strip().lower()
    slug = "".join(c if c.isalnum() else "_" for c in primary).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "object"


def semantic_goal_overlap(instances, goal_object_ids, min_overlap=0.5):
    """Pixel-weighted overlap of a detection's semantic instances with the ObjectNav goal ids."""
    if instances is None:
        return None
    goal_ids = {str(object_id) for object_id in goal_object_ids if object_id is not None}
    observed = [
        {
            "id": str(instance["id"]),
            "pixels": int(instance["pixels"]),
        }
        for instance in instances
        if "id" in instance and "pixels" in instance
    ]
    total_pixels = sum(instance["pixels"] for instance in observed)
    matching_pixels = sum(
        instance["pixels"] for instance in observed if instance["id"] in goal_ids
    )
    overlap = matching_pixels / total_pixels if total_pixels else 0.0
    return {
        "source": "semantic_mask",
        "goal_object_ids": sorted(goal_ids),
        "observed_instances": observed,
        "semantic_pixels": total_pixels,
        "goal_pixels": matching_pixels,
        "goal_overlap_fraction": round(overlap, 4),
        "match_threshold": float(min_overlap),
        "is_correct_instance": bool(goal_ids) and overlap >= min_overlap,
    }
